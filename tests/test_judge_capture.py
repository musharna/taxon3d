# tests/test_judge_capture.py
"""scripts/judge_capture.py against a stand-in for Playwright.

The factory's own HTTP server is real: the stand-in page fetches `/_render.html` from it, reads
the `<model-viewer src>` attribute with an HTML parser, resolves it the way a browser does
(`urljoin`, the fragment dropped, path characters percent-encoded) and fetches the GLB from the
same server. So "the page loads the GLB it was asked for" is checked on the bytes served, with
no browser, GPU or network."""

from __future__ import annotations

import html.parser
import io
import os
import socket
import sys
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import app.config as config
from scripts import judge_capture

# --------------------------------------------------------------------------- stand-in browser


class FakeTimeout(Exception):
    """What a real `wait_for_function` raises when the model never loads."""


class _MVParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.mv: dict | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "model-viewer" and self.mv is None:
            self.mv = dict(attrs)


def _browser_fetch_url(page_url: str, src: str) -> str:
    """The URL a browser requests for `src` on `page_url`: resolved against the page, the
    fragment dropped, and characters a URL path cannot hold percent-encoded (an existing
    `%XX` is left as it is, as WHATWG URL parsing does)."""
    full = urllib.parse.urljoin(page_url, src)
    parts = urllib.parse.urlsplit(full)
    path = urllib.parse.quote(parts.path, safe="/%!$&'()*+,;=:@-._~")
    query = urllib.parse.quote(parts.query, safe="/%!$&'()*+,;=:@-._~?")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, query, ""))


class FakePage:
    def __init__(self, browser):
        self.browser = browser
        self.closed = False
        self.html = ""
        self.mv_attrs: dict = {}
        self.glb_status: int | None = None
        self.glb_body: bytes | None = None
        self.orbit = ""
        self.waits: list[tuple[str, object, int]] = []
        self.shots: list[str] = []

    def goto(self, url):
        if self.browser.opts.get("goto_error"):
            raise self.browser.opts["goto_error"]
        if self.browser.opts.get("idle_connection_first"):
            # A connection that is opened and never sends a request, as a speculative
            # preconnect does. Kept open until the page closes.
            host, port = urllib.parse.urlsplit(url).netloc.split(":")
            self.browser.idle = socket.create_connection((host, int(port)))
        self.browser.goto_urls.append(url)
        with urllib.request.urlopen(url, timeout=5) as r:
            self.html = r.read().decode("utf-8")
        p = _MVParser()
        p.feed(self.html)
        self.mv_attrs = p.mv or {}
        self.orbit = self.mv_attrs.get("camera-orbit", "")
        glb_url = _browser_fetch_url(url, self.mv_attrs.get("src", ""))
        self.browser.glb_urls.append(glb_url)
        try:
            with urllib.request.urlopen(glb_url, timeout=5) as r:
                self.glb_status, self.glb_body = r.status, r.read()
        except urllib.error.HTTPError as e:
            self.glb_status, self.glb_body = e.code, None

    def wait_for_function(self, expr, arg=None, timeout=30000):
        self.waits.append((expr, arg, timeout))
        if self.glb_status != 200:
            raise FakeTimeout(f"Timeout {timeout}ms exceeded")

    def eval_on_selector(self, selector, expr, arg):
        assert selector == "#mv"
        assert "jumpCameraToGoal" in expr
        self.orbit = arg

    def evaluate(self, expr):
        assert expr == judge_capture.TWO_FRAMES

    def locator(self, selector):
        assert selector == "#mv"
        page = self

        class _Loc:
            def screenshot(self):
                page.shots.append(page.orbit)
                return _png(len(page.shots))

        return _Loc()

    def close(self):
        self.closed = True
        idle = getattr(self.browser, "idle", None)
        if idle is not None:
            idle.close()
            self.browser.idle = None


class FakeBrowser:
    def __init__(self, opts):
        self.opts = opts
        self.pages: list[FakePage] = []
        self.goto_urls: list[str] = []
        self.glb_urls: list[str] = []
        self.viewports: list[dict] = []
        self.closed = 0

    def new_page(self, viewport):
        self.viewports.append(viewport)
        page = FakePage(self)
        self.pages.append(page)
        return page

    def close(self):
        self.closed += 1


class FakePlaywright:
    def __init__(self, opts):
        self.opts = opts
        self.browser: FakeBrowser | None = None
        self.stopped = 0
        pw = self

        class _Chromium:
            def launch(self):
                if pw.opts.get("launch_error"):
                    raise pw.opts["launch_error"]
                pw.browser = FakeBrowser(pw.opts)
                return pw.browser

        self.chromium = _Chromium()

    def stop(self):
        self.stopped += 1


def _png(n: int) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (n % 256, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


@contextmanager
def fake_playwright(**opts):
    """Install a `playwright.sync_api` whose `sync_playwright().start()` is a FakePlaywright.
    Yields the list of FakePlaywright instances started."""
    started: list[FakePlaywright] = []

    class _Starter:
        def start(self):
            if opts.get("start_error"):
                raise opts["start_error"]
            pw = FakePlaywright(opts)
            started.append(pw)
            return pw

    pkg = types.ModuleType("playwright")
    api = types.ModuleType("playwright.sync_api")
    api.sync_playwright = _Starter
    pkg.sync_api = api
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "playwright", pkg)
        mp.setitem(sys.modules, "playwright.sync_api", api)
        yield started


def _new_threads(before: set) -> list[threading.Thread]:
    """Threads started since `before` that are still alive, after giving a stopped server's
    thread a moment to exit."""
    deadline = time.monotonic() + 2
    while True:
        alive = [t for t in threading.enumerate() if t not in before and t.is_alive()]
        if not alive or time.monotonic() > deadline:
            return alive
        time.sleep(0.01)


@contextmanager
def capture_env(root: Path, **opts):
    """A capture_multi built on `root` with the stand-in browser; closed afterwards if the
    module offers a way to close it."""
    with pytest.MonkeyPatch.context() as mp, fake_playwright(**opts) as started:
        mp.setattr(config, "ASSET_DIR", root)
        cap = judge_capture.browser_capture_multi_factory()
        try:
            yield cap, started[0]
        finally:
            close = getattr(cap, "close", None)
            if close is not None:
                close()


def _write(root: Path, rel: str, data: bytes) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


# --------------------------------------------------------------------------- positive controls


def test_captures_one_png_per_azimuth_at_that_azimuth(tmp_path):
    glb = _write(tmp_path, "seed/plant__gen.glb", b"glTF-real-bytes")
    with capture_env(tmp_path) as (cap, pw):
        pngs = cap(str(glb), [0, 90, 180, 270], 70)
        browser = pw.browser
        (page,) = browser.pages
    assert len(pngs) == 4 and all(p.startswith(b"\x89PNG") for p in pngs)
    assert len(set(pngs)) == 4  # each a screenshot of its own, in order
    assert page.shots == [
        "0deg 70deg auto",
        "90deg 70deg auto",
        "180deg 70deg auto",
        "270deg 70deg auto",
    ]
    assert page.glb_status == 200 and page.glb_body == b"glTF-real-bytes"
    assert page.mv_attrs["src"] == "/seed/plant__gen.glb"
    assert page.mv_attrs["camera-orbit"] == "0deg 70deg auto"
    assert browser.viewports == [{"width": 512, "height": 512}]
    # loaded, then settled past the progress bar, with the timeouts the module documents
    assert [(w[1], w[2]) for w in page.waits] == [(None, 120000), ("#mv", 10000)]
    assert page.waits[1][0] == judge_capture.MV_SETTLED
    assert page.closed


def test_one_page_load_serves_every_azimuth(tmp_path):
    """The GLB is loaded once per call, however many azimuths: the reason for the design."""
    glb = _write(tmp_path, "a.glb", b"x")
    with capture_env(tmp_path) as (cap, pw):
        cap(str(glb), list(range(0, 360, 45)), 75)
        assert len(pw.browser.goto_urls) == 1 and len(pw.browser.glb_urls) == 1


def test_sequential_calls_each_load_their_own_glb(tmp_path):
    a = _write(tmp_path, "a.glb", b"AAA")
    b = _write(tmp_path, "sub/b.glb", b"BBB")
    with capture_env(tmp_path) as (cap, pw):
        cap(str(a), [30], 75)
        cap(str(b), [10, 20], 60)
        first, second = pw.browser.pages
    assert first.glb_body == b"AAA" and second.glb_body == b"BBB"
    assert second.shots == ["10deg 60deg auto", "20deg 60deg auto"]


def test_empty_azimuth_list_returns_no_pngs(tmp_path):
    glb = _write(tmp_path, "a.glb", b"x")
    with capture_env(tmp_path) as (cap, pw):
        assert cap(str(glb), [], 75) == []
        assert pw.browser.pages[0].mv_attrs["camera-orbit"] == "30deg 75deg auto"


def test_a_page_error_still_closes_the_page(tmp_path):
    glb = _write(tmp_path, "a.glb", b"x")
    with capture_env(tmp_path, goto_error=RuntimeError("net::ERR")) as (cap, pw):
        with pytest.raises(RuntimeError, match="net::ERR"):
            cap(str(glb), [0], 70)
        assert pw.browser.pages[0].closed


def test_other_asset_paths_are_served_as_files(tmp_path):
    """Only /_render.html is generated; everything else is the static file under the root."""
    _write(tmp_path, "renders/1.png", b"PNGDATA")
    glb = _write(tmp_path, "a.glb", b"x")
    with capture_env(tmp_path) as (cap, pw):
        cap(str(glb), [0], 70)
        base = pw.browser.goto_urls[0].rsplit("/", 1)[0]
        with urllib.request.urlopen(f"{base}/renders/1.png", timeout=5) as r:
            assert r.read() == b"PNGDATA"


def test_settled_check_throws_when_the_bar_is_missing():
    """MV_SETTLED's contract: it throws, not passes, when the progress bar is gone."""
    s = judge_capture.MV_SETTLED
    assert "throw new Error('model-viewer progress bar not found" in s
    assert "getComputedStyle(bar).opacity === '0'" in s
    assert "if (!mv || !mv.loaded) return false;" in s


# --------------------------------------------------------------------------- regressions


@pytest.mark.parametrize(
    "name",
    [
        "a#b.glb",  # a fragment: the browser fetched /a
        "a?b.glb",  # a query: the browser fetched /a
        "50%41.glb",  # a percent sign: the server decoded %41 and looked for 50A.glb
        'say "hi".glb',  # a quote: ended the src attribute
        "x<y>&z.glb",
        "back\\slash.glb",  # a backslash, legal in a POSIX name, was turned into a directory
    ],
)
def test_the_page_loads_a_glb_whose_name_holds_url_or_html_syntax(tmp_path, name):
    if name == "back\\slash.glb" and os.sep == "\\":
        pytest.skip("a backslash is a separator on Windows")
    glb = _write(tmp_path, f"dgen_tmp/{name}", b"the-right-mesh")
    _write(tmp_path, "dgen_tmp/a", b"decoy")
    _write(tmp_path, "dgen_tmp/50A.glb", b"decoy")
    with capture_env(tmp_path) as (cap, pw):
        cap(str(glb), [0], 70)
        page = pw.browser.pages[0]
    assert (page.glb_status, page.glb_body) == (200, b"the-right-mesh"), page.mv_attrs


def test_unicode_and_spaces_in_the_name_still_load(tmp_path):
    """Positive control beside the reserved characters: these worked before and still do."""
    glb = _write(tmp_path, "seed/Quercus × rosacea été.glb", b"mesh")
    with capture_env(tmp_path) as (cap, pw):
        cap(str(glb), [0], 70)
        page = pw.browser.pages[0]
    assert (page.glb_status, page.glb_body) == (200, b"mesh")


def test_a_path_that_climbs_out_of_the_asset_root_is_refused(tmp_path):
    """`relative_to` is lexical: ASSET_DIR/../x.glb passed as `../x.glb`, the browser read
    /../x.glb as /x.glb, and the page rendered ASSET_DIR/x.glb: a different mesh, silently."""
    root = tmp_path / "assets"
    _write(root, "x.glb", b"decoy-inside-the-root")
    outside = _write(tmp_path, "x.glb", b"the-file-asked-for")
    with capture_env(root) as (cap, pw):
        with pytest.raises(ValueError):
            cap(str(root / ".." / "x.glb"), [0], 70)
        assert pw.browser.pages == []
    assert outside.read_bytes() == b"the-file-asked-for"


def test_a_dotdot_that_stays_inside_the_root_still_loads(tmp_path):
    glb = _write(tmp_path, "seed/x.glb", b"right")
    with capture_env(tmp_path) as (cap, pw):
        cap(str(tmp_path / "other" / ".." / "seed" / "x.glb"), [0], 70)
        page = pw.browser.pages[0]
    assert (page.glb_status, page.glb_body) == (200, b"right")
    assert glb.exists()


def test_the_glb_is_located_under_the_root_the_server_serves(tmp_path):
    """The server is rooted at ASSET_DIR as it was when the factory ran; the GLB's path was
    taken relative to ASSET_DIR as it is at call time. When the two differ (a test or script
    repointing config.ASSET_DIR), the page fetched the same relative path from the old root."""
    old, new = tmp_path / "old", tmp_path / "new"
    _write(old, "seed/x.glb", b"decoy-in-the-old-root")
    glb = _write(new, "seed/x.glb", b"asked-for")
    with pytest.MonkeyPatch.context() as mp, fake_playwright() as started:
        mp.setattr(config, "ASSET_DIR", old)
        cap = judge_capture.browser_capture_multi_factory()
        try:
            mp.setattr(config, "ASSET_DIR", new)
            with pytest.raises(ValueError):
                cap(str(glb), [0], 70)
            assert started[0].browser.pages == []
            # positive control: a GLB under the served root still renders
            mp.setattr(config, "ASSET_DIR", new)
            cap(str(old / "seed" / "x.glb"), [0], 70)
            assert started[0].browser.pages[0].glb_body == b"decoy-in-the-old-root"
        finally:
            getattr(cap, "close", lambda: None)()


def test_a_relative_asset_dir_is_served_from_where_it_pointed_at_build_time(tmp_path, monkeypatch):
    """A relative ASSET_DIR (BIO3D_DATA_DIR=data) was handed to the server as is, so the files
    served moved with the process's working directory."""
    _write(tmp_path / "proj", "assets/a.glb", b"right")
    _write(tmp_path / "elsewhere", "assets/a.glb", b"decoy")
    monkeypatch.chdir(tmp_path / "proj")
    with capture_env(Path("assets")) as (cap, pw):
        monkeypatch.chdir(tmp_path / "elsewhere")
        cap(str((tmp_path / "proj" / "assets" / "a.glb")), [0], 70)
        page = pw.browser.pages[0]
    assert (page.glb_status, page.glb_body) == (200, b"right")


def test_a_missing_glb_is_named_at_once_not_after_the_load_timeout(tmp_path):
    """A GLB that is not there opened a page and waited out the 120 s load timeout (the real
    one), to fail with a Playwright TimeoutError that names no file."""
    with capture_env(tmp_path) as (cap, pw):
        with pytest.raises(FileNotFoundError, match="nope.glb"):
            cap(str(tmp_path / "seed" / "nope.glb"), [0], 70)
        assert pw.browser.pages == []


def test_a_directory_is_not_a_glb(tmp_path):
    (tmp_path / "seed").mkdir()
    with capture_env(tmp_path) as (cap, pw):
        with pytest.raises(FileNotFoundError):
            cap(str(tmp_path / "seed"), [0], 70)
        assert pw.browser.pages == []


def test_an_idle_connection_does_not_stall_the_page(tmp_path):
    """The server handled one connection at a time, with no read timeout, so a connection
    that sends nothing (a speculative preconnect) held every later request: the page, then the
    GLB, waited behind it until the load timeout."""
    glb = _write(tmp_path, "a.glb", b"x")
    with capture_env(tmp_path, idle_connection_first=True) as (cap, pw):
        assert len(cap(str(glb), [0], 70)) == 1
        assert pw.browser.pages[0].glb_body == b"x"


def test_a_failed_browser_launch_leaves_no_server_running(tmp_path, monkeypatch):
    """`pw.chromium.launch()` raises when the downloaded browser is missing. The HTTP server
    thread was already serving and Playwright's driver already started; neither was stopped."""
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    before = set(threading.enumerate())
    with fake_playwright(launch_error=RuntimeError("Executable doesn't exist")) as started:
        with pytest.raises(RuntimeError, match="Executable doesn't exist"):
            judge_capture.browser_capture_multi_factory()
    assert started[0].stopped == 1
    assert _new_threads(before) == []


def test_a_failed_playwright_start_leaves_no_server_running(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    before = set(threading.enumerate())
    with fake_playwright(start_error=RuntimeError("driver")):
        with pytest.raises(RuntimeError, match="driver"):
            judge_capture.browser_capture_multi_factory()
    assert _new_threads(before) == []


def test_playwright_not_installed_leaves_no_server_running(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    before = set(threading.enumerate())
    with pytest.raises(ImportError):
        judge_capture.browser_capture_multi_factory()
    assert _new_threads(before) == []


def test_close_stops_the_browser_playwright_and_the_server(tmp_path, monkeypatch):
    """The factory started a server, Playwright and Chromium and handed back no way to stop
    any of them: each factory call in a long process kept all three until exit."""
    glb = _write(tmp_path, "a.glb", b"x")
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    before = set(threading.enumerate())
    with fake_playwright() as started:
        cap = judge_capture.browser_capture_multi_factory()
        cap(str(glb), [0], 70)
        url = started[0].browser.goto_urls[0]
        assert _new_threads(before) != []  # positive control: the server is running
        cap.close()
        cap.close()  # a second close is harmless
    pw = started[0]
    assert pw.browser.closed == 1 and pw.stopped == 1
    assert _new_threads(before) == []
    with pytest.raises(OSError):
        urllib.request.urlopen(url, timeout=2)


def test_close_still_stops_the_server_when_the_browser_close_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    before = set(threading.enumerate())
    with fake_playwright() as started:
        cap = judge_capture.browser_capture_multi_factory()

        def boom():
            raise RuntimeError("browser already gone")

        started[0].browser.close = boom
        with pytest.raises(RuntimeError, match="already gone"):
            cap.close()
    assert started[0].stopped == 1
    assert _new_threads(before) == []


def test_one_missing_glb_fails_only_its_own_output_in_a_batch(tmp_path, monkeypatch):
    """The refusals are per GLB: judge_render's batch records the bad output and renders the
    rest. Seen through the real caller, with the stand-in browser."""
    from app import judge_render
    from app.database import SessionLocal, init_db
    from app.models import Category, Generator, ModelOutput, Task

    init_db()
    root = Path(config.ASSET_DIR)
    _write(root, "seed/jc-good.glb", b"mesh")
    with SessionLocal() as db, fake_playwright() as started:
        cat = Category(slug="jc-cat", name="C")
        gen = Generator(slug="jc-gen", name="G")
        db.add_all([cat, gen])
        db.flush()
        task = Task(category_id=cat.id, title="jc-task", prompt="p")
        db.add(task)
        db.flush()
        outs = [
            ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=p, asset_format="glb")
            for p in ("seed/jc-missing.glb", "seed/jc-good.glb")
        ]
        db.add_all(outs)
        db.flush()
        cap = judge_capture.browser_capture_multi_factory()
        try:
            res = judge_render.render_contact_sheets(
                db, [o.id for o in outs], "multi4", capture_multi=cap
            )
        finally:
            getattr(cap, "close", lambda: None)()
            for o in outs:  # the ids are rolled back below and may be reused by other tests
                (root / judge_render.contact_sheet_path(o.id, "multi4")).unlink(missing_ok=True)
        db.rollback()
    assert (res["rendered"], res["errors"]) == (1, 1), res
    assert len(started[0].browser.pages) == 1  # only the good GLB opened a page


# --------------------------------------------------------------------------- properties


@pytest.fixture(scope="module")
def shared_capture(tmp_path_factory):
    """One factory for every hypothesis example (starting a server per example is slow)."""
    root = tmp_path_factory.mktemp("assets")
    with capture_env(root) as (cap, pw):
        yield cap, pw, root


_NAME_CHARS = st.characters(
    blacklist_categories=("Cs", "Cc"),  # no surrogates or control characters
    blacklist_characters="/\x00" + ("\\" if os.sep == "\\" else ""),
)
_names = (
    st.text(_NAME_CHARS, min_size=1, max_size=40)
    .filter(lambda s: s not in (".", "..") and s.strip() == s)
    .filter(lambda s: len(s.encode("utf-8")) <= 200)
)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(dirname=_names, filename=_names, data=st.binary(min_size=1, max_size=64))
def test_property_the_page_loads_exactly_the_file_asked_for(
    shared_capture, dirname, filename, data
):
    """For any file name a POSIX file system holds, the GLB the page fetches is that file's
    bytes, and the page's markup has exactly one model-viewer with the requested orbit."""
    cap, pw, root = shared_capture
    try:
        glb = _write(root, f"{dirname}/{filename}", data)
    except OSError:  # e.g. a name the file system refuses
        return
    try:
        cap(str(glb), [45], 60)
        page = pw.browser.pages[-1]
        assert (page.glb_status, page.glb_body) == (200, data), page.mv_attrs
        assert page.mv_attrs["id"] == "mv"
        assert page.mv_attrs["camera-orbit"] == "45deg 60deg auto"
        assert page.html.count("<model-viewer") == 1
    finally:
        glb.unlink()


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    azimuths=st.lists(st.integers(min_value=-(10**6), max_value=10**6), max_size=12),
    elev=st.integers(min_value=-180, max_value=180),
)
def test_property_one_shot_per_azimuth_in_order(shared_capture, azimuths, elev):
    """Duplicates, negatives and large values included: one PNG per azimuth, in the order
    given, each taken after the camera was set to that azimuth at `elev`."""
    cap, pw, root = shared_capture
    glb = _write(root, "prop/a.glb", b"x")
    pngs = cap(str(glb), azimuths, elev)
    page = pw.browser.pages[-1]
    assert len(pngs) == len(azimuths)
    assert page.shots == [f"{az}deg {elev}deg auto" for az in azimuths]
    first = azimuths[0] if azimuths else 30
    assert page.mv_attrs["camera-orbit"] == f"{first}deg {elev}deg auto"
    assert page.closed


_parts = st.lists(st.sampled_from(["..", ".", "a", "b"]), min_size=1, max_size=6)


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(parts=_parts)
def test_property_a_path_is_served_iff_it_stays_in_the_root(shared_capture, parts):
    """Whatever mix of `.` and `..`, a path is captured exactly when it normalises to a file
    under the root, and then it is that file that loads; otherwise ValueError, no page."""
    cap, pw, root = shared_capture
    rel = "/".join(parts) + ".glb"
    asked = os.path.normpath(os.path.join(str(root), rel))
    inside = os.path.commonpath([asked, str(root)]) == str(root)
    n_pages = len(pw.browser.pages)
    if inside:
        Path(asked).parent.mkdir(parents=True, exist_ok=True)
        Path(asked).write_bytes(rel.encode())
        try:
            cap(str(root) + "/" + rel, [0], 70)
            page = pw.browser.pages[-1]
            assert (page.glb_status, page.glb_body) == (200, rel.encode())
        finally:
            os.unlink(asked)
    else:
        with pytest.raises(ValueError):
            cap(str(root) + "/" + rel, [0], 70)
        assert len(pw.browser.pages) == n_pages
