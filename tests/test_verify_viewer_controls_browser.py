"""Real-browser regressions for scripts/archive/verify_viewer_controls.py.

The script drives the arena's viewer toolbar in Chromium, so its failures only show against the
real `viewer.js` and the real model-viewer: a mocked page would encode what this file is checking.
Each test serves a page made of those two files plus the arena's own slot markup (asserted
against `app/templates/arena.html` below, so the stand-in cannot drift from the page it copies),
mounts a GLB pair the way `arena.js` does, and runs the script exactly as `python <script>` would.
The script's hard-coded `http://127.0.0.1:8099` is redirected to this server by wrapping
`page.goto`; nothing else about Playwright is replaced.

Skipped without the Python Playwright package and a launchable Chromium (CI has neither, as for
tests/test_viewer_lod_upgrade.py). The fake-page tests in tests/test_verify_viewer_controls.py
cover the same logic everywhere.
"""

from __future__ import annotations

import contextlib
import http.server
import io
import runpy
import shutil
import socketserver
import sys
import threading
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "archive" / "verify_viewer_controls.py"
VIEWER_JS = REPO / "app" / "static" / "viewer.js"
MODEL_VIEWER = REPO / "app" / "static" / "vendor" / "model-viewer-3.5.0.min.js"
ARENA_HTML = REPO / "app" / "templates" / "arena.html"
ARENA_JS = REPO / "app" / "static" / "arena.js"
SCRIPT_BASE = "http://127.0.0.1:8099"

# The arena's two slots, copied verbatim from arena.html (checked below).
SLOT_A = '<div class="viewer-slot" id="slot-a"></div>'
SLOT_B = '<div class="viewer-slot" id="slot-b"></div>'

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<script type="module" src="model-viewer-3.5.0.min.js"></script>
<script src="viewer.js"></script>
<style>.viewer-slot{width:400px;height:400px;display:inline-block;position:relative}</style>
</head><body>
<section class="arena" data-can-flag="%(can_flag)s">
%(slot_a)s
%(slot_b)s
</section>
<script>
// As arena.js renderPair: the flag callback only where data-can-flag is "true".
const canFlag = () => document.querySelector(".arena")?.dataset.canFlag === "true";
const mount = (id, url, oid, fmt = "glb") => window.Taxon3DViewer.mount(document.getElementById(id),
  {url: url, format: fmt, output_id: oid}, canFlag() ? (btn) => {} : null);
mount("slot-a", "a.glb", 1);
mount("slot-b", "b.glb", 2, "%(b_format)s");
window.Taxon3DViewer.syncPair(document.getElementById("slot-a"), document.getElementById("slot-b"));
%(extra)s
</script></body></html>"""

# A fullscreen transition that takes `ms` to settle, as an animated (headed) one does. Chromium's
# own transition is not altered; each request is only started later.
SLOW_FULLSCREEN = """
(() => {
  const ms = %d;
  const req = Element.prototype.requestFullscreen;
  Element.prototype.requestFullscreen = function () {
    return new Promise((ok, no) => setTimeout(() => req.call(this).then(ok, no), ms));
  };
  const exit = Document.prototype.exitFullscreen;
  Document.prototype.exitFullscreen = function () {
    return new Promise((ok, no) => setTimeout(() => exit.call(this).then(ok, no), ms));
  };
})();
"""


def _chromium_ok() -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as p:
            p.chromium.launch(args=["--no-sandbox"]).close()
    except Exception:  # noqa: BLE001 - any launch failure means "no browser here"
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _chromium_ok(), reason="needs the Python Playwright package and a launchable Chromium"
)


def test_the_stand_in_page_copies_the_arena_markup():
    html = ARENA_HTML.read_text()
    assert SLOT_A in html and SLOT_B in html
    assert "data-can-flag=\"{{ 'true' if internal_pages() else 'false' }}\"" in html
    js = ARENA_JS.read_text()
    assert 'dataset.canFlag === "true"' in js
    assert "canFlag() ? (btn) => flagOutput(data.a.output_id, btn) : null" in js


@pytest.fixture()
def site(tmp_path):
    """Serve a page per test; returns (write(name, html), base_url)."""
    import trimesh

    shutil.copy(VIEWER_JS, tmp_path / "viewer.js")
    shutil.copy(MODEL_VIEWER, tmp_path / MODEL_VIEWER.name)
    (tmp_path / "a.glb").write_bytes(trimesh.creation.box().export(file_type="glb"))
    (tmp_path / "b.glb").write_bytes(trimesh.creation.icosphere().export(file_type="glb"))

    def write(*, can_flag: bool, extra: str = "", b_format: str = "glb"):
        (tmp_path / "index.html").write_text(
            PAGE
            % {
                "can_flag": "true" if can_flag else "false",
                "extra": extra,
                "slot_a": SLOT_A,
                "slot_b": SLOT_B,
                "b_format": b_format,
            }
        )

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(tmp_path), **kw)

        def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler's signature
            pass

    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as httpd:
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        yield write, f"http://127.0.0.1:{httpd.server_address[1]}"
        httpd.shutdown()


def _redirecting_playwright(base: str, opened: list):
    """A `playwright.sync_api` whose pages go to `base` instead of the script's :8099."""
    import playwright.sync_api as real

    class Page:
        def __init__(self, page):
            self._page = page

        def goto(self, url, **kw):
            assert url.startswith(SCRIPT_BASE), url
            return self._page.goto(base + url[len(SCRIPT_BASE) :], **kw)

        def __getattr__(self, name):
            return getattr(self._page, name)

    class Browser:
        def __init__(self, browser):
            self._browser = browser
            opened.append(browser)

        def new_page(self, **kw):
            return Page(self._browser.new_page(**kw))

        def __getattr__(self, name):
            return getattr(self._browser, name)

    class Chromium:
        def __init__(self, chromium):
            self._chromium = chromium

        def launch(self, **kw):
            return Browser(self._chromium.launch(**kw))

    class Pw:
        def __init__(self, pw):
            self._pw = pw
            self.chromium = Chromium(pw.chromium)

        def __getattr__(self, name):
            return getattr(self._pw, name)

    class Manager:
        def __init__(self):
            self._cm = real.sync_playwright()

        def start(self):
            return Pw(self._cm.start())

        def __enter__(self):
            return Pw(self._cm.__enter__())

        def __exit__(self, *exc):
            return self._cm.__exit__(*exc)

    mod = types.ModuleType("playwright.sync_api")
    mod.__dict__.update(real.__dict__)
    mod.sync_playwright = Manager
    return mod


def _run_script(monkeypatch, base: str) -> tuple[int, str, list]:
    """Run the script as `python <script>` would; return (exit status, stdout, browsers)."""
    opened: list = []
    monkeypatch.setitem(sys.modules, "playwright.sync_api", _redirecting_playwright(base, opened))
    out = io.StringIO()
    code = None
    with contextlib.redirect_stdout(out):
        try:
            runpy.run_path(str(SCRIPT), run_name="__main__")
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), opened


def test_public_instance_pair_passes(site, monkeypatch):
    """Positive control: two buttons per slot, both behave."""
    write, base = site
    write(can_flag=False)
    code, out, _ = _run_script(monkeypatch, base)
    assert (code, out) == (0, "FAILURES: NONE — viewer-controls checks pass\n")


def test_internal_instance_flag_button_is_not_a_failure(site, monkeypatch):
    """A default local boot is the internal instance, which adds the curator's flag button.

    Before the fix the script demanded exactly two `.viewer-ctl` per slot and failed every
    default run with `expected 2 .viewer-ctl per slot, got A=3 B=3`.
    """
    write, base = site
    write(can_flag=True)
    code, out, _ = _run_script(monkeypatch, base)
    assert (code, out) == (0, "FAILURES: NONE — viewer-controls checks pass\n")


def test_missing_toolbar_is_reported_and_the_other_checks_still_run(site, monkeypatch):
    """Slot A without its toolbar: the report names it instead of a TypeError traceback.

    Before the fix the Reset step clicked `querySelector(...)` = null, the TypeError escaped as a
    Playwright Error, and the failure list (which already held the toolbar failure) never printed.
    """
    write, base = site
    write(
        can_flag=False,
        extra='document.querySelectorAll("#slot-a .viewer-controls").forEach(e => e.remove());',
    )
    code, out, opened = _run_script(monkeypatch, base)
    assert code == 1
    assert out == (
        "FAILURES: ["
        "\"slot A toolbar: expected one 'Reset view' and one 'Fullscreen' .viewer-ctl "
        '(plus at most one curator flag), got []", '
        "\"Reset not checked: #slot-a has no 'Reset view' button\", "
        "\"Fullscreen not checked: #slot-a has no 'Fullscreen' button\"]\n"
    )
    assert [b.is_connected() for b in opened] == [False]


def test_slow_fullscreen_transition_is_waited_for(site, monkeypatch):
    """A fullscreen change that takes longer than the old fixed 300 ms wait still passes.

    Before the fix both fullscreen reads came 300 ms after the click; Chromium's own exit takes
    ~140 ms headless and ~310 ms at 4x CPU throttling, so a slow machine (or a headed browser's
    animation) reported a toolbar that works as broken.
    """
    write, base = site
    write(can_flag=False, extra=SLOW_FULLSCREEN % 500)
    code, out, _ = _run_script(monkeypatch, base)
    assert (code, out) == (0, "FAILURES: NONE — viewer-controls checks pass\n")


def test_fullscreen_that_never_happens_fails(site, monkeypatch):
    """Control for the wait: a fullscreen request that never settles is still a failure."""
    write, base = site
    write(
        can_flag=False,
        extra="Element.prototype.requestFullscreen = function () { return new Promise(() => {}); };",
    )
    code, out, _ = _run_script(monkeypatch, base)
    assert code == 1
    assert out == ("FAILURES: ['Fullscreen did not enter on #slot-a (timeout)']\n")


def test_not_a_mesh_pair_skips(site, monkeypatch):
    """B holds no model-viewer (viewer.js's "Unsupported format" card): a graceful SKIP."""
    write, base = site
    write(can_flag=False, b_format="obj")
    code, out, _ = _run_script(monkeypatch, base)
    assert (code, out) == (0, "SKIP: current pair is not GLB/GLB — reload to get a mesh pair\n")
