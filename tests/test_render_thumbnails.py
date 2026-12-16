"""Tests for scripts/render_thumbnails.py — the Playwright half of the card thumbnails.

Playwright, the browser and the running server are all faked: `playwright.sync_api` is replaced
in sys.modules by a stub whose page records what the script asks of it, and the script's DB is a
private in-memory SQLite (the suite's shared DB holds other modules' outputs, and the script
selects every GLB output, so exact counts are only possible on a DB of our own).

The fake page resolves the `src` the script hands to `evaluate` the way the browser would (against
the page URL), so a test can say which file a capture would really have requested. What the
injected JS then does with that string was checked by hand in headless Chromium; see the PR.
"""

from __future__ import annotations

import sys
import types
from urllib.parse import unquote, urljoin, urlsplit

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import scripts.render_thumbnails as rt
from app.models import Base, Category, Critique, Generator, ModelOutput, Task
from app.storage import LocalStorageBackend
from app.thumbnails import thumbnail_rel_path
from scripts.judge_capture import MV_SETTLED

BASE = "http://app.test:8000"


# ── fakes ────────────────────────────────────────────────────────────────────────────────────


def requested_path(src: str) -> str:
    """The decoded URL path a browser on BASE/arena would fetch for a model-viewer `src`."""
    parts = urlsplit(urljoin(f"{BASE}/arena", src))
    return unquote(parts.path)


class FakeLocator:
    def __init__(self, page, selector):
        self.page = page
        self.selector = selector

    def screenshot(self):
        assert self.selector == "#thumb"
        self.page.screenshots += 1
        return b"\x89PNG:" + self.page.last_src.encode("utf-8", "surrogatepass")


class FakePage:
    """Records the calls; `outcome(src)` decides each evaluate(): True/False or an exception."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.gotos: list[tuple[str, str | None]] = []
        self.waits: list[tuple[str, object, int | None]] = []
        self.evaluated: list[tuple[str, object]] = []
        self.screenshots = 0
        self.last_src = ""

    def goto(self, url, wait_until=None):
        self.gotos.append((url, wait_until))

    def wait_for_function(self, expr, arg=None, timeout=None):
        self.waits.append((expr, arg, timeout))

    def evaluate(self, script, arg):
        self.evaluated.append((script, arg))
        self.last_src = arg
        result = self.outcome(arg)
        if isinstance(result, BaseException):
            raise result
        return result

    def locator(self, selector):
        return FakeLocator(self, selector)


class FakeBrowser:
    def __init__(self, page):
        self.page = page
        self.closed = False
        self.viewport = None
        self.launch_args = None

    def new_page(self, viewport=None):
        self.viewport = viewport
        return self.page

    def close(self):
        self.closed = True


class FakePlaywright:
    def __init__(self, browser, launch_error=None):
        self.browser = browser
        self.launch_error = launch_error
        self.chromium = self

    def launch(self, args=None):
        if self.launch_error is not None:
            raise self.launch_error
        self.browser.launch_args = args
        return self.browser

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeStorage(LocalStorageBackend):
    """Local storage whose exists() raises for chosen keys (an S3 403/5xx, say)."""

    def __init__(self, root, broken=()):
        super().__init__(root)
        self.broken = set(broken)

    def exists(self, rel_path):
        if rel_path in self.broken:
            raise PermissionError(f"403 on HEAD {rel_path}")
        return super().exists(rel_path)


class Harness:
    def __init__(self, monkeypatch, tmp_path):
        self.engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
        Base.metadata.create_all(self.engine)
        self.closed_sessions = 0
        harness = self

        class CountingSession(Session):
            def close(self):
                harness.closed_sessions += 1
                super().close()

        self.Session = sessionmaker(bind=self.engine, class_=CountingSession)
        self.store = FakeStorage(tmp_path / "assets")
        self.page = FakePage(lambda src: True)
        self.browser = FakeBrowser(self.page)
        self.playwright = FakePlaywright(self.browser)
        self.monkeypatch = monkeypatch
        monkeypatch.setattr(rt, "SessionLocal", self.Session)
        monkeypatch.setattr(rt, "get_storage", lambda: self.store)
        sync_api = types.ModuleType("playwright.sync_api")
        sync_api.sync_playwright = lambda: self.playwright
        pkg = types.ModuleType("playwright")
        pkg.sync_api = sync_api
        monkeypatch.setitem(sys.modules, "playwright", pkg)
        monkeypatch.setitem(sys.modules, "playwright.sync_api", sync_api)

        with self.Session() as db:
            cat = Category(slug="c", name="Plants")
            db.add(cat)
            db.flush()
            task = Task(category_id=cat.id, title="t", prompt="p")
            gen = Generator(slug="g", name="G")
            db.add_all([task, gen])
            db.commit()
            self.task_id, self.gen_id = task.id, gen.id

    def add_output(self, asset_path, *, fmt="glb", gold=False, thumb=None):
        """thumb: None (no Critique), "row" (Critique, no render_path), "missing" (render_path
        whose file is gone), "present" (render_path whose file exists)."""
        with self.Session() as db:
            o = ModelOutput(
                task_id=self.task_id,
                generator_id=self.gen_id,
                asset_path=asset_path,
                asset_format=fmt,
                is_gold=gold,
            )
            db.add(o)
            db.flush()
            if thumb is not None:
                rel = None if thumb == "row" else thumbnail_rel_path(o.id)
                db.add(Critique(output_id=o.id, render_path=rel, critic_note="keep"))
                if thumb == "present":
                    self.store.save(rel, b"old-png")
            db.commit()
            return o.id

    def run(self, *argv):
        self.monkeypatch.setattr(sys, "argv", ["render_thumbnails.py", "--base", BASE, *argv])
        self.closed_sessions = 0  # count only the sessions main() itself closes
        return rt.main()

    def rendered_ids(self):
        """Output ids whose stored thumbnail is a fresh capture (not the seeded b"old-png")."""
        with self.Session() as db:
            crits = db.execute(select(Critique)).scalars().all()
            return {
                c.output_id
                for c in crits
                if c.render_path
                and LocalStorageBackend.exists(self.store, c.render_path)  # bypass `broken`
                and self.store.read(c.render_path).startswith(b"\x89PNG:")
            }

    def critique(self, output_id):
        with self.Session() as db:
            return db.execute(
                select(Critique).where(Critique.output_id == output_id)
            ).scalar_one_or_none()


@pytest.fixture
def h(monkeypatch, tmp_path):
    harness = Harness(monkeypatch, tmp_path)
    yield harness
    harness.engine.dispose()


# ── regression: the asset path reaches the browser as a URL, not as markup ──────────────────


@pytest.mark.parametrize(
    "asset",
    [
        "seed/a#1.glb",  # '#' used to start a fragment: the browser fetched /assets/seed/a
        "seed/q?.glb",  # '?' used to start a query string: /assets/seed/q
        'seed/x" onload="1.glb',  # '"' closed the src attribute and added an attribute
        "seed/50%25.glb",  # a literal '%' must not be read as an escape
        "seed/<b>.glb",
        "seed/with space.glb",
        "seed/ünïcødé/蘑菇.glb",
    ],
)
def test_the_src_handed_to_the_page_requests_the_asset_file(h, asset):
    oid = h.add_output(asset)
    assert h.run() == 0
    [(_, src)] = h.page.evaluated
    parts = urlsplit(urljoin(f"{BASE}/arena", src))
    assert (parts.query, parts.fragment) == ("", "")
    assert requested_path(src) == f"/assets/{asset}"
    assert h.rendered_ids() == {oid}


def test_a_plain_asset_path_still_requests_the_same_url(h):
    """Positive control: an ordinary path is unchanged by the encoding."""
    oid = h.add_output("seed/task1__gen.glb")
    assert h.run() == 0
    [(_, src)] = h.page.evaluated
    assert src == "/assets/seed/task1__gen.glb"
    assert h.rendered_ids() == {oid}


def test_inject_sets_src_through_the_dom_not_through_markup():
    """The browser half of the fix (checked by hand in Chromium): the src is a DOM attribute
    value, so no character of it can be parsed as HTML."""
    assert "m.setAttribute('src', src);" in rt.INJECT
    assert "src=" not in rt.INJECT  # no src attribute written as markup
    assert "+ src" not in rt.INJECT and "+ asset" not in rt.INJECT


# ── regression: one output's storage error does not abort the batch ─────────────────────────


def test_a_storage_error_on_one_output_is_reported_and_the_rest_render(h, capsys):
    broken = h.add_output("seed/broken.glb", thumb="missing")
    done = h.add_output("seed/done.glb", thumb="present")
    fresh = h.add_output("seed/fresh.glb")
    h.store.broken = {thumbnail_rel_path(broken)}

    assert h.run() == 0

    out = capsys.readouterr().out
    assert f"  error id={broken} seed/broken.glb: 403 on HEAD {thumbnail_rel_path(broken)}" in out
    assert "3 GLB outputs · 1 already have thumbnails · rendering 1" in out
    assert "done: rendered 1, skipped 1, errors 1" in out
    assert h.rendered_ids() == {fresh}
    assert h.store.read(thumbnail_rel_path(done)) == b"old-png"
    assert [requested_path(src) for _, src in h.page.evaluated] == ["/assets/seed/fresh.glb"]


def test_without_a_storage_error_the_same_outputs_render_and_skip(h, capsys):
    """Positive control for the test above: same rows, healthy storage."""
    missing = h.add_output("seed/broken.glb", thumb="missing")
    h.add_output("seed/done.glb", thumb="present")
    fresh = h.add_output("seed/fresh.glb")

    assert h.run() == 0

    assert "done: rendered 2, skipped 1, errors 0" in capsys.readouterr().out
    assert h.rendered_ids() == {missing, fresh}


# ── regression: --limit must not be negative ────────────────────────────────────────────────


@pytest.mark.parametrize("bad", ["-1", "-3"])
def test_a_negative_limit_is_refused_before_anything_renders(h, capsys, bad):
    """`todo[:-1]` used to render every output but the last one and report success."""
    for i in range(3):
        h.add_output(f"seed/{i}.glb")
    with pytest.raises(SystemExit) as exc:
        h.run("--limit", bad)
    assert exc.value.code == 2
    assert "--limit" in capsys.readouterr().err
    assert h.page.evaluated == []
    assert h.rendered_ids() == set()


@pytest.mark.parametrize(("limit", "expected"), [("0", 3), ("1", 1), ("2", 2), ("3", 3), ("9", 3)])
def test_a_non_negative_limit_caps_the_batch(h, capsys, limit, expected):
    ids = [h.add_output(f"seed/{i}.glb") for i in range(3)]
    assert h.run("--limit", limit) == 0
    rendered = h.rendered_ids()
    assert len(rendered) == expected and rendered <= set(ids)
    assert f"rendering {expected}" in capsys.readouterr().out


@pytest.mark.parametrize("bad", ["x", "1.5", ""])
def test_a_non_integer_limit_is_refused(h, bad):
    with pytest.raises(SystemExit) as exc:
        h.run("--limit", bad)
    assert exc.value.code == 2


# ── current behaviour, pinned ───────────────────────────────────────────────────────────────


def test_selects_only_non_gold_glb_outputs(h):
    glb = h.add_output("seed/a.glb")
    h.add_output("gold/task1__bad.glb", gold=True)
    h.add_output("seed/a.pdb", fmt="pdb")
    assert h.run() == 0
    assert h.rendered_ids() == {glb}


def test_the_page_is_an_app_page_that_loads_model_viewer(h):
    h.add_output("seed/a.glb")
    assert h.run() == 0
    assert h.page.gotos == [(f"{BASE}/arena", "domcontentloaded")]
    assert h.page.waits[0] == ("() => !!customElements.get('model-viewer')", None, 15000)
    assert h.browser.viewport == {"width": 420, "height": 420}
    assert "--use-angle=swiftshader" in h.browser.launch_args
    assert h.page.evaluated[0][0] == rt.INJECT
    assert h.browser.closed
    assert h.closed_sessions == 1


def test_a_loaded_model_waits_for_the_progress_bar_then_stores(h, capsys):
    oid = h.add_output("seed/a.glb", thumb="row")
    assert h.run() == 0
    assert h.page.waits[1] == (MV_SETTLED, "#thumb", 10000)
    crit = h.critique(oid)
    assert crit.render_path == thumbnail_rel_path(oid)
    assert crit.status == "ok"
    assert crit.critic_note == "keep"
    assert "warn" not in capsys.readouterr().out


def test_a_model_that_did_not_load_is_captured_anyway_with_a_warning(h, capsys):
    """Today's documented behaviour (see 'Needs owner decision' in the PR): no settle wait,
    a warning, and the capture is stored."""
    oid = h.add_output("seed/a.glb")
    h.page.outcome = lambda src: False
    assert h.run() == 0
    assert len(h.page.waits) == 1  # only the customElements wait, no MV_SETTLED
    assert f"  warn  id={oid} model not loaded (captured anyway)" in capsys.readouterr().out
    assert h.rendered_ids() == {oid}


def test_force_re_renders_outputs_that_already_have_thumbnails(h, capsys):
    done = h.add_output("seed/done.glb", thumb="present")
    assert h.run("--force") == 0
    assert "1 GLB outputs · 0 already have thumbnails · rendering 1" in capsys.readouterr().out
    assert h.rendered_ids() == {done}


def test_a_failed_capture_is_counted_rolled_back_and_the_batch_goes_on(h, capsys):
    bad = h.add_output("seed/bad.glb")
    good = h.add_output("seed/good.glb")
    h.page.outcome = lambda src: (
        RuntimeError("page crashed") if requested_path(src).endswith("bad.glb") else True
    )
    assert h.run() == 0
    out = capsys.readouterr().out
    assert f"  error id={bad} seed/bad.glb: page crashed" in out
    assert "done: rendered 1, skipped 0, errors 1" in out
    assert h.rendered_ids() == {good}
    assert h.critique(bad) is None


def test_a_failed_db_commit_is_rolled_back_and_counted(h, capsys, monkeypatch):
    a = h.add_output("seed/a.glb")
    b = h.add_output("seed/b.glb")
    calls = []
    real = rt.store_thumbnail

    def flaky(db, o, png, storage):
        calls.append(o.id)
        if o.id == a:
            raise ValueError("flush failed")
        return real(db, o, png, storage=storage)

    monkeypatch.setattr(rt, "store_thumbnail", flaky)
    assert h.run() == 0
    assert "done: rendered 1, skipped 0, errors 1" in capsys.readouterr().out
    assert calls == [a, b]
    assert h.rendered_ids() == {b}


def test_progress_is_printed_every_25_renders(h, capsys):
    for i in range(26):
        h.add_output(f"seed/{i}.glb")
    assert h.run() == 0
    out = capsys.readouterr().out
    assert out.count("…25 rendered") == 1
    assert "done: rendered 26, skipped 0, errors 0" in out
    assert "(thumbnails stored under renders/)" in out


def test_a_browser_launch_failure_propagates_and_closes_the_db(h):
    h.add_output("seed/a.glb")
    h.playwright.launch_error = RuntimeError("no chromium")
    with pytest.raises(RuntimeError, match="^no chromium$"):
        h.run()
    assert h.closed_sessions == 1


def test_no_outputs_renders_nothing(h, capsys):
    assert h.run() == 0
    out = capsys.readouterr().out
    assert "0 GLB outputs · 0 already have thumbnails · rendering 0" in out
    assert "done: rendered 0, skipped 0, errors 0" in out
    assert h.page.evaluated == []


# ── properties ──────────────────────────────────────────────────────────────────────────────

_PROPS = settings(
    max_examples=200,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

# Path segments: any text but '/' (the separator), NUL and lone surrogates (not storable as a
# filename on any backend). '.' and '..' are excluded: the browser normalises them away before
# the request, exactly as it would for an unencoded path, so they are not this function's job.
_segment = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="/\x00"),
    min_size=1,
    max_size=12,
).filter(lambda s: s not in (".", ".."))
_asset_paths = st.lists(_segment, min_size=1, max_size=4).map("/".join)


@_PROPS
@given(asset=_asset_paths)
def test_asset_src_round_trips_any_path_to_the_same_file(asset):
    src = rt.asset_src(asset)
    assert src.isascii()
    assert not any(c in src for c in "\"'<> #?\\")
    assert requested_path(src) == f"/assets/{asset}"


@_PROPS
@given(asset=_asset_paths)
def test_asset_src_is_the_identity_on_already_safe_paths(asset):
    safe = "".join(c for c in asset if c.isascii() and (c.isalnum() or c in "/_-.")).strip("/")
    if not safe or any(seg in ("", ".", "..") for seg in safe.split("/")):
        return
    assert rt.asset_src(safe) == f"/assets/{safe}"


_row = st.fixed_dictionaries(
    {
        "thumb": st.sampled_from([None, "row", "missing", "present"]),
        "exists_raises": st.booleans(),
        "outcome": st.sampled_from(["loaded", "not_loaded", "raises"]),
    }
)


@settings(
    max_examples=60,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(rows=st.lists(_row, max_size=8), force=st.booleans(), limit=st.integers(0, 10))
def test_every_selected_output_is_rendered_skipped_or_errored_exactly_once(
    monkeypatch, tmp_path_factory, rows, force, limit
):
    """The batch accounts for every output: an exists() failure is that output's error and
    nothing else's, the counts in the summary match what was stored, and --limit caps renders."""
    import io
    from contextlib import redirect_stdout

    with monkeypatch.context() as mp:
        h = Harness(mp, tmp_path_factory.mktemp("prop"))
        try:
            ids = [h.add_output(f"seed/{i}.glb", thumb=r["thumb"]) for i, r in enumerate(rows)]
            by_path = {f"/assets/seed/{i}.glb": r for i, r in enumerate(rows)}
            h.store.broken = {
                thumbnail_rel_path(oid)
                for oid, r in zip(ids, rows)
                if r["exists_raises"] and r["thumb"] in ("missing", "present")
            }

            def outcome(src):
                kind = by_path[requested_path(src)]["outcome"]
                return {"loaded": True, "not_loaded": False}.get(kind, RuntimeError("boom"))

            h.page.outcome = outcome
            buf = io.StringIO()
            with redirect_stdout(buf):
                assert h.run(*(["--force"] if force else []), "--limit", str(limit)) == 0

            check_errors = 0 if force else len(h.store.broken)
            skipped = (
                0
                if force
                else sum(
                    1
                    for oid, r in zip(ids, rows)
                    if r["thumb"] == "present" and thumbnail_rel_path(oid) not in h.store.broken
                )
            )
            candidates = len(rows) - skipped - check_errors
            attempted = min(candidates, limit) if limit else candidates
            attempted_rows = [by_path[requested_path(src)] for _, src in h.page.evaluated]
            assert len(attempted_rows) == attempted
            render_errors = sum(1 for r in attempted_rows if r["outcome"] == "raises")
            rendered = attempted - render_errors
            assert (
                f"done: rendered {rendered}, skipped {skipped}, "
                f"errors {check_errors + render_errors}"
            ) in buf.getvalue()
            assert len(h.rendered_ids()) == rendered
        finally:
            h.engine.dispose()
