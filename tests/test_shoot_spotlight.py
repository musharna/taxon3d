"""scripts/shoot_spotlight.py: the real-execution check for the /spotlight routes.

The script starts uvicorn in a subprocess and talks to it over HTTP. Here the subprocess is
replaced by a fake process and every `urlopen` is routed to an in-process TestClient against a
private SQLite file the script's own seeding function fills, so `main()` runs end to end, with
the real templates, without a server, a port or a network.

Importing the script mutates `os.environ` (it points BIO3D_DATA_DIR at its own temp dir before
the app is imported). The environment is restored right after the import below so later tests
and their subprocesses keep the suite's isolated data dir; `app.config` is imported first so
the suite's config is frozen under the suite's environment, not the script's.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import types
import urllib.error
from contextlib import contextmanager
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

import app.config  # noqa: F401  (freeze config under the suite's env first)
import app.database  # noqa: F401

_saved_env = dict(os.environ)
import scripts.shoot_spotlight as ss  # noqa: E402

os.environ.clear()
os.environ.update(_saved_env)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "shoot_spotlight.py"


# ---------------------------------------------------------------------------- fakes


class FakeProc:
    """Stands in for the uvicorn Popen: records the command and what teardown did."""

    def __init__(self, cmd=None, *, poll_rc=None, wait_timeouts=0, **kwargs):
        self.cmd = cmd
        self.kwargs = kwargs
        self.returncode = poll_rc
        self._wait_timeouts = wait_timeouts
        self.terminated = False
        self.killed = False
        self.waits = 0

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.waits += 1
        if self._wait_timeouts:
            self._wait_timeouts -= 1
            raise subprocess.TimeoutExpired("uvicorn", timeout)
        if self.returncode is None:
            self.returncode = -15
        return self.returncode


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200):
        super().__init__(body)
        self.status = status
        self.closed_by_caller = False

    def close(self):
        self.closed_by_caller = True
        super().close()


def _http_error(url: str, code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, f"HTTP {code}", {}, io.BytesIO(b""))


class Harness:
    """Routes the script's HTTP calls to a TestClient and records what happened."""

    def __init__(self, client, monkeypatch):
        self.client = client
        self.monkeypatch = monkeypatch
        self.procs: list[FakeProc] = []
        self.responses: list[FakeResponse] = []
        self.rewrite = {}  # path -> callable(html) -> html
        self.proc_kwargs = {}

    def urlopen(self, url, timeout=None):
        path = urlsplit(url).path
        r = self.client.get(path)
        if r.status_code >= 400:
            raise _http_error(url, r.status_code)
        body = r.text
        if path in self.rewrite:
            body = self.rewrite[path](body)
        resp = FakeResponse(body.encode(), r.status_code)
        self.responses.append(resp)
        return resp

    def popen(self, cmd, **kwargs):
        p = FakeProc(cmd, **{**self.proc_kwargs, **kwargs})
        self.procs.append(p)
        return p

    def install(self, argv=()):
        self.monkeypatch.setattr(sys, "argv", ["shoot_spotlight.py", *argv])
        self.monkeypatch.setattr(ss.urllib.request, "urlopen", self.urlopen)
        self.monkeypatch.setattr(ss.subprocess, "Popen", self.popen)
        self.monkeypatch.setattr(ss.time, "sleep", lambda _s: None)


@pytest.fixture
def private_db(tmp_path, monkeypatch):
    """A private SQLite file the script's seeding writes to; GLBs land under tmp_path."""
    from app import config
    from app.database import ensure_schema

    engine = create_engine(f"sqlite:///{tmp_path / 'shoot.db'}")
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path / "assets")
    (tmp_path / "assets").mkdir()
    monkeypatch.setattr(ss, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setattr(ss, "init_db", lambda: ensure_schema(engine))
    yield engine
    engine.dispose()


@pytest.fixture
def harness(private_db, monkeypatch):
    from fastapi.testclient import TestClient

    from app import config
    from app.database import get_db
    from app.main import app as web_app

    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)

    def _db():
        db = Session(private_db)
        try:
            yield db
        finally:
            db.close()

    web_app.dependency_overrides[get_db] = _db
    try:
        with TestClient(web_app) as client:
            h = Harness(client, monkeypatch)
            h.install()
            yield h
    finally:
        web_app.dependency_overrides.pop(get_db, None)


# ------------------------------------------------- end to end against the real pages


def test_main_passes_against_the_real_spotlight_pages(harness, capsys):
    """Positive control and regression: the index now reads "Subject spotlight", and the
    script asserted "Subject Spotlight", so every run of the script failed at its first check."""
    ss.main()
    out = capsys.readouterr().out
    assert "All real-execution checks passed." in out
    assert "[OK] GET /spotlight/does-not-exist-xyz → 404" in out
    slug = ss.spotlight.SPOTLIGHTS[0]["slug"]
    assert f"[OK] GET /spotlight/{slug} → 200, 2 .spotlight-card elements" in out
    (proc,) = harness.procs
    assert proc.terminated and proc.returncode is not None


def test_index_check_fails_when_the_seeded_subject_is_not_listed(harness):
    slug = ss.spotlight.SPOTLIGHTS[0]["slug"]
    harness.rewrite["/spotlight"] = lambda html: html.replace(f'href="/spotlight/{slug}"', "")
    with pytest.raises(AssertionError, match="does not link"):
        ss.main()


def test_index_check_fails_without_the_spotlight_header(harness):
    harness.rewrite["/spotlight"] = lambda html: html.replace("Subject spotlight", "Something")
    with pytest.raises(AssertionError, match="missing header"):
        ss.main()


def test_subject_page_check_fails_when_a_generator_is_missing(harness):
    slug = ss.spotlight.SPOTLIGHTS[0]["slug"]
    harness.rewrite[f"/spotlight/{slug}"] = lambda html: html.replace("shoot-gen-b", "other")
    with pytest.raises(AssertionError, match="Generator slugs not found"):
        ss.main()


def test_subject_page_check_fails_with_fewer_than_two_cards(harness):
    slug = ss.spotlight.SPOTLIGHTS[0]["slug"]
    harness.rewrite[f"/spotlight/{slug}"] = lambda html: html.replace(
        'class="spotlight-card"', 'class="x"', 1
    )
    with pytest.raises(AssertionError, match="Expected >=2 .spotlight-card, got 1"):
        ss.main()


def test_the_server_is_started_with_internal_pages_on(harness, monkeypatch):
    """/spotlight is an internal page: with BIO3D_INTERNAL_PAGES=false in the caller's shell the
    server hard-404s every route under test. The script must not inherit that switch."""
    monkeypatch.setenv("BIO3D_INTERNAL_PAGES", "false")
    ss.main()
    (proc,) = harness.procs
    env = proc.kwargs["env"]
    assert env["BIO3D_INTERNAL_PAGES"] == "1"
    assert env["BIO3D_DATA_DIR"] == ss._tmp_data
    assert proc.cmd[proc.cmd.index("--port") + 1].isdigit()


# ----------------------------------------------------------------- the 404 check


@pytest.mark.parametrize("status", [200, 500])
def test_unknown_slug_check_rejects_anything_but_404(harness, status):
    real = harness.urlopen

    def urlopen(url, timeout=None):
        if url.endswith("/spotlight/does-not-exist-xyz"):
            if status == 200:
                return FakeResponse(b"<html></html>")
            raise _http_error(url, status)
        return real(url, timeout)

    harness.monkeypatch.setattr(ss.urllib.request, "urlopen", urlopen)
    with pytest.raises(AssertionError, match="Expected 404"):
        ss.main()


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(status=st.integers(min_value=400, max_value=599))
def test_unknown_slug_check_accepts_exactly_404(status):
    """Property: of every HTTP error status, only 404 passes the unknown-slug check."""
    pages = {
        "/healthz": "{}",
        "/spotlight": f'Subject spotlight <a href="/spotlight/{ss.spotlight.SPOTLIGHTS[0]["slug"]}">',
        f"/spotlight/{ss.spotlight.SPOTLIGHTS[0]['slug']}": (
            'class="spotlight-card" shoot-gen-a class="spotlight-card" shoot-gen-b'
        ),
    }

    def urlopen(url, timeout=None):
        path = urlsplit(url).path
        if path in pages:
            return FakeResponse(pages[path].encode())
        raise _http_error(url, status)

    with _patched(urlopen=urlopen, seed=lambda: ss.spotlight.SPOTLIGHTS[0]["slug"]):
        if status == 404:
            ss.main()
        else:
            with pytest.raises(AssertionError, match=f"Expected 404, got {status}"):
                ss.main()


@contextmanager
def _patched(*, urlopen, seed, popen=None):
    procs: list[FakeProc] = []

    def _popen(cmd, **kw):
        p = (popen or FakeProc)(cmd, **kw)
        procs.append(p)
        return p

    with (
        mock.patch.object(sys, "argv", ["shoot_spotlight.py"]),
        mock.patch.object(ss.urllib.request, "urlopen", urlopen),
        mock.patch.object(ss.subprocess, "Popen", _popen),
        mock.patch.object(ss.time, "sleep", lambda _s: None),
        mock.patch.object(ss, "_seed_test_subject", seed),
        mock.patch("builtins.print"),
    ):
        yield procs


def _static_pages(slug="tomato"):
    return {
        "/healthz": "{}",
        "/spotlight": f'Subject spotlight <a href="/spotlight/{slug}">',
        f"/spotlight/{slug}": 'class="spotlight-card" shoot-gen-a class="spotlight-card" shoot-gen-b',
    }


def _static_urlopen(pages):
    def urlopen(url, timeout=None):
        path = urlsplit(url).path
        if path in pages:
            return FakeResponse(pages[path].encode())
        raise _http_error(url, 404)

    return urlopen


# ------------------------------------------------------------------ python -O


def _load_optimized():
    """Compile the script as `python -O` would (asserts stripped) into a fresh namespace."""
    saved = dict(os.environ)
    try:
        code = compile(SCRIPT.read_text(), str(SCRIPT), "exec", optimize=2)
        ns: dict = {"__name__": "shoot_spotlight_optimized", "__file__": str(SCRIPT)}
        exec(code, ns)  # noqa: S102 - the repo's own script, compiled to mimic python -O
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return ns


def test_checks_still_run_under_python_O():
    """Under `python -O` every `assert` is compiled away, so the script printed "All
    real-execution checks passed." for a server that served none of what it checks."""
    ns = _load_optimized()
    pages = {"/healthz": "{}", "/spotlight": "nothing here", "/spotlight/tomato": "nothing"}
    with (
        mock.patch.object(sys, "argv", ["shoot_spotlight.py"]),
        mock.patch.object(ns["urllib"].request, "urlopen", _static_urlopen(pages)),
        mock.patch.object(ns["subprocess"], "Popen", FakeProc),
        mock.patch.dict(ns, {"_seed_test_subject": lambda: "tomato"}),
        mock.patch("builtins.print"),
    ):
        with pytest.raises(AssertionError):
            ns["main"]()


def test_optimized_script_still_passes_a_good_server():
    """Positive control for the -O test: the same optimized build accepts correct pages."""
    ns = _load_optimized()
    with (
        mock.patch.object(sys, "argv", ["shoot_spotlight.py"]),
        mock.patch.object(ns["urllib"].request, "urlopen", _static_urlopen(_static_pages())),
        mock.patch.object(ns["subprocess"], "Popen", FakeProc),
        mock.patch.dict(ns, {"_seed_test_subject": lambda: "tomato"}),
        mock.patch("builtins.print") as p,
    ):
        ns["main"]()
    assert mock.call("\nAll real-execution checks passed.") in p.call_args_list


# ------------------------------------------------------------- server lifecycle


def test_teardown_kills_a_server_that_ignores_terminate_and_keeps_the_real_error():
    """`proc.wait(timeout=5)` in `finally` raised TimeoutExpired: the uvicorn child was never
    killed, and the TimeoutExpired replaced the check failure that was actually being raised."""

    def popen(cmd, **kw):
        return FakeProc(cmd, wait_timeouts=1, **kw)

    pages = _static_pages()
    pages["/spotlight"] = "no header"
    with _patched(urlopen=_static_urlopen(pages), seed=lambda: "tomato", popen=popen) as procs:
        with pytest.raises(AssertionError, match="missing header"):
            ss.main()
    (proc,) = procs
    assert proc.terminated
    assert proc.killed
    assert proc.returncode is not None  # reaped


def test_teardown_does_not_kill_a_server_that_exits_on_terminate():
    with _patched(urlopen=_static_urlopen(_static_pages()), seed=lambda: "tomato") as procs:
        ss.main()
    (proc,) = procs
    assert proc.terminated and not proc.killed and proc.waits == 1


def test_a_server_that_exits_at_startup_is_reported_at_once():
    """uvicorn exiting (port lost to another process, import error) was reported only after all
    twenty probes as "did not become ready", with nothing about the exit."""
    calls = []

    def urlopen(url, timeout=None):
        calls.append(url)
        raise urllib.error.URLError("refused")

    def popen(cmd, **kw):
        return FakeProc(cmd, poll_rc=3, **kw)

    with _patched(urlopen=urlopen, seed=lambda: "tomato", popen=popen):
        with pytest.raises(RuntimeError, match="exited with code 3"):
            ss.main()
    assert len(calls) <= 1


def test_a_dead_server_is_not_vouched_for_by_whatever_answers_its_port():
    """If our uvicorn died and another process answers on the port, the checks must not run
    against that other process."""
    fetched = []

    def urlopen(url, timeout=None):
        fetched.append(urlsplit(url).path)
        return FakeResponse(b"{}")

    def popen(cmd, **kw):
        return FakeProc(cmd, poll_rc=1, **kw)

    with _patched(urlopen=urlopen, seed=lambda: "tomato", popen=popen):
        with pytest.raises(RuntimeError, match="exited with code 1"):
            ss.main()
    assert "/spotlight" not in fetched


def test_wait_ready_rejects_an_answer_given_after_the_server_died():
    """The server exits while the probe is in flight and something else answers it."""
    proc = FakeProc()

    def urlopen(url, timeout=None):
        proc.returncode = 2
        return FakeResponse(b"{}")

    with mock.patch.object(ss.urllib.request, "urlopen", urlopen):
        with pytest.raises(RuntimeError, match="exited with code 2"):
            ss._wait_ready("http://127.0.0.1:1/healthz", proc=proc)


def test_wait_ready_accepts_a_live_server():
    proc = FakeProc()
    with mock.patch.object(
        ss.urllib.request, "urlopen", lambda url, timeout=None: FakeResponse(b"{}")
    ):
        ss._wait_ready("http://127.0.0.1:1/healthz", proc=proc)
    assert proc.returncode is None


def test_wait_ready_closes_every_probe_response():
    """The readiness probe dropped the response unclosed, leaking a socket per probe."""
    resp = FakeResponse(b"{}")
    with mock.patch.object(ss.urllib.request, "urlopen", lambda url, timeout=None: resp):
        ss._wait_ready("http://127.0.0.1:1/healthz")
    assert resp.closed_by_caller


def test_wait_ready_gives_up_naming_the_last_error():
    """Every probe error was swallowed: the final RuntimeError carried no cause at all."""
    err = urllib.error.URLError("connection refused")

    def urlopen(url, timeout=None):
        raise err

    with (
        mock.patch.object(ss.urllib.request, "urlopen", urlopen),
        mock.patch.object(ss.time, "sleep", lambda _s: None),
    ):
        with pytest.raises(RuntimeError, match="did not become ready") as ei:
            ss._wait_ready("http://127.0.0.1:1/healthz", retries=3)
    assert ei.value.__cause__ is err


@settings(max_examples=200, deadline=None)
@given(
    outcomes=st.lists(st.booleans(), max_size=8),
    retries=st.integers(min_value=0, max_value=8),
)
def test_wait_ready_property(outcomes, retries):
    """Property: _wait_ready returns iff one of the first `retries` probes succeeds; it probes
    up to and including the first success, never more than `retries` times, sleeps only
    between failed probes, and closes every response it got."""
    seq = iter(outcomes)
    probes, sleeps, responses = [], [], []

    def urlopen(url, timeout=None):
        ok = next(seq, False)
        probes.append(ok)
        if not ok:
            raise urllib.error.URLError("down")
        r = FakeResponse(b"{}")
        responses.append(r)
        return r

    with (
        mock.patch.object(ss.urllib.request, "urlopen", urlopen),
        mock.patch.object(ss.time, "sleep", sleeps.append),
    ):
        window = (outcomes + [False] * retries)[:retries]
        if True in window:
            ss._wait_ready("http://x/healthz", retries=retries, delay=0.25)
            first = window.index(True)
            assert len(probes) == first + 1
            assert len(sleeps) == first
        else:
            with pytest.raises(RuntimeError):
                ss._wait_ready("http://x/healthz", retries=retries, delay=0.25)
            assert len(probes) == retries
    assert all(s == 0.25 for s in sleeps)
    assert all(r.closed_by_caller for r in responses)


# ------------------------------------------------------------------ _fetch


def test_fetch_returns_the_decoded_body_of_a_200():
    resp = FakeResponse("Subject spotlight 🌿".encode())
    with mock.patch.object(ss.urllib.request, "urlopen", lambda url, timeout=None: resp):
        assert ss._fetch("http://x/spotlight") == "Subject spotlight 🌿"
    assert resp.closed_by_caller


@pytest.mark.parametrize("status", [201, 203, 204, 206])
def test_fetch_rejects_a_success_that_is_not_200(status):
    """The docstring promises "asserts HTTP 200"; urlopen accepts every 2xx."""
    resp = FakeResponse(b"Subject spotlight", status)
    with mock.patch.object(ss.urllib.request, "urlopen", lambda url, timeout=None: resp):
        with pytest.raises(AssertionError, match=f"HTTP {status}"):
            ss._fetch("http://x/spotlight")


# ------------------------------------------------------------------ seeding


def test_seed_writes_one_task_with_two_scored_outputs(private_db):
    from app.models import Metric, ModelOutput, Task

    slug = ss._seed_test_subject()
    assert slug == ss.spotlight.SPOTLIGHTS[0]["slug"]
    with Session(private_db) as db:
        (task,) = db.query(Task).all()
        assert task.title == ss.spotlight.SPOTLIGHTS[0]["task_title"]
        outs = db.query(ModelOutput).filter_by(task_id=task.id).all()
        assert len(outs) == 2
        assert sorted(m.chamfer for m in db.query(Metric).all()) == [0.11, 0.19]


def test_seed_is_idempotent(private_db):
    from app.models import Category, ModelOutput, Task

    ss._seed_test_subject()
    ss._seed_test_subject()
    with Session(private_db) as db:
        assert db.query(Category).filter_by(slug="plants").count() == 1
        assert db.query(Task).count() == 1
        assert db.query(ModelOutput).count() == 2


def test_seed_removes_its_glb_scratch_dir(private_db, tmp_path, monkeypatch):
    """The GLBs are built in a scratch dir only to be read back as bytes; it was never removed,
    so every run left a bio3d_glb_* directory behind."""
    scratch_root = tmp_path / "tmp"
    scratch_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch_root))
    ss._seed_test_subject()
    assert list(scratch_root.iterdir()) == []


def test_the_temp_data_dir_is_removed_when_the_script_exits(tmp_path):
    """Each run left its bio3d_shoot_* data dir (SQLite DB plus GLBs) behind. Runs only the
    module import in a child interpreter, no server: atexit is what is under test."""
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    code = "import scripts.shoot_spotlight as m; print(m._tmp_data)"
    r = subprocess.run(  # nosec B603 - fixed argv, this interpreter
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    data_dir = Path(r.stdout.strip().splitlines()[-1])
    assert data_dir.parent == tmp_path  # positive control: the dir was made where we look
    assert not data_dir.exists()


# ------------------------------------------------------------------ screenshot


def _fake_playwright(console_messages, calls):
    class Page:
        def goto(self, url, wait_until=None):
            calls.append(("goto", url))

        def screenshot(self, path):
            calls.append(("screenshot", path))

    class Ctx:
        def on(self, event, cb):
            for m in console_messages:
                cb(types.SimpleNamespace(type=m[0], text=m[1]))

        def new_page(self):
            return Page()

    class Browser:
        def new_context(self):
            return Ctx()

        def close(self):
            calls.append(("close",))

    class PW:
        chromium = types.SimpleNamespace(launch=lambda: Browser())

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    mod = types.ModuleType("playwright.sync_api")
    mod.sync_playwright = PW
    return mod


@pytest.mark.parametrize(
    "console,expect",
    [
        ([], "[OK] No console errors"),
        ([("error", "boom"), ("log", "fine")], "[WARN] Console errors: ['boom']"),
    ],
)
def test_screenshot_reports_console_errors(console, expect, capsys):
    calls: list = []
    pkg = types.ModuleType("playwright")
    with (
        mock.patch.dict(
            sys.modules,
            {"playwright": pkg, "playwright.sync_api": _fake_playwright(console, calls)},
        ),
        _patched(urlopen=_static_urlopen(_static_pages()), seed=lambda: "tomato"),
        mock.patch.object(sys, "argv", ["shoot_spotlight.py", "--screenshot"]),
        mock.patch("builtins.print") as p,
    ):
        ss.main()
    printed = [c.args[0] for c in p.call_args_list if c.args]
    assert expect in printed
    assert ("goto", "") != calls[0] and calls[0][1].endswith("/spotlight/tomato")
    shot = next(c[1] for c in calls if c[0] == "screenshot")
    assert any(line == f"[OK] Screenshot saved: {shot}" for line in printed)
    Path(shot).parent.rmdir()  # the script keeps the screenshot dir on purpose; tidy ours


def test_screenshot_is_skipped_without_playwright():
    with (
        mock.patch.dict(sys.modules, {"playwright": None, "playwright.sync_api": None}),
        _patched(urlopen=_static_urlopen(_static_pages()), seed=lambda: "tomato"),
        mock.patch.object(sys, "argv", ["shoot_spotlight.py", "--screenshot"]),
        mock.patch("builtins.print") as p,
    ):
        ss.main()
    printed = [c.args[0] for c in p.call_args_list if c.args]
    assert "[SKIP] Playwright not available for screenshot" in printed
    assert printed[-1] == "\nAll real-execution checks passed."


# ------------------------------------------------------------------ misc


def test_free_port_returns_a_bindable_local_port():
    import socket

    port = ss._free_port()
    assert 0 < port < 65536
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))
