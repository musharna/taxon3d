"""scripts/render_spotlight.py: the per-output render loop, the browser capture and the CLI.

Nothing here starts a browser or reaches the network. `render_outputs` takes an injected
capture; `_browser_capture_factory` runs against the fake `playwright.sync_api` in
tests/_render_spotlight_fakes.py, whose page fetches the generated HTML and the GLB from the
real local http.server the way a browser resolves a URL, so the server and the URL it is
handed are exercised for real.
"""

from __future__ import annotations

import itertools
import socket
import socketserver
import sqlite3
import sys

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session

import app.config as config
from app.database import SessionLocal, init_db
from app.models import Base, Category, Critique, Generator, ModelOutput, Task
from scripts import render_spotlight
from scripts.render_spotlight import render_outputs
from tests import _render_spotlight_fakes as fakes

_ids = itertools.count(1)


def setup_module(_m):
    init_db()


def test_render_outputs_upserts_critique(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    db = SessionLocal()
    try:
        cat = Category(slug="c-r", name="C")
        db.add(cat)
        db.flush()
        task = Task(category_id=cat.id, title="t-r", prompt="p")
        gen = Generator(slug="g-r", name="G")
        db.add_all([task, gen])
        db.flush()
        (tmp_path / "seed").mkdir(parents=True, exist_ok=True)
        (tmp_path / "seed" / "x.glb").write_bytes(b"glTF-stub")
        out = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path="seed/x.glb")
        db.add(out)
        db.commit()
        res = render_outputs(db, [out.id], capture=lambda p: b"\x89PNG-fake-bytes")
        assert res["rendered"] == 1
        crit = db.query(Critique).filter_by(output_id=out.id).one()
        assert crit.render_path == f"renders/{out.id}.png"
        assert (tmp_path / crit.render_path).read_bytes() == b"\x89PNG-fake-bytes"
    finally:
        db.close()


# --- a private file-backed DB, foreign keys enforced as app.database does --------------------


def _engine(path, *, timeout=30.0):
    engine = create_engine(f"sqlite:///{path}", connect_args={"timeout": timeout})

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    return engine


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "render.db"


@pytest.fixture
def db(db_path):
    engine = _engine(db_path, timeout=0.2)
    session = Session(engine, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def assets(tmp_path, monkeypatch):
    root = tmp_path / "assets"
    root.mkdir()
    monkeypatch.setattr(config, "ASSET_DIR", root)
    return root


def _task(db, *, title=None, gold=()):
    cat = Category(slug=f"c-{next(_ids)}", name="C")
    gen = Generator(slug=f"g-{next(_ids)}", name="G")
    db.add_all([cat, gen])
    db.flush()
    task = Task(category_id=cat.id, title=title or f"t-{next(_ids)}", prompt="p")
    db.add(task)
    db.flush()
    return task, gen


def _outputs(db, assets, n, *, gold=False, task=None):
    if task is None:
        task, gen = _task(db)
    else:
        gen = Generator(slug=f"g-{next(_ids)}", name="G")
        db.add(gen)
        db.flush()
    outs = []
    for _ in range(n):
        rel = f"seed/{next(_ids)}.glb"
        (assets / "seed").mkdir(exist_ok=True)
        (assets / rel).write_bytes(b"glTF-" + rel.encode())
        out = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=rel, is_gold=gold)
        db.add(out)
        outs.append(out)
    db.commit()
    return outs


def _crit(db, oid):
    db.expire_all()
    return db.execute(select(Critique).where(Critique.output_id == oid)).scalars().first()


def _png(path: str) -> bytes:
    return b"PNG:" + path.encode()


# --- one bad output must not break the batch ---------------------------------------------------


def test_a_missing_output_is_an_error_for_that_id_and_the_batch_goes_on(db, assets, capsys):
    """Recording "not found" inserted a Critique for an output that does not exist; the
    foreign key refuses it, and the IntegrityError aborted every output after it."""
    (good,) = _outputs(db, assets, 1)
    missing = good.id + 1000

    res = render_outputs(db, [missing, good.id], capture=_png)

    assert res == {"rendered": 1, "errors": 1}
    assert _crit(db, missing) is None  # no orphan row for an output that is not there
    assert _crit(db, good.id).render_path == f"renders/{good.id}.png"
    assert f"output {missing} not found" in capsys.readouterr().err


def test_a_render_failure_keeps_the_critic_note_and_names_the_output(db, assets, capsys):
    """critic_note is the qualitative critique the public spotlight page shows. A failed
    render wrote "render failed: <exception>" over it."""
    bad, good = _outputs(db, assets, 2)
    db.add(Critique(output_id=bad.id, critic_note="crisp petal venation", render_path="old.png"))
    db.commit()

    def capture(path):
        if path.endswith(bad.asset_path):
            raise RuntimeError("Timeout 30000ms exceeded")
        return _png(path)

    res = render_outputs(db, [bad.id, good.id], capture=capture)

    assert res == {"rendered": 1, "errors": 1}
    crit = _crit(db, bad.id)
    assert crit.status == "error"
    assert crit.critic_note == "crisp petal venation"
    assert crit.render_path == "old.png"  # the last good thumbnail is kept
    err = capsys.readouterr().err
    assert f"output {bad.id}: render failed: Timeout 30000ms exceeded" in err
    assert _crit(db, good.id).status == "ok"


def test_a_new_output_whose_render_fails_gets_an_error_row_with_no_note(db, assets):
    (out,) = _outputs(db, assets, 1)

    res = render_outputs(db, [out.id], capture=lambda p: 1 / 0)

    assert res == {"rendered": 0, "errors": 1}
    crit = _crit(db, out.id)
    assert (crit.status, crit.critic_note, crit.render_path) == ("error", "", None)


def test_a_successful_render_clears_a_render_error_this_script_stored_as_the_note(db, assets):
    """Rows written before the fix carry "render failed: ..." as their public critic note;
    a later good render left it there beside a good thumbnail."""
    stale, critiqued = _outputs(db, assets, 2)
    db.add_all(
        [
            Critique(output_id=stale.id, critic_note="render failed: Timeout", status="error"),
            Critique(output_id=critiqued.id, critic_note="good silhouette", status="ok"),
        ]
    )
    db.commit()

    assert render_outputs(db, [stale.id, critiqued.id], capture=_png)["rendered"] == 2

    assert (_crit(db, stale.id).critic_note, _crit(db, stale.id).status) == ("", "ok")
    assert _crit(db, critiqued.id).critic_note == "good silhouette"  # positive control


def test_a_locked_database_on_one_output_does_not_abort_the_batch(db, db_path, assets, capsys):
    """The docstring's own concern: another writer holds the SQLite lock. The failed flush
    left the session needing a rollback, the error record raised PendingRollbackError, and
    the batch died."""
    first, second = _outputs(db, assets, 2)
    locker = sqlite3.connect(db_path, isolation_level=None)

    def capture(path):
        if path.endswith(first.asset_path):
            locker.execute("BEGIN IMMEDIATE")  # another writer takes the lock
        else:
            locker.execute("ROLLBACK")  # ... and lets it go
        return _png(path)

    try:
        res = render_outputs(db, [first.id, second.id], capture=capture)
    finally:
        locker.close()

    assert res == {"rendered": 1, "errors": 1}
    assert _crit(db, second.id).render_path == f"renders/{second.id}.png"
    assert f"output {first.id}: " in capsys.readouterr().err


def test_a_critique_row_inserted_concurrently_is_updated_not_lost(db, db_path, assets):
    """scripts/render_thumbnails.py upserts the same row. If it inserts between our SELECT
    and INSERT, the unique output_id refuses ours; the render is then recorded on its row."""
    first, second = _outputs(db, assets, 2)
    other = sqlite3.connect(db_path, isolation_level=None)
    raced = []

    @event.listens_for(db, "before_flush")
    def _race(session, _ctx, _instances):
        if not raced and any(isinstance(o, Critique) for o in session.new):
            raced.append(1)
            other.execute(
                "INSERT INTO critique (output_id, critic_note, status, computed) "
                "VALUES (?, 'from the other writer', 'ok', '2026-12-15')",
                (first.id,),
            )

    try:
        res = render_outputs(db, [first.id, second.id], capture=_png)
    finally:
        other.close()

    assert raced and res == {"rendered": 2, "errors": 0}
    crit = _crit(db, first.id)
    assert crit.render_path == f"renders/{first.id}.png"
    assert crit.critic_note == "from the other writer"
    assert _crit(db, second.id).status == "ok"


def test_render_outputs_on_no_ids_is_a_no_op(db, assets):
    assert render_outputs(db, [], capture=_png) == {"rendered": 0, "errors": 0}
    assert (assets / "renders").is_dir()


# --- the browser capture, against a fake Playwright and the real local server ---------------


@pytest.fixture
def fake_pw(monkeypatch):
    return fakes.install(monkeypatch)


@pytest.fixture
def servers(monkeypatch):
    made = []

    class Recording(socketserver.TCPServer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    monkeypatch.setattr(socketserver, "TCPServer", Recording)
    return made


@pytest.fixture
def capture(assets, fake_pw, servers):
    cap = render_spotlight._browser_capture_factory()
    yield cap
    close = getattr(cap, "close", None)
    if close:
        close()
    for s in servers:  # the unfixed factory has no close(): do not leak the test's server
        s.shutdown()
        s.server_close()


def test_capture_screenshots_the_glb_it_was_given(capture, assets, fake_pw):
    (assets / "seed").mkdir()
    (assets / "seed" / "x.glb").write_bytes(b"glTF-x")

    assert capture(str(assets / "seed" / "x.glb")) == b"PNG:glTF-x"
    assert [p.closed for p in fake_pw.browser.pages] == [True]


@pytest.mark.parametrize(
    "name",
    [
        "with space.glb",
        "grün-blatt.glb",
        "leaf#2.glb",  # unquoted, '#' started a fragment: the page asked for "leaf"
        "what?.glb",  # unquoted, '?' started a query string
        'say "cheese".glb',  # unescaped, '"' closed the src attribute
        "100%41.glb",  # unquoted, the server decoded %41 to "A"
        "back\\slash.glb",  # a POSIX file name; it was rewritten to a path separator
    ],
)
def test_capture_finds_a_glb_whatever_its_file_name(capture, assets, name):
    (assets / "seed").mkdir()
    (assets / "seed" / name).write_bytes(b"glTF-" + name.encode())

    assert capture(str(assets / "seed" / name)) == b"PNG:glTF-" + name.encode()


def test_capture_refuses_a_path_that_climbs_out_of_the_asset_dir(capture, assets, fake_pw):
    """`relative_to` is lexical, so ASSET_DIR/../x.glb passed as "../x.glb"; the browser
    then asked for /x.glb and screenshotted ASSET_DIR/x.glb, a different file."""
    (assets / "x.glb").write_bytes(b"glTF-the-wrong-file")
    (assets.parent / "x.glb").write_bytes(b"glTF-outside")

    with pytest.raises(ValueError):
        capture(str(assets / ".." / "x.glb"))
    assert fake_pw.browser.fetched == []


def test_capture_normalizes_a_dot_dot_that_stays_inside(capture, assets):
    (assets / "seed").mkdir()
    (assets / "x.glb").write_bytes(b"glTF-x")

    assert capture(str(assets / "seed" / ".." / "x.glb")) == b"PNG:glTF-x"


def test_capture_closes_the_page_when_the_model_never_loads(capture, assets, fake_pw):
    """A timeout left the page (and the GLB and WebGL context in it) open for the rest of the
    batch: one leaked page per failed output."""
    with pytest.raises(fakes.FakeTimeout):
        capture(str(assets / "absent.glb"))
    assert [p.closed for p in fake_pw.browser.pages] == [True]


def test_close_releases_the_browser_playwright_and_server(capture, fake_pw, servers):
    (server,) = servers
    port = server.server_address[1]

    capture.close()

    assert fake_pw.browser.closed and fake_pw.stopped
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


def test_a_browser_that_will_not_launch_does_not_leak_the_server(
    assets, fake_pw, servers, monkeypatch
):
    fake_pw.launch_error = RuntimeError("no chromium")

    with pytest.raises(RuntimeError, match="no chromium"):
        render_spotlight._browser_capture_factory()

    (server,) = servers
    try:
        assert server.socket.fileno() == -1
    finally:
        server.shutdown()
        server.server_close()


# --- the CLI ---------------------------------------------------------------------------------


class _Capture:
    def __init__(self):
        self.closed = False
        self.calls = []

    def __call__(self, path):
        self.calls.append(path)
        return _png(path)

    def close(self):
        self.closed = True


@pytest.fixture
def cli(db_path, assets, monkeypatch):
    import app.database
    import app.spotlight

    engine = _engine(db_path)
    sessions = []

    def session_local():
        s = _TrackedSession(engine, expire_on_commit=False)
        sessions.append(s)
        return s

    cap = _Capture()
    monkeypatch.setattr(app.database, "SessionLocal", session_local)
    monkeypatch.setattr(render_spotlight, "_browser_capture_factory", lambda: cap)
    monkeypatch.setattr(
        app.spotlight,
        "find_spotlight",
        lambda slug: {"slug": slug, "task_title": "Spotlit"} if slug == "spot" else None,
    )

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["render_spotlight.py", *argv])
        return render_spotlight.main()

    run.sessions = sessions
    run.capture = cap
    run.engine = engine
    yield run
    engine.dispose()


class _TrackedSession(Session):
    closed = False

    def close(self):
        self.closed = True
        super().close()


def _closed(session):
    return session.closed and not session.in_transaction()


def test_cli_unknown_slug_returns_1_and_closes_the_session(cli, capsys):
    assert cli("--slug", "nope") == 1
    assert "no spotlight 'nope'" in capsys.readouterr().out
    assert cli.sessions and all(_closed(s) for s in cli.sessions)
    assert not cli.capture.calls


def test_cli_missing_task_returns_1_and_closes_the_session(cli, capsys):
    """The session was left open on both early returns; it was opened before the lookup."""
    assert cli("--slug", "spot") == 1
    assert "subject task not present" in capsys.readouterr().out
    assert all(_closed(s) for s in cli.sessions)


def test_cli_renders_the_non_gold_outputs_and_releases_the_browser(cli, assets, capsys):
    with Session(cli.engine, expire_on_commit=False) as s:
        task, _ = _task(s, title="Spotlit")
        shown = _outputs(s, assets, 2, task=task)
        _outputs(s, assets, 1, task=task, gold=True)
        _outputs(s, assets, 1)  # another task's output
        shown_ids = sorted(o.id for o in shown)

    assert cli("--slug", "spot") == 0

    assert "{'rendered': 2, 'errors': 0}" in capsys.readouterr().out
    assert sorted(int(p.rsplit("/", 1)[1].split(".")[0]) for p in cli.capture.calls) == sorted(
        int(o.asset_path.rsplit("/", 1)[1].split(".")[0]) for o in shown
    )
    assert cli.capture.closed
    assert all(_closed(s) for s in cli.sessions)
    with Session(cli.engine) as s:
        rows = s.execute(select(Critique.output_id)).scalars().all()
    assert sorted(rows) == shown_ids
