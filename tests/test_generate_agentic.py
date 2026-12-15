import trimesh

from app.database import SessionLocal, init_db
from app.models import Category, ModelOutput, Task
from scripts.generate_agentic import run_agentic_batch

TITLE = "Zea mays — single-image → 3D reconstruction"


def setup_module(_m):
    init_db()


def _task(db):
    cat = db.query(Category).filter_by(slug="plants").first() or Category(slug="plants", name="P")
    db.add(cat)
    db.flush()
    t = Task(category_id=cat.id, title=TITLE, prompt="p")
    db.add(t)
    db.commit()
    return t


def _run_fn(script, out_glb):
    from pathlib import Path

    Path(out_glb).write_bytes(trimesh.creation.box().export(file_type="glb"))
    return {
        "status": "ok",
        "glb_path": str(out_glb),
        "mesh_stats": {"vertices": 8},
        "duration_ms": 1,
    }


def test_run_agentic_batch_generates_and_is_idempotent(tmp_path):
    db = SessionLocal()
    try:
        t = _task(db)
        kw = dict(
            roster=["x/m"],
            taxon_tasks=[("Zea mays", t.id)],
            complete_fn=lambda model_id, prompt: "s",
            vision_fn=lambda model_id, prompt, png: "s",
            run_fn=_run_fn,
            render_fn=lambda glb: b"png",
            asset_dir=str(tmp_path),
            n_iters=1,
        )
        r1 = run_agentic_batch(db, **kw)
        assert r1["ok"] == 1
        r2 = run_agentic_batch(db, **kw)  # idempotent second pass
        assert r2["skipped_exists"] == 1 and r2["ok"] == 0
        # Scope to this test's own task: the suite shares one DB per pytest process (see
        # conftest.py), and other agentic tests (e.g. test_agentic_loop.py) commit their own
        # "agentic:*" rows against other tasks, so an unscoped source-prefix count isn't safe.
        assert (
            db.query(ModelOutput)
            .filter(ModelOutput.task_id == t.id, ModelOutput.source.like("agentic:%"))
            .count()
            == 1
        )
    finally:
        db.close()


def _kw(tmp_path, *, roster, taxon_tasks, **over):
    kw = dict(
        roster=roster,
        taxon_tasks=taxon_tasks,
        complete_fn=lambda model_id, prompt: "s",
        vision_fn=lambda model_id, prompt, png: "s",
        run_fn=_run_fn,
        render_fn=lambda glb: b"png",
        asset_dir=str(tmp_path),
        n_iters=1,
    )
    kw.update(over)
    return kw


def _missing_task_id(db):
    from sqlalchemy import func

    return (db.query(func.max(Task.id)).scalar() or 0) + 10_000


def test_a_db_failure_on_one_pair_does_not_fail_every_later_pair(tmp_path):
    # A task id with no Task row (a stale id) fails at commit under PRAGMA foreign_keys=ON.
    # The shared session is then left needing a rollback, so before the fix every LATER pair
    # raised PendingRollbackError and was counted as an error: one bad record broke the batch.
    db = SessionLocal()
    try:
        good = _task(db)
        bad_id = _missing_task_id(db)
        r = run_agentic_batch(
            db,
            **_kw(
                tmp_path,
                roster=["x/poison-a", "x/poison-b"],
                taxon_tasks=[("Zea mays", bad_id), ("Zea mays", good.id)],
            ),
        )
        assert r["error"] == 2  # both models on the stale task
        assert r["ok"] == 2  # both models on the real task, AFTER the failure
        rows = (
            db.query(ModelOutput)
            .filter(ModelOutput.task_id == good.id, ModelOutput.source.like("agentic:x/poison-%"))
            .count()
        )
        assert rows == 2
        assert db.query(ModelOutput).filter(ModelOutput.task_id == bad_id).count() == 0
    finally:
        db.close()


def test_a_dispatch_failure_is_counted_and_leaves_the_pair_retryable(tmp_path):
    # Positive control for the error path: a model whose call raises is counted as an error,
    # the next model still runs, nothing is recorded for the failed pair, and a re-run with a
    # working dispatch generates it (no burned pair).
    db = SessionLocal()
    try:
        t = _task(db)

        def flaky(model_id, prompt):
            if model_id == "x/flaky-a":
                raise TimeoutError("upstream timed out")
            return "s"

        r1 = run_agentic_batch(
            db,
            **_kw(
                tmp_path,
                roster=["x/flaky-a", "x/flaky-b"],
                taxon_tasks=[("Zea mays", t.id)],
                complete_fn=flaky,
            ),
        )
        assert (r1["error"], r1["ok"]) == (1, 1)
        q = db.query(ModelOutput).filter(ModelOutput.task_id == t.id)
        assert q.filter(ModelOutput.source == "agentic:x/flaky-a").count() == 0
        r2 = run_agentic_batch(
            db, **_kw(tmp_path, roster=["x/flaky-a", "x/flaky-b"], taxon_tasks=[("Zea mays", t.id)])
        )
        assert (r2["ok"], r2["skipped_exists"], r2["error"]) == (1, 1, 0)
        assert q.filter(ModelOutput.source == "agentic:x/flaky-a").count() == 1
    finally:
        db.close()


def test_each_model_is_dispatched_under_its_own_id(tmp_path):
    # The per-model lambdas bind model_id by default argument; a late-binding closure would
    # send every call to the LAST model in the roster.
    db = SessionLocal()
    try:
        t = _task(db)
        seen = []
        r = run_agentic_batch(
            db,
            **_kw(
                tmp_path,
                roster=["x/bind-a", "x/bind-b"],
                taxon_tasks=[("Zea mays", t.id)],
                complete_fn=lambda model_id, prompt: seen.append(("c", model_id)) or "s",
                vision_fn=lambda model_id, prompt, png: seen.append(("v", model_id)) or "s",
                n_iters=2,
            ),
        )
        assert r["ok"] == 2
        assert seen == [("c", "x/bind-a"), ("v", "x/bind-a"), ("c", "x/bind-b"), ("v", "x/bind-b")]
    finally:
        db.close()


def test_a_failed_run_is_counted_under_its_status_and_records_nothing(tmp_path, capsys):
    db = SessionLocal()
    try:
        t = _task(db)
        r = run_agentic_batch(
            db,
            **_kw(
                tmp_path,
                roster=["x/empty-mesh"],
                taxon_tasks=[("Zea mays", t.id)],
                run_fn=lambda script, out_glb: {"status": "invalid_mesh"},
            ),
        )
        assert r["invalid_mesh"] == 1 and r["ok"] == 0 and r["error"] == 0
        assert "Zea mays / x/empty-mesh: invalid_mesh\n" in capsys.readouterr().out
        assert db.query(ModelOutput).filter(ModelOutput.task_id == t.id).count() == 0
    finally:
        db.close()


# --- main(): every external effect (Blender preflight, OpenRouter, run_bpy, the DB) is mocked ---


class _FakeSession:
    def __init__(self, log):
        self.log = log

    def close(self):
        self.log.append("close")


def _wire_main(monkeypatch, *, batch=None, preflight=None, argv=()):
    import sys as _sys

    import app.database
    from app import commission
    from scripts import generate_agentic as ga

    log, captured = [], {}
    monkeypatch.setattr(_sys, "argv", ["generate_agentic.py", *argv])
    monkeypatch.setattr(
        commission, "preflight_sandbox", preflight or (lambda: log.append("preflight"))
    )
    monkeypatch.setattr(
        app.database, "SessionLocal", lambda: log.append("session") or _FakeSession(log)
    )
    monkeypatch.setattr(commission, "resolve_taxon_tasks", lambda db: [("Zea mays", 7)])

    def fake_batch(db, **kw):
        captured.update(kw, db=db)
        log.append("batch")
        if batch is not None:
            return batch(db, **kw)
        return {"ok": 0}

    monkeypatch.setattr(ga, "run_agentic_batch", fake_batch)
    return ga, log, captured


def test_main_without_a_key_generates_nothing(monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def no_preflight():
        raise AssertionError("must not touch Blender without a key")

    ga, log, _ = _wire_main(monkeypatch, preflight=no_preflight)
    assert ga.main() == 0
    assert log == []
    assert "no OPENROUTER_API_KEY" in capsys.readouterr().out


def test_main_wires_the_real_dispatch_and_closes_the_session(monkeypatch):
    import httpx

    from app import agentic, commission, config

    monkeypatch.setenv("OPENROUTER_API_KEY", "k-test")
    ga, log, cap = _wire_main(monkeypatch, argv=["--crop", "zea", "--iters", "3"])
    calls = []
    monkeypatch.setattr(
        commission, "openrouter_complete", lambda *a, **k: calls.append(("c", a, k)) or "C"
    )
    monkeypatch.setattr(
        agentic, "vision_complete", lambda *a, **k: calls.append(("v", a, k)) or "V"
    )
    monkeypatch.setattr(commission, "run_bpy", lambda *a, **k: calls.append(("r", a, k)) or {})

    assert ga.main() == 0
    # Blender is proven before any session (or paid call); the session is closed at the end.
    assert log == ["preflight", "session", "batch", "close"]
    assert cap["roster"] == ga.ROSTER
    assert cap["taxon_tasks"] == [("Zea mays", 7)]
    assert cap["render_fn"] is agentic.render_glb_png
    assert cap["asset_dir"] == str(config.ASSET_DIR)
    assert (cap["n_iters"], cap["crop"]) == (3, "zea")

    assert cap["complete_fn"]("m/1", "p") == "C"
    assert cap["vision_fn"]("m/2", "q", b"png") == "V"
    assert cap["run_fn"]("script", "/x/out.glb") == {}
    assert calls == [
        ("c", (httpx.post, "m/1", "p"), {"api_key": "k-test"}),
        ("v", (httpx.post, "m/2", "q", b"png"), {"api_key": "k-test"}),
        ("r", ("script",), {"out_glb": "/x/out.glb"}),
    ]


def test_main_defaults(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k-test")
    ga, _, cap = _wire_main(monkeypatch)
    assert ga.main() == 0
    assert (cap["n_iters"], cap["crop"]) == (2, None)


def test_main_closes_the_session_when_the_batch_raises(monkeypatch):
    import pytest

    monkeypatch.setenv("OPENROUTER_API_KEY", "k-test")

    def boom(db, **kw):
        raise RuntimeError("batch blew up")

    ga, log, _ = _wire_main(monkeypatch, batch=boom)
    with pytest.raises(RuntimeError, match="batch blew up"):
        ga.main()
    assert log == ["preflight", "session", "batch", "close"]


def test_main_stops_on_a_failed_preflight_before_opening_a_session(monkeypatch):
    import pytest

    from app.commission import HarnessError

    monkeypatch.setenv("OPENROUTER_API_KEY", "k-test")

    def broken():
        raise HarnessError("sandbox preflight: cannot execute ['blender', '--version']")

    ga, log, _ = _wire_main(monkeypatch, preflight=broken)
    with pytest.raises(HarnessError):
        ga.main()
    assert log == []


def test_script_entry_point_exits_with_mains_return_code(monkeypatch):
    import runpy
    from pathlib import Path

    import pytest

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("sys.argv", ["generate_agentic.py"])
    path = Path(__file__).resolve().parent.parent / "scripts" / "generate_agentic.py"
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(path), run_name="__main__")
    assert exc.value.code == 0
