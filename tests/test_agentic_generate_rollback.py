"""A refused write in `agentic.agentic_generate` is that pair's failure, not the batch's.

Found in the 2026-12-15 review of `app/agentic.py`: a database refusal at the write (a locked
SQLite file, a Postgres column width) left the caller's session needing a rollback and the copied
GLB on disk with no row. `scripts/generate_agentic.py` catches the error and goes on, so every
later pair of the batch failed with `PendingRollbackError`. A render failure also left the
generator row it had flushed pending, for the next pair's commit to store with no output.

Each test builds a private in-memory database (tests/_service_db.py), and SQLite triggers stand
in for the refusals Postgres or a locked file would give.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import trimesh
from sqlalchemy import event, text
from sqlalchemy.exc import IntegrityError

from app import agentic
from app.models import Category, Generator, ModelOutput, Task

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _service_db import close_db, new_db  # noqa: E402

from scripts.generate_agentic import run_agentic_batch  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\nfake"


def _ok_run(script, out_glb):
    Path(out_glb).write_bytes(trimesh.creation.box().export(file_type="glb"))
    return {"status": "ok", "glb_path": str(out_glb), "mesh_stats": {"vertices": 8}}


def _tasks(db, n):
    cat = Category(slug="plants", name="P")
    db.add(cat)
    db.flush()
    ts = [Task(category_id=cat.id, title=f"t{i}", prompt="p") for i in range(n)]
    db.add_all(ts)
    db.commit()
    return [t.id for t in ts]


def _kw(task_id, asset_dir, model_id="x/m"):
    return dict(
        model_id=model_id,
        task_id=task_id,
        species="Zea mays",
        common="maize",
        complete_fn=lambda prompt: "s",
        vision_fn=lambda prompt, png: "s",
        run_fn=_ok_run,
        render_fn=lambda glb: PNG,
        asset_dir=str(asset_dir),
        n_iters=2,
    )


def _glbs(asset_dir):
    return sorted(p.relative_to(asset_dir).as_posix() for p in Path(asset_dir).rglob("*.glb"))


def test_a_refused_insert_leaves_the_session_usable_and_no_orphan_glb(tmp_path):
    db = new_db()
    try:
        refused, fine = _tasks(db, 2)
        db.execute(
            text(
                "CREATE TRIGGER refuse BEFORE INSERT ON model_output "
                f"WHEN NEW.task_id = {refused} BEGIN SELECT RAISE(ABORT, 'refused'); END"
            )
        )
        db.commit()

        with pytest.raises(IntegrityError, match="refused"):
            agentic.agentic_generate(db, **_kw(refused, tmp_path))
        assert _glbs(tmp_path) == []  # the copied GLB went with the row
        assert db.query(ModelOutput).count() == 0

        # The same session goes on to the next pair, and it is recorded.
        rep = agentic.agentic_generate(db, **_kw(fine, tmp_path))
        assert rep == {
            "status": "ok",
            "model_id": "x/m",
            "task_id": fine,
            "n_iterations": 2,
            "output_id": rep["output_id"],
        }
        assert _glbs(tmp_path) == [f"agentic/agentic-x-m_{fine}.glb"]
        (out,) = db.query(ModelOutput).all()
        assert (out.task_id, out.asset_path) == (fine, f"agentic/agentic-x-m_{fine}.glb")
    finally:
        close_db(db)


def test_a_postgres_width_refusal_on_one_model_does_not_fail_the_rest_of_the_batch(tmp_path):
    # SQLite ignores VARCHAR(64); Postgres refuses a longer value. Emulate that refusal on
    # generator.slug, so a long model id fails at its generator's flush, before any LLM call.
    db = new_db()
    try:
        (task_id,) = _tasks(db, 1)
        db.execute(
            text(
                "CREATE TRIGGER width BEFORE INSERT ON generator WHEN length(NEW.slug) > 64 "
                "BEGIN SELECT RAISE(ABORT, 'value too long for type character varying(64)'); END"
            )
        )
        db.commit()
        long_id = "cognitivecomputations/dolphin-mistral-24b-venice-edition:free"
        calls = []

        counts = run_agentic_batch(
            db,
            roster=[long_id, "x/short"],
            taxon_tasks=[("Zea mays", task_id)],
            complete_fn=lambda m, p: calls.append(m) or "s",
            vision_fn=lambda m, p, png: "s",
            run_fn=_ok_run,
            render_fn=lambda glb: PNG,
            asset_dir=str(tmp_path),
            n_iters=1,
        )

        assert counts == {"ok": 1, "skipped_exists": 0, "error": 1, "invalid_mesh": 0, "timeout": 0}
        assert calls == ["x/short"]  # the long id spent nothing
        assert [g.slug for g in db.query(Generator).all()] == ["agentic-x-short"]
        (out,) = db.query(ModelOutput).all()
        assert out.source == "agentic:x/short"
        assert json.loads(out.meta_json)["n_iterations"] == 1
    finally:
        close_db(db)


def test_a_render_failure_rolls_back_the_generator_it_created(tmp_path):
    # "Records nothing" includes the generator row the call flushed: before, it stayed pending
    # in the caller's session and the next pair's commit stored it with no output.
    db = new_db()
    try:
        (task_id,) = _tasks(db, 1)

        def broken_render(glb):
            raise RuntimeError("render failed: rc=1")

        with pytest.raises(RuntimeError, match="render failed"):
            agentic.agentic_generate(db, **{**_kw(task_id, tmp_path), "render_fn": broken_render})
        db.commit()  # what the next pair's success does
        assert db.query(Generator).count() == 0
        assert _glbs(tmp_path) == []

        # Control: a working renderer records both.
        rep = agentic.agentic_generate(db, **_kw(task_id, tmp_path))
        assert rep["status"] == "ok"
        assert [g.slug for g in db.query(Generator).all()] == ["agentic-x-m"]
    finally:
        close_db(db)


def test_a_failure_does_not_unlink_a_file_it_did_not_write(tmp_path):
    # The asset path of an existing row must survive a later pair's failure: only the file this
    # call copied is removed.
    db = new_db()
    try:
        a, b = _tasks(db, 2)
        assert agentic.agentic_generate(db, **_kw(a, tmp_path))["status"] == "ok"
        db.execute(
            text(
                "CREATE TRIGGER refuse BEFORE INSERT ON model_output BEGIN "
                "SELECT RAISE(ABORT, 'refused'); END"
            )
        )
        db.commit()
        with pytest.raises(IntegrityError, match="refused"):
            agentic.agentic_generate(db, **_kw(b, tmp_path))
        assert _glbs(tmp_path) == [f"agentic/agentic-x-m_{a}.glb"]
        assert os.path.getsize(tmp_path / f"agentic/agentic-x-m_{a}.glb") > 0
    finally:
        close_db(db)


def test_an_error_after_the_commit_keeps_the_file_the_row_names(tmp_path):
    # Reading the new row's id after the commit can itself fail (a dropped connection on the
    # refresh). The row is stored by then, so its GLB must not be removed as an orphan.
    db = new_db()
    try:
        (task_id,) = _tasks(db, 1)

        def lost_connection(target, context, attrs):
            raise RuntimeError("connection lost on refresh")

        event.listen(ModelOutput, "refresh", lost_connection)
        try:
            with pytest.raises(RuntimeError, match="connection lost"):
                agentic.agentic_generate(db, **_kw(task_id, tmp_path))
        finally:
            event.remove(ModelOutput, "refresh", lost_connection)

        (out,) = db.query(ModelOutput).all()
        assert out.asset_path == f"agentic/agentic-x-m_{task_id}.glb"
        assert _glbs(tmp_path) == [out.asset_path]
    finally:
        close_db(db)
