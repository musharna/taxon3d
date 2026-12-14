import json

import pytest
import trimesh
from sqlalchemy import select

from app import agentic, commission
from app.database import SessionLocal, init_db
from app.models import Category, Generator, ModelOutput, Task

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


def _ok_run(vertices):
    """A run_fn that writes a real box GLB and reports `vertices`."""

    def run_fn(script, out_glb):
        from pathlib import Path

        Path(out_glb).write_bytes(trimesh.creation.box().export(file_type="glb"))
        return {
            "status": "ok",
            "glb_path": str(out_glb),
            "mesh_stats": {"vertices": vertices, "faces": 12, "meshes": 1},
            "duration_ms": 1,
        }

    return run_fn


def _bad_run(script, out_glb):
    return {"status": "invalid_mesh", "glb_path": None, "mesh_stats": {}, "duration_ms": 1}


def test_agentic_adopts_valid_revision(tmp_path):
    db = SessionLocal()
    try:
        t = _task(db)
        calls = {"run": 0}

        def run_fn(script, out_glb):
            calls["run"] += 1
            return _ok_run(8 if calls["run"] == 1 else 99)(script, out_glb)

        rep = agentic.agentic_generate(
            db,
            model_id="openai/gpt-5.1",
            task_id=t.id,
            species="Zea mays",
            common="maize",
            complete_fn=lambda prompt: "```python\npass\n```",
            vision_fn=lambda prompt, png: "```python\npass\n```",
            run_fn=run_fn,
            render_fn=lambda glb: b"\x89PNGfake",
            asset_dir=str(tmp_path),
            n_iters=2,
        )
        assert rep["status"] == "ok" and rep["n_iterations"] == 2
        out = db.execute(select(ModelOutput).where(ModelOutput.id == rep["output_id"])).scalar_one()
        assert out.source == "agentic:openai/gpt-5.1"
        meta = json.loads(out.meta_json)
        assert meta["modality"] == "agentic" and meta["n_iterations"] == 2
        assert meta["iter_vertices"] == [8, 99]
        assert out.generator.paradigm == "agentic"  # born tagged, visible on its own board
    finally:
        db.close()


def test_agentic_keeps_iter0_when_revision_invalid(tmp_path):
    db = SessionLocal()
    try:
        t = _task(db)
        calls = {"run": 0}

        def run_fn(script, out_glb):
            calls["run"] += 1
            return _ok_run(8)(script, out_glb) if calls["run"] == 1 else _bad_run(script, out_glb)

        rep = agentic.agentic_generate(
            db,
            model_id="x/m",
            task_id=t.id,
            species="Zea mays",
            common="maize",
            complete_fn=lambda prompt: "s",
            vision_fn=lambda prompt, png: "s",
            run_fn=run_fn,
            render_fn=lambda glb: b"png",
            asset_dir=str(tmp_path),
            n_iters=2,
        )
        assert rep["status"] == "ok" and rep["n_iterations"] == 1  # kept iter-0, no regression
    finally:
        db.close()


def test_agentic_no_output_when_iter0_invalid(tmp_path):
    db = SessionLocal()
    try:
        t = _task(db)
        rep = agentic.agentic_generate(
            db,
            model_id="x/m2",
            task_id=t.id,
            species="Zea mays",
            common="maize",
            complete_fn=lambda prompt: "s",
            vision_fn=lambda prompt, png: "s",
            run_fn=_bad_run,
            render_fn=lambda glb: b"png",
            asset_dir=str(tmp_path),
            n_iters=2,
        )
        assert rep["status"] == "invalid_mesh"
        gen = agentic.get_or_create_agentic_generator(db, "x/m2")
        assert db.query(ModelOutput).filter_by(generator_id=gen.id).count() == 0
    finally:
        db.close()


@pytest.mark.parametrize("stage", ["render", "vision", "harness"])
def test_agentic_revise_round_failure_raises_and_records_nothing(tmp_path, stage):
    """A revise round that fails on OUR side (the renderer, the vision dispatch, the sandbox)
    is not the model's result. It used to `break` and record the output as `ok` with one
    iteration, and the idempotence check then burned the pair: a re-run after the fix
    returned `skipped_exists`, so the model's agentic score stayed its one-shot forever."""
    db = SessionLocal()
    try:
        t = _task(db)
        model_id = f"x/m4-{stage}"

        def render_fn(glb):
            if stage == "render":
                raise RuntimeError("render failed: rc=1")
            return b"png"

        def vision_fn(prompt, png):
            if stage == "vision":
                raise RuntimeError("vision 500")
            return "s"

        first_run = _ok_run(8)
        calls = {"n": 0}

        def run_fn(script, out_glb):
            calls["n"] += 1
            if stage == "harness" and calls["n"] > 1:
                raise commission.HarnessError("sandbox preflight: cannot execute ['bwrap']")
            return first_run(script, out_glb)

        kw = dict(
            model_id=model_id,
            task_id=t.id,
            species="Zea mays",
            common="maize",
            complete_fn=lambda prompt: "s",
            vision_fn=vision_fn,
            run_fn=run_fn,
            render_fn=render_fn,
            asset_dir=str(tmp_path),
            n_iters=2,
        )
        expected = commission.HarnessError if stage == "harness" else RuntimeError
        with pytest.raises(expected):
            agentic.agentic_generate(db, **kw)
        gen = agentic.get_or_create_agentic_generator(db, model_id)
        assert db.query(ModelOutput).filter_by(generator_id=gen.id).count() == 0

        # The pair stays retryable: once our side works, the full loop runs and is recorded.
        kw.update(
            render_fn=lambda glb: b"png", vision_fn=lambda prompt, png: "s", run_fn=_ok_run(8)
        )
        rep = agentic.agentic_generate(db, **kw)
        assert rep["status"] == "ok" and rep["n_iterations"] == 2
    finally:
        db.close()


def test_agentic_idempotent(tmp_path):
    db = SessionLocal()
    try:
        t = _task(db)
        kw = dict(
            task_id=t.id,
            species="Zea mays",
            common="maize",
            complete_fn=lambda prompt: "s",
            vision_fn=lambda prompt, png: "s",
            run_fn=_ok_run(8),
            render_fn=lambda glb: b"png",
            asset_dir=str(tmp_path),
            n_iters=1,
        )
        r1 = agentic.agentic_generate(db, model_id="x/m3", **kw)
        r2 = agentic.agentic_generate(db, model_id="x/m3", **kw)
        assert r1["status"] == "ok" and r2["status"] == "skipped_exists"
        gen = agentic.get_or_create_agentic_generator(db, "x/m3")
        assert db.query(ModelOutput).filter_by(generator_id=gen.id).count() == 1
    finally:
        db.close()


def test_new_agentic_generator_is_born_with_agentic_paradigm():
    """A freshly created agentic generator must carry paradigm='agentic' at birth. The agentic
    leaderboard filters paradigm == 'agentic', so a generator born blank is invisible on its own
    board until a manual backfill — the same defect PR #70 fixed for the commissioned
    (procedural_llm) path, on the agentic helper it did not touch."""
    db = SessionLocal()
    try:
        gen = agentic.get_or_create_agentic_generator(db, "x/brand-new-agentic-model")
        assert gen.paradigm == "agentic"
    finally:
        db.close()


def test_blank_agentic_generator_paradigm_is_healed_on_get():
    """A pre-existing agentic generator created before the fix (blank paradigm) is healed when the
    harness fetches it again, so a resumed sweep repairs the rows it already produced."""
    db = SessionLocal()
    try:
        slug = agentic.agentic_slug("x/legacy-blank-agentic")
        db.add(
            Generator(
                slug=slug, name="x/legacy-blank-agentic (agentic)", kind="model", paradigm=None
            )
        )
        db.flush()
        gen = agentic.get_or_create_agentic_generator(db, "x/legacy-blank-agentic")
        assert gen.paradigm == "agentic"
    finally:
        db.close()
