"""Regression tests from the 2026-12-15 correctness review of `app/dgen.py`.

Each defect below was reproduced by its test on the unfixed code; each sits beside a positive
control showing the valid path still works. No LLM, Blender, VLM, browser or network runs here:
`build_critique` is pure and `ingest_best` runs against a private in-memory database with a
real file copy into `tmp_path`.
"""

from __future__ import annotations

import pytest

from app.dgen import build_critique, ingest_best
from app.models import (
    Completeness,
    DGenIteration,
    DGenRun,
    ModelOutput,
    TraitRubric,
    TraitVerdict,
)
from tests._service_db import cat, close_db, new_db, task

TRAITS = [{"key": "leaf_form", "expected": "trifoliate"}]
COMPLETE = {"category": "complete"}

# What run_bpy hands back for a script that raised: up to 4000 chars of Blender's stderr, the
# start-up banner and add-on noise first and the exception LAST (see commission.repair_prompt,
# which keeps the tail of the same string for exactly this reason).
BANNER = "".join(f"Read prefs: /opt/blender/config/userpref_{i:03d}.blend\n" for i in range(60))
TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/tmp/gen.py", line 42, in <module>\n'
    "    stem.data.vertices.add(8)\n"
    "AttributeError: 'NoneType' object has no attribute 'data'\n"
)


# --- build_critique: the error fed back must keep the exception, which is at the end ---------


def test_a_long_blender_stderr_keeps_its_final_exception_line_in_the_critique():
    stderr = BANNER + TRACEBACK
    assert len(stderr) > 1500 and len(stderr) <= 4000  # what run_bpy returns for a script_error
    critique = build_critique([], TRAITS, COMPLETE, "script_error", stderr)
    assert "AttributeError: 'NoneType' object has no attribute 'data'" in critique
    assert critique.endswith(TRACEBACK)
    # bounded: the error part never exceeds 1500 chars, whatever stderr holds
    head = "The script failed to run (status: script_error). Fix this error:\n"
    assert critique.startswith(head)
    assert len(critique) == len(head) + 1500


def test_a_short_error_is_fed_back_whole():
    # positive control: an error under the bound is passed through unchanged
    assert build_critique([], TRAITS, COMPLETE, "script_error", TRACEBACK) == (
        "The script failed to run (status: script_error). Fix this error:\n" + TRACEBACK
    )


# --- ingest_best ---------------------------------------------------------------------------


@pytest.fixture
def db():
    session = new_db()
    try:
        yield session
    finally:
        close_db(session)


def _iteration(db, *, model_id="google/Gemini X", taxon="Glycine max", rnd=1, fidelity=0.5):
    run = DGenRun(model_id=model_id)
    db.add(run)
    db.flush()
    it = DGenIteration(run_id=run.id, taxon=taxon, round=rnd, fidelity=fidelity, status="ok")
    db.add(it)
    db.flush()
    return it


def _score():
    return {
        "trait_results": [
            {"trait_key": "leaf_form", "trait_class": "shape", "verdict": "present_correct"}
        ],
        "completeness_category": "complete",
        "completeness_score": 1.0,
        "completeness_organs_present": [],
    }


def test_a_missing_rubric_is_refused_before_any_file_or_output_is_written(db, tmp_path):
    t = task(db, cat(db, "soy-cat"))  # deliberately no TraitRubric
    it = _iteration(db)
    src = tmp_path / "best.glb"
    src.write_bytes(b"GLB")
    asset_dir = tmp_path / "assets"

    with pytest.raises(ValueError, match="no TraitRubric"):
        ingest_best(
            db,
            model_id="google/Gemini X",
            task_id=t.id,
            glb_src=src,
            best_score=_score(),
            best_iter=it,
            asset_dir=asset_dir,
        )
    db.flush()
    # nothing half-promoted: no votable output without verdicts, no orphan GLB in the assets
    assert db.query(ModelOutput).count() == 0
    assert not (asset_dir / "dgen").exists() or not any((asset_dir / "dgen").iterdir())

    # positive control: with the rubric in place the same call promotes the round
    db.add(TraitRubric(task_id=t.id, taxon="Glycine max", traits_json="[]"))
    db.flush()
    oid = ingest_best(
        db,
        model_id="google/Gemini X",
        task_id=t.id,
        glb_src=src,
        best_score=_score(),
        best_iter=it,
        asset_dir=asset_dir,
    )
    db.flush()
    out = db.get(ModelOutput, oid)
    assert (asset_dir / out.asset_path).read_bytes() == b"GLB"
    assert db.query(TraitVerdict).filter_by(output_id=oid).count() == 1
    assert db.query(Completeness).filter_by(output_id=oid).count() == 1


def test_a_second_run_of_the_same_model_does_not_overwrite_the_first_runs_glb(db, tmp_path):
    t = task(db, cat(db, "soy-cat"))
    db.add(TraitRubric(task_id=t.id, taxon="Glycine max", traits_json="[]"))
    db.flush()
    asset_dir = tmp_path / "assets"

    promoted = []
    for n, data in enumerate([b"RUN-ONE-GLB", b"RUN-TWO-GLB"]):
        src = tmp_path / f"src{n}.glb"
        src.write_bytes(data)
        it = _iteration(db)  # a fresh DGenRun each time: run_dgen.py without --run-id
        oid = ingest_best(
            db,
            model_id="google/Gemini X",
            task_id=t.id,
            glb_src=src,
            best_score=_score(),
            best_iter=it,
            asset_dir=asset_dir,
        )
        db.flush()
        promoted.append((oid, data))

    # the first run's entrant still serves the GLB its verdicts (and votes) were judged on, and the
    # second run adds no second entrant for the same (task, generator): one entrant per cell
    (first_oid, first_data), (second_oid, _) = promoted
    out = db.get(ModelOutput, first_oid)
    assert (asset_dir / out.asset_path).read_bytes() == first_data
    assert second_oid is None
    assert db.query(ModelOutput).filter_by(task_id=t.id).count() == 1
