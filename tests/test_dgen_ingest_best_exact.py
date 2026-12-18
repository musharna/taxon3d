"""Exact rows for `dgen.ingest_best`, which promotes a D-Gen round to a votable arena output
(#195).

The old tests counted verdict rows and read the completeness category off the shared test
database. Each test here gets a private in-memory database, so the output, every TraitVerdict, the
Completeness row, the copied GLB and the iteration's flags can be compared whole with literals. A
second task with its own rubric is seeded first, so a rubric lookup that ignored the task would
attach the verdicts to the wrong rubric.
"""

from __future__ import annotations

import json

import pytest

from app.dgen import ingest_best
from app.models import (
    Completeness,
    DGenIteration,
    DGenRun,
    Generator,
    ModelOutput,
    TraitRubric,
    TraitVerdict,
)
from tests._service_db import cat, close_db, new_db, task


@pytest.fixture
def db():
    session = new_db()
    try:
        yield session
    finally:
        close_db(session)


def _seed(db, *, with_rubric=True):
    other = task(db, cat(db, "other-cat"))
    db.add(TraitRubric(task_id=other.id, taxon="Other", traits_json="[]"))
    t = task(db, cat(db, "soy-cat"))
    rubric = None
    if with_rubric:
        rubric = TraitRubric(task_id=t.id, taxon="Glycine max", traits_json="[]")
        db.add(rubric)
    run = DGenRun(model_id="google/Gemini X")
    db.add(run)
    db.flush()
    it = DGenIteration(run_id=run.id, taxon="Glycine max", round=2, fidelity=0.75, status="ok")
    db.add(it)
    db.flush()
    return t.id, run.id, it, rubric


def _src(tmp_path, data=b"GLB-BYTES"):
    src = tmp_path / "round2.glb"
    src.write_bytes(data)
    return src


def test_promotes_the_round_with_every_row_exact(db, tmp_path):
    task_id, run_id, it, rubric = _seed(db)
    asset_dir = tmp_path / "not" / "yet"  # created on demand, parents included
    best_score = {
        "trait_results": [
            {
                "trait_key": "leaf_form",
                "trait_class": "organ_shape",
                "verdict": "present_correct",
                "rationale": "three leaflets",
            },
            {"trait_key": "has_pod"},  # every other field defaults to ""
            {},  # no key either: stored as ""
        ],
        "completeness_category": "partial-organism",
        "completeness_score": 0.5,
        "completeness_organs_present": [{"key": "foliage", "status": "present"}],
    }
    oid = ingest_best(
        db,
        model_id="google/Gemini X",
        task_id=task_id,
        glb_src=_src(tmp_path),
        best_score=best_score,
        best_iter=it,
        asset_dir=str(asset_dir),
    )
    db.flush()

    gen = db.query(Generator).one()
    assert (gen.slug, gen.name, gen.paradigm) == (
        "openrouter-google-gemini-x-dgen",
        "google/Gemini X-dgen",
        "procedural_llm",
    )
    out = db.get(ModelOutput, oid)
    assert (
        out.task_id,
        out.generator_id,
        out.asset_path,
        out.asset_format,
        out.source,
        out.title,
        out.meta_json,
    ) == (
        task_id,
        gen.id,
        f"dgen/openrouter-google-gemini-x-dgen_{task_id}_run{run_id}.glb",
        "glb",
        "commissioned",
        "google/Gemini X (D-Gen r2)",
        json.dumps(
            {"model_id": "google/Gemini X", "round": 2, "fidelity": 0.75, "dgen_run_id": run_id}
        ),
    )
    copied = asset_dir / "dgen" / f"openrouter-google-gemini-x-dgen_{task_id}_run{run_id}.glb"
    assert copied.read_bytes() == b"GLB-BYTES"

    rows = db.query(TraitVerdict).order_by(TraitVerdict.id).all()
    assert [
        (
            r.output_id,
            r.rubric_id,
            r.trait_key,
            r.trait_class,
            r.verdict,
            r.rationale,
            r.judge_model,
        )
        for r in rows
    ] == [
        (
            oid,
            rubric.id,
            "leaf_form",
            "organ_shape",
            "present_correct",
            "three leaflets",
            "claude-sonnet-4-6",
        ),
        (oid, rubric.id, "has_pod", "", "", "", "claude-sonnet-4-6"),
        (oid, rubric.id, "", "", "", "", "claude-sonnet-4-6"),
    ]
    comp = db.query(Completeness).one()
    assert (
        comp.output_id,
        comp.category,
        comp.score,
        comp.checklist_json,
        comp.judge_model,
        comp.scorer_version,
    ) == (
        oid,
        "partial-organism",
        0.5,
        json.dumps(
            {"organs_present": [{"key": "foliage", "status": "present"}], "note": "dgen-best"}
        ),
        "claude-sonnet-4-6",
        "dgen-v1",
    )
    assert (it.output_id, it.is_best) == (oid, True)


def test_an_empty_score_writes_defaults_and_an_existing_dgen_dir_is_reused(db, tmp_path):
    task_id, run_id, it, _rubric = _seed(db)
    (tmp_path / "assets" / "dgen").mkdir(parents=True)
    oid = ingest_best(
        db,
        model_id="m",
        task_id=task_id,
        glb_src=_src(tmp_path, b"X"),
        best_score={},
        best_iter=it,
        asset_dir=tmp_path / "assets",
    )
    db.flush()
    assert db.query(TraitVerdict).count() == 0
    comp = db.query(Completeness).one()
    assert (comp.output_id, comp.category, comp.score, comp.checklist_json) == (
        oid,
        "",
        None,
        json.dumps({"organs_present": [], "note": "dgen-best"}),
    )
    glb = tmp_path / "assets" / "dgen" / f"openrouter-m-dgen_{task_id}_run{run_id}.glb"
    assert glb.read_bytes() == b"X"


def test_no_rubric_for_the_task_is_refused_by_name(db, tmp_path):
    task_id, _run_id, it, _ = _seed(db, with_rubric=False)
    with pytest.raises(ValueError) as exc:
        ingest_best(
            db,
            model_id="m",
            task_id=task_id,
            glb_src=_src(tmp_path),
            best_score={"trait_results": [{"trait_key": "a", "verdict": "absent"}]},
            best_iter=it,
            asset_dir=tmp_path / "a",
        )
    assert str(exc.value) == (
        f"ingest_best: no TraitRubric for task_id={task_id}; cannot persist trait verdicts"
    )
    assert db.query(TraitVerdict).count() == 0
    assert (it.output_id, it.is_best) == (None, False)

    # positive control: once the task has a rubric the same call promotes the round
    rubric = TraitRubric(task_id=task_id, taxon="Glycine max", traits_json="[]")
    db.add(rubric)
    db.flush()
    oid = ingest_best(
        db,
        model_id="m2",
        task_id=task_id,
        glb_src=_src(tmp_path),
        best_score={"trait_results": [{"trait_key": "a", "verdict": "absent"}]},
        best_iter=it,
        asset_dir=tmp_path / "a",
    )
    db.flush()
    assert [(r.output_id, r.rubric_id, r.trait_key) for r in db.query(TraitVerdict).all()] == [
        (oid, rubric.id, "a")
    ]
    assert (it.output_id, it.is_best) == (oid, True)
