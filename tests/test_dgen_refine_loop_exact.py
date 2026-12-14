"""Exact behaviour of `dgen.refine_loop`, the per-taxon D-Gen refinement loop (#195).

The old tests read round numbers, a best round and whether a baseline file existed, through stubs
that ignored what they were sent. Here the LLM, the Blender run, the scorer and `ingest_best` are
all recorders (no network, subprocess, Blender or VLM runs), each test gets a private in-memory
database, and every recorded call, every stored DGenIteration, the files written and the returned
summary are compared with literals.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app import dgen
from app.commission import build_prompt
from app.dgen import build_refine_prompt, refine_loop
from app.models import DGenIteration, DGenRun
from tests._service_db import close_db, new_db

TAXON = "Zea mays"
COMMON = "maize (corn)"
TRAITS = [{"key": "t1", "expected": "tassel on top"}, {"key": "t2", "expected": "ears"}]


@pytest.fixture
def db():
    session = new_db()
    try:
        yield session
    finally:
        close_db(session)


@pytest.fixture
def ingested(monkeypatch):
    calls = []

    def fake_ingest(db, **kw):
        calls.append({"db": db, **kw})
        return 4242

    monkeypatch.setattr(dgen, "ingest_best", fake_ingest)
    return calls


def _run_id(db):
    r = DGenRun(model_id="m")
    db.add(r)
    db.flush()
    return r.id


def _score(fid, cat, missing, results, *, n_correct=1, n_assessable=2, cscore=0.5):
    return {
        "fidelity": fid,
        "n_correct": n_correct,
        "n_assessable": n_assessable,
        "trait_results": results,
        "completeness_category": cat,
        "completeness_score": cscore,
        "completeness_missing_organs": missing,
    }


class Seams:
    """Recording complete_fn / run_fn / score_fn. `runs` and `scores` are consumed per call; a
    value that is an Exception instance is raised instead of returned."""

    def __init__(self, *, replies=None, runs=None, scores=None):
        self.replies = list(replies or [])
        self.runs = list(runs or [])
        self.scores = list(scores or [])
        self.complete_calls: list = []
        self.run_calls: list = []
        self.score_calls: list = []

    def complete_fn(self, model_id, prompt):
        n = len(self.complete_calls)
        self.complete_calls.append((model_id, prompt))
        reply = self.replies[n] if n < len(self.replies) else f"```python\nSCRIPT-{n}\n```"
        if isinstance(reply, Exception):
            raise reply
        return reply

    def run_fn(self, script, out_glb):
        self.run_calls.append((script, out_glb))
        r = self.runs.pop(0) if self.runs else "write"
        if r == "write":
            Path(out_glb).write_bytes(f"GLB:{script}".encode())
            return {"status": "ok", "glb_path": str(out_glb), "stderr": ""}
        return r

    def score_fn(self, glb_path):
        self.score_calls.append(glb_path)
        s = self.scores.pop(0)
        if isinstance(s, Exception):
            raise s
        return s


def _rows(db, run_id):
    return [
        (
            i.run_id,
            i.taxon,
            i.round,
            i.fidelity,
            i.n_correct,
            i.n_assessable,
            i.completeness_category,
            i.completeness_score,
            i.critique,
            i.script,
            i.status,
            i.is_best,
            i.output_id,
        )
        for i in db.query(DGenIteration)
        .filter_by(run_id=run_id)
        .order_by(DGenIteration.round)
        .all()
    ]


def _loop(db, run_id, seams, asset_dir, **kw):
    return refine_loop(
        db,
        run_id=run_id,
        taxon=TAXON,
        task_id=77,
        prompt="unused",
        common=COMMON,
        model_id="vendor/model",
        traits=TRAITS,
        complete_fn=seams.complete_fn,
        run_fn=seams.run_fn,
        score_fn=seams.score_fn,
        asset_dir=asset_dir,
        **kw,
    )


def test_three_improving_rounds_by_default(db, ingested, tmp_path):
    run_id = _run_id(db)
    asset_dir = tmp_path / "deep" / "assets"  # nothing exists yet
    s0 = _score(0.25, "fragment", ["foliage", "axis"], [{"trait_key": "t1", "verdict": "absent"}])
    s1 = _score(
        0.5,
        "partial-organism",
        [],
        [{"trait_key": "t2", "verdict": "present_wrong"}],
        n_correct=2,
        n_assessable=4,
        cscore=0.75,
    )
    s2 = _score(0.75, "complete", [], [], n_correct=3, n_assessable=4, cscore=1.0)
    seams = Seams(scores=[s0, s1, s2])
    summary = _loop(db, run_id, seams, str(asset_dir))

    tmp = asset_dir / "dgen_tmp"
    glbs = [tmp / f"{run_id}_zea_mays_r{n}.glb" for n in range(3)]
    crit1 = (
        "FIX t1 (missing): expected tassel on top\n"
        "The plant is not complete (currently: fragment); build the whole plant body "
        "(missing: foliage, axis)."
    )
    crit2 = (
        "FIX t2 (botanically wrong): expected ears\n"
        "The plant is not complete (currently: partial-organism); build the whole plant body "
        "(missing: the vegetative body)."
    )
    assert seams.complete_calls == [
        ("vendor/model", build_prompt(TAXON, COMMON)),
        ("vendor/model", build_refine_prompt(TAXON, COMMON, "SCRIPT-0", crit1)),
        ("vendor/model", build_refine_prompt(TAXON, COMMON, "SCRIPT-1", crit2)),
    ]
    assert seams.run_calls == [("SCRIPT-0", glbs[0]), ("SCRIPT-1", glbs[1]), ("SCRIPT-2", glbs[2])]
    assert seams.score_calls == [str(g) for g in glbs]
    assert (asset_dir / "dgen_baseline" / f"{run_id}_zea_mays.glb").read_bytes() == b"GLB:SCRIPT-0"
    assert sorted(p.name for p in (asset_dir / "dgen_baseline").iterdir()) == [
        f"{run_id}_zea_mays.glb"
    ]
    assert _rows(db, run_id) == [
        (run_id, TAXON, 0, 0.25, 1, 2, "fragment", 0.5, "", "SCRIPT-0", "ok", False, None),
        (
            run_id,
            TAXON,
            1,
            0.5,
            2,
            4,
            "partial-organism",
            0.75,
            crit1,
            "SCRIPT-1",
            "ok",
            False,
            None,
        ),
        (run_id, TAXON, 2, 0.75, 3, 4, "complete", 1.0, crit2, "SCRIPT-2", "ok", False, None),
    ]
    best_iter = db.query(DGenIteration).filter_by(run_id=run_id, round=2).one()
    assert len(ingested) == 1
    assert ingested[0] == {
        "db": db,
        "model_id": "vendor/model",
        "task_id": 77,
        "glb_src": str(glbs[2]),
        "best_score": s2,
        "best_iter": best_iter,
        "asset_dir": str(asset_dir),
    }
    assert ingested[0]["best_score"] is s2 and ingested[0]["best_iter"] is best_iter
    assert summary == {
        "taxon": TAXON,
        "best_round": 2,
        "fidelity_0": 0.25,
        "fidelity_best": 0.75,
        "n_rounds": 3,
    }


def test_an_equal_round_stops_the_loop_and_the_first_is_promoted(db, ingested, tmp_path):
    run_id = _run_id(db)
    (tmp_path / "dgen_tmp").mkdir()  # existing work dirs are reused
    (tmp_path / "dgen_baseline").mkdir()
    s0 = _score(0.5, "complete", [], [])
    s1 = _score(0.5, "complete", [], [])
    seams = Seams(scores=[s0, s1])
    summary = _loop(db, run_id, seams, tmp_path, max_rounds=5)
    assert len(seams.complete_calls) == 2
    assert [r[2] for r in _rows(db, run_id)] == [0, 1]
    assert ingested[0]["best_score"] is s0
    assert ingested[0]["glb_src"] == str(tmp_path / "dgen_tmp" / f"{run_id}_zea_mays_r0.glb")
    assert summary == {
        "taxon": TAXON,
        "best_round": 0,
        "fidelity_0": 0.5,
        "fidelity_best": 0.5,
        "n_rounds": 2,
    }


def test_a_worse_round_stops_the_loop_and_the_best_fidelity_is_kept(db, ingested, tmp_path):
    run_id = _run_id(db)
    s0 = _score(0.25, "complete", [], [])
    s1 = _score(0.75, "complete", [], [])
    s2 = _score(0.5, "complete", [], [])
    seams = Seams(scores=[s0, s1, s2])
    summary = _loop(db, run_id, seams, tmp_path, max_rounds=6)
    assert len(seams.complete_calls) == 3
    assert ingested[0]["best_score"] is s1
    assert summary == {
        "taxon": TAXON,
        "best_round": 1,
        "fidelity_0": 0.25,
        "fidelity_best": 0.75,
        "n_rounds": 3,
    }


def test_a_round_with_no_fidelity_neither_stops_nor_counts(db, ingested, tmp_path):
    run_id = _run_id(db)
    s0 = _score(0.5, "complete", [], [])
    s1 = _score(None, "fragment", [], [], n_correct=0, n_assessable=0)
    s2 = _score(0.5, "complete", [], [])
    seams = Seams(scores=[s0, s1, s2])
    summary = _loop(db, run_id, seams, tmp_path, max_rounds=6)
    assert [(r[2], r[3], r[10]) for r in _rows(db, run_id)] == [
        (0, 0.5, "ok"),
        (1, None, "ok"),
        (2, 0.5, "ok"),
    ]
    assert ingested[0]["best_score"] is s0
    assert summary == {
        "taxon": TAXON,
        "best_round": 0,
        "fidelity_0": 0.5,
        "fidelity_best": 0.5,
        "n_rounds": 3,
    }


def test_failed_rounds_are_recorded_fed_back_and_never_stop_the_loop(db, ingested, tmp_path):
    run_id = _run_id(db)
    s3 = _score(0.5, "complete", [], [])
    seams = Seams(
        replies=[RuntimeError("quota")],
        runs=[
            "write",  # round 1: runs, then scoring raises
            {"status": "invalid_mesh", "glb_path": "/elsewhere.glb", "stderr": "no faces"},
            "write",
        ],
        scores=[ValueError("judge down"), s3],
    )
    summary = _loop(db, run_id, seams, tmp_path, max_rounds=4)

    crit1 = "The script failed to run (status: error). Fix this error:\ndispatch: quota"
    crit2 = "The script failed to run (status: render_error). Fix this error:\nscore: judge down"
    crit3 = "The script failed to run (status: invalid_mesh). Fix this error:\nno faces"
    assert seams.complete_calls == [
        ("vendor/model", build_prompt(TAXON, COMMON)),
        ("vendor/model", build_refine_prompt(TAXON, COMMON, "", crit1)),
        ("vendor/model", build_refine_prompt(TAXON, COMMON, "SCRIPT-1", crit2)),
        ("vendor/model", build_refine_prompt(TAXON, COMMON, "SCRIPT-2", crit3)),
    ]
    tmp = tmp_path / "dgen_tmp"
    assert seams.run_calls == [
        ("SCRIPT-1", tmp / f"{run_id}_zea_mays_r1.glb"),
        ("SCRIPT-2", tmp / f"{run_id}_zea_mays_r2.glb"),
        ("SCRIPT-3", tmp / f"{run_id}_zea_mays_r3.glb"),
    ]
    assert seams.score_calls == [
        str(tmp / f"{run_id}_zea_mays_r1.glb"),
        str(tmp / f"{run_id}_zea_mays_r3.glb"),
    ]
    assert not (tmp_path / "dgen_baseline").exists()  # round 0 never ran
    assert _rows(db, run_id) == [
        (run_id, TAXON, 0, None, 0, 0, "", None, "", "", "error", False, None),
        (run_id, TAXON, 1, None, 0, 0, "", None, crit1, "SCRIPT-1", "render_error", False, None),
        (run_id, TAXON, 2, None, 0, 0, "", None, crit2, "SCRIPT-2", "invalid_mesh", False, None),
        (run_id, TAXON, 3, 0.5, 1, 2, "complete", 0.5, crit3, "SCRIPT-3", "ok", False, None),
    ]
    assert [c["best_score"] for c in ingested] == [s3]
    assert summary == {
        "taxon": TAXON,
        "best_round": 3,
        "fidelity_0": None,
        "fidelity_best": 0.5,
        "n_rounds": 4,
    }


def test_an_ok_run_with_no_glb_and_a_run_with_no_status(db, ingested, tmp_path):
    run_id = _run_id(db)
    seams = Seams(
        runs=[{"status": "ok", "glb_path": None, "stderr": "warn"}, {}],
        scores=[],
    )
    summary = _loop(db, run_id, seams, tmp_path, max_rounds=2)
    # round 0 is "ok" with nothing to score, so the next round has nothing to fix
    assert seams.complete_calls[1] == (
        "vendor/model",
        build_refine_prompt(TAXON, COMMON, "SCRIPT-0", ""),
    )
    assert seams.score_calls == []
    assert not (tmp_path / "dgen_baseline").exists()
    assert _rows(db, run_id) == [
        (run_id, TAXON, 0, None, 0, 0, "", None, "", "SCRIPT-0", "ok", False, None),
        (run_id, TAXON, 1, None, 0, 0, "", None, "", "SCRIPT-1", "error", False, None),
    ]
    assert ingested == []
    assert summary == {
        "taxon": TAXON,
        "best_round": None,
        "fidelity_0": None,
        "fidelity_best": None,
        "n_rounds": 2,
    }


def test_a_run_with_no_stderr_feeds_back_an_empty_error(db, ingested, tmp_path):
    run_id = _run_id(db)
    seams = Seams(runs=[{"status": "timeout", "glb_path": None}], scores=[_score(0.5, "", [], [])])
    _loop(db, run_id, seams, tmp_path, max_rounds=2)
    assert seams.complete_calls[1] == (
        "vendor/model",
        build_refine_prompt(
            TAXON,
            COMMON,
            "SCRIPT-0",
            "The script failed to run (status: timeout). Fix this error:\n",
        ),
    )


def test_a_score_missing_counts_stores_zero_and_none_category_stores_empty(db, ingested, tmp_path):
    run_id = _run_id(db)
    seams = Seams(
        scores=[
            {
                "fidelity": 0.5,
                "completeness_category": None,
                "completeness_score": None,
                "completeness_missing_organs": [],
            }
        ]
    )
    summary = _loop(db, run_id, seams, tmp_path, max_rounds=1)
    assert _rows(db, run_id) == [
        (run_id, TAXON, 0, 0.5, 0, 0, "", None, "", "SCRIPT-0", "ok", False, None),
    ]
    assert summary["best_round"] == 0 and summary["n_rounds"] == 1


def test_zero_rounds_does_nothing(db, ingested, tmp_path):
    run_id = _run_id(db)
    seams = Seams()
    assert _loop(db, run_id, seams, tmp_path, max_rounds=0) == {
        "taxon": TAXON,
        "best_round": None,
        "fidelity_0": None,
        "fidelity_best": None,
        "n_rounds": 0,
    }
    assert seams.complete_calls == [] and ingested == [] and _rows(db, run_id) == []
    # positive control: one round runs and is promoted
    seams = Seams(scores=[_score(0.5, "complete", [], [])])
    assert _loop(db, run_id, seams, tmp_path, max_rounds=1)["best_round"] == 0
