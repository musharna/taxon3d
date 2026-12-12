"""Exact values for `service.dgen_trajectory`, the D-Gen rows behind /api/dgen.json and the
multi-model section of `scripts/run_dgen_ab.py`'s report.

The nightly (#195) left 29 of its mutants alive. The one test read two round numbers, the two
fidelities and the lift of a single taxon whose rounds were stored in order and whose promoted
round was also its highest, so the run filter, the model id, the sort, every key of a round, and
the fallback when no round is promoted could all change unseen. Each test here compares the
whole returned list (or one whole entry) with a literal.

Each test gets a private in-memory database: the suite's shared one holds D-Gen rows other
modules commit, and `run_id=None` returns every row there is. Fidelities are multiples of 1/8 so
every lift is exact. No foreign-key pragma is set on this engine, as on a database another tool
wrote, so a round whose run row is gone can be stored.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import service
from app.models import Base, DGenIteration, DGenRun


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = Session(engine)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _run(db, model_id: str) -> int:
    run = DGenRun(model_id=model_id)
    db.add(run)
    db.flush()
    return run.id


def _it(db, run_id, taxon, rnd, fidelity, *, status="ok", cat="", best=False):
    db.add(
        DGenIteration(
            run_id=run_id,
            taxon=taxon,
            round=rnd,
            fidelity=fidelity,
            status=status,
            completeness_category=cat,
            is_best=best,
        )
    )
    db.flush()


def _round(rnd, fidelity, cat, status, best):
    return {
        "round": rnd,
        "fidelity": fidelity,
        "completeness_category": cat,
        "status": status,
        "is_best": best,
    }


def _by_key(rows):
    return sorted(rows, key=lambda r: (r["run_id"], r["taxon"]))


def _seed(db):
    """Two runs, five (run, taxon) groups, each built to pin one part of the function."""
    a = _run(db, "model-a")
    b = _run(db, "model-b")
    # Rosa in run a: stored out of round order; round 1 is promoted.
    _it(db, a, "Rosa", 2, 0.5, cat="partial")
    _it(db, a, "Rosa", 0, 0.25, cat="sparse")
    _it(db, a, "Rosa", 1, 0.75, cat="complete", best=True)
    # Pinus in run a: nothing promoted and round 0 has no fidelity, so no lift.
    _it(db, a, "Pinus", 0, None, status="error")
    _it(db, a, "Pinus", 1, 0.5)
    _it(db, a, "Pinus", 2, 0.25)
    # Rosa in run b: the same taxon in another run stays its own entry. Nothing promoted, so
    # the best is the highest fidelity any round has, skipping the round with none.
    _it(db, b, "Rosa", 0, 0.25)
    _it(db, b, "Rosa", 1, None, status="render_error")
    _it(db, b, "Rosa", 2, 0.75)
    # Quercus in run b: no round has a fidelity at all.
    _it(db, b, "Quercus", 0, None, status="error")
    _it(db, b, "Quercus", 1, None, status="timeout")
    db.commit()
    return a, b


def _expected(a, b):
    return {
        a: [
            {
                "run_id": a,
                "model_id": "model-a",
                "taxon": "Pinus",
                "rounds": [
                    _round(0, None, "", "error", False),
                    _round(1, 0.5, "", "ok", False),
                    _round(2, 0.25, "", "ok", False),
                ],
                "fidelity_0": None,
                "fidelity_best": 0.5,
                "lift": None,
            },
            {
                "run_id": a,
                "model_id": "model-a",
                "taxon": "Rosa",
                "rounds": [
                    _round(0, 0.25, "sparse", "ok", False),
                    _round(1, 0.75, "complete", "ok", True),
                    _round(2, 0.5, "partial", "ok", False),
                ],
                "fidelity_0": 0.25,
                "fidelity_best": 0.75,
                "lift": 0.5,
            },
        ],
        b: [
            {
                "run_id": b,
                "model_id": "model-b",
                "taxon": "Quercus",
                "rounds": [
                    _round(0, None, "", "error", False),
                    _round(1, None, "", "timeout", False),
                ],
                "fidelity_0": None,
                "fidelity_best": None,
                "lift": None,
            },
            {
                "run_id": b,
                "model_id": "model-b",
                "taxon": "Rosa",
                "rounds": [
                    _round(0, 0.25, "", "ok", False),
                    _round(1, None, "", "render_error", False),
                    _round(2, 0.75, "", "ok", False),
                ],
                "fidelity_0": 0.25,
                "fidelity_best": 0.75,
                "lift": 0.5,
            },
        ],
    }


def test_every_run_every_taxon_exactly(db):
    a, b = _seed(db)
    exp = _expected(a, b)
    assert _by_key(service.dgen_trajectory(db)) == exp[a] + exp[b]


def test_run_id_returns_that_run_only(db):
    a, b = _seed(db)
    exp = _expected(a, b)
    assert _by_key(service.dgen_trajectory(db, run_id=a)) == exp[a]
    assert _by_key(service.dgen_trajectory(db, run_id=b)) == exp[b]
    assert service.dgen_trajectory(db, run_id=b + 1) == []


def test_the_promoted_round_is_the_best_even_when_another_round_scored_higher(db):
    """`fidelity_best` is the promoted round's fidelity, not the highest any round holds."""
    run = _run(db, "m")
    _it(db, run, "Rosa", 0, 0.125)
    _it(db, run, "Rosa", 1, 0.375, best=True)
    _it(db, run, "Rosa", 2, 0.875, status="render_error")
    db.commit()
    assert service.dgen_trajectory(db) == [
        {
            "run_id": run,
            "model_id": "m",
            "taxon": "Rosa",
            "rounds": [
                _round(0, 0.125, "", "ok", False),
                _round(1, 0.375, "", "ok", True),
                _round(2, 0.875, "", "render_error", False),
            ],
            "fidelity_0": 0.125,
            "fidelity_best": 0.375,
            "lift": 0.25,
        }
    ]


def test_a_round_whose_run_row_is_gone_has_an_empty_model_id(db):
    """A database another tool wrote can hold rounds whose run was deleted; they still appear."""
    run = _run(db, "m")
    _it(db, run, "Rosa", 0, 0.5)
    _it(db, run + 1, "Rosa", 0, 0.5)
    db.commit()
    assert _by_key(service.dgen_trajectory(db)) == [
        {
            "run_id": run,
            "model_id": "m",
            "taxon": "Rosa",
            "rounds": [_round(0, 0.5, "", "ok", False)],
            "fidelity_0": 0.5,
            "fidelity_best": 0.5,
            "lift": 0.0,
        },
        {
            "run_id": run + 1,
            "model_id": "",
            "taxon": "Rosa",
            "rounds": [_round(0, 0.5, "", "ok", False)],
            "fidelity_0": 0.5,
            "fidelity_best": 0.5,
            "lift": 0.0,
        },
    ]


def test_no_rounds_is_an_empty_list(db):
    _run(db, "m")
    db.commit()
    assert service.dgen_trajectory(db) == []
