"""`calibration.build_calibration_set`, pinned to exact values (nightly mutation survivors, #195).

test_calibration.py checks counts on a shared database, always with an explicit seed and an
explicit `n_per_criterion`, so the defaults (50 pairs, seed 12345, replace=True) and the
result for a criterion that does not exist were never read.

A private in-memory database per test, so the universe of pairs is exactly what the test made.
"""

from __future__ import annotations

import itertools
import random

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.calibration import STUDY_CRITERIA, build_calibration_set
from app.models import Base, CalibrationPair, Category, Criterion, Generator, ModelOutput, Task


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


def _world(db, n_outputs: int) -> tuple[int, dict[str, int], list[tuple[int, int, int]]]:
    """One active task with `n_outputs` outputs and the three study criteria.

    Returns the task id, the criterion ids by slug, and every pair in sampler order
    (sorted output ids, `itertools.combinations`).
    """
    cat = Category(slug="c", name="C")
    gen = Generator(slug="g", name="G")
    db.add_all([cat, gen])
    db.flush()
    crits = {slug: Criterion(slug=slug, name=slug) for slug in STUDY_CRITERIA}
    db.add_all(crits.values())
    task = Task(category_id=cat.id, title="t", prompt="p")
    db.add(task)
    db.flush()
    outs = [
        ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"o{i}.glb")
        for i in range(n_outputs)
    ]
    db.add_all(outs)
    db.commit()
    ids = sorted(o.id for o in outs)
    pairs = [(task.id, a, b) for a, b in itertools.combinations(ids, 2)]
    return task.id, {s: c.id for s, c in crits.items()}, pairs


def _rows(db) -> list[tuple[int, int, int, int]]:
    return sorted(
        (p.criterion_id, p.task_id, p.output_a_id, p.output_b_id)
        for p in db.query(CalibrationPair).all()
    )


def test_defaults_draw_50_pairs_per_criterion_from_the_seed_12345_shuffle(db):
    """55 pairs exist, so a default of 51 would draw 51; seed 12345 fixes WHICH 50."""
    _tid, crit_ids, pairs = _world(db, n_outputs=11)
    assert len(pairs) == 55

    res = build_calibration_set(db)

    shuffled = list(pairs)
    random.Random(12345).shuffle(shuffled)
    chosen = shuffled[:50]
    assert res == {
        "created": 150,
        "per_criterion": {"overall": 50, "visual_quality": 50, "structural_accuracy": 50},
    }
    assert _rows(db) == sorted(
        (crit_ids[slug], t, a, b) for slug in STUDY_CRITERIA for t, a, b in chosen
    )


def test_a_second_default_run_replaces_the_set_instead_of_adding_to_it(db):
    """replace defaults to True: without the delete the second insert would hit the
    uq_calibration_pair constraint (or, without one, double every row)."""
    _world(db, n_outputs=4)
    first = build_calibration_set(db, n_per_criterion=3, seed=1)
    rows_first = _rows(db)
    assert first["created"] == 9
    assert len(rows_first) == 9

    second = build_calibration_set(db, n_per_criterion=3, seed=1)

    assert second == first
    assert _rows(db) == rows_first


def test_replace_false_keeps_the_rows_already_there(db):
    """The positive control for the default above: replace=False really does keep them."""
    tid, crit_ids, pairs = _world(db, n_outputs=4)
    db.add(
        CalibrationPair(
            task_id=tid,
            output_a_id=pairs[0][1],
            output_b_id=pairs[0][2],
            criterion_id=crit_ids["overall"],
        )
    )
    db.commit()

    res = build_calibration_set(db, n_per_criterion=0, replace=False)

    assert res == {
        "created": 0,
        "per_criterion": {"overall": 0, "visual_quality": 0, "structural_accuracy": 0},
    }
    assert _rows(db) == [(crit_ids["overall"], tid, pairs[0][1], pairs[0][2])]


def test_a_missing_criterion_counts_zero_and_the_next_one_is_still_drawn(db):
    """The unknown slug comes FIRST: a loop that stopped at it would draw nothing at all."""
    tid, crit_ids, pairs = _world(db, n_outputs=3)

    res = build_calibration_set(
        db, n_per_criterion=2, criteria_slugs=["no-such", "overall"], seed=5
    )

    shuffled = list(pairs)
    random.Random(5).shuffle(shuffled)
    assert res == {"created": 2, "per_criterion": {"no-such": 0, "overall": 2}}
    assert _rows(db) == sorted((crit_ids["overall"], t, a, b) for t, a, b in shuffled[:2])
