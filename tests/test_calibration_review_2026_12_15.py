"""Regressions from the 2026-12-15 correctness review of `app/calibration.py`.

Each test was seen failing on the unfixed module and sits beside a positive control that the
valid path still works. A private in-memory database per test, so every row is one the test made.

* `build_calibration_set` drew from an unordered `Task` query, so "deterministic for a given
  seed" held only where the engine happened to return rows by id (SQLite does, Postgres need
  not). `PRAGMA reverse_unordered_selects` makes SQLite return them the other way.
* A negative `n_per_criterion` sliced from the END of the shuffled universe (`[:-1]` keeps all
  but one pair) instead of being refused.
* A slug listed twice inserted the same rows twice and died on `uq_calibration_pair`.
* `replace=False` died on `uq_calibration_pair` as soon as the new draw met a row already kept,
  which a re-run with the same seed always does, so the whole batch was lost to one overlap.
* `canonical_label` read every winner that was not `a`, `tie` or `bad` as `b`, so a stray value
  (`"A"`, `""`, `None`) became a silent "second" in the kappa and flip rate. It now raises, and
  the two aggregate passes skip (and log) only the row that holds it.
"""

from __future__ import annotations

import itertools
import logging
import random

import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session

from app.calibration import (
    _all_pairs_by_task,
    _human_label_for_pair,
    build_calibration_set,
    canonical_label,
    human_vs_judge_kappa,
    judge_self_consistency,
)
from app.models import (
    Base,
    CalibrationPair,
    Category,
    Comparison,
    Criterion,
    Generator,
    JudgeVote,
    ModelOutput,
    Task,
    Vote,
)

VIEW = "multi4"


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


def _world(db, n_tasks: int, n_outputs: int, slugs=("overall",)) -> tuple[dict, list]:
    """`n_tasks` active tasks of `n_outputs` outputs each. Returns the criterion ids by slug and
    every pair in task-id order, i.e. the universe a deterministic sampler must shuffle."""
    cat = Category(slug="c", name="C")
    gen = Generator(slug="g", name="G")
    db.add_all([cat, gen])
    db.flush()
    crits = {s: Criterion(slug=s, name=s) for s in slugs}
    db.add_all(crits.values())
    pairs = []
    for t in range(n_tasks):
        task = Task(category_id=cat.id, title=f"t{t}", prompt="p")
        db.add(task)
        db.flush()
        outs = [
            ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"{t}-{i}.glb")
            for i in range(n_outputs)
        ]
        db.add_all(outs)
        db.flush()
        ids = sorted(o.id for o in outs)
        pairs += [(task.id, a, b) for a, b in itertools.combinations(ids, 2)]
    db.commit()
    return {s: c.id for s, c in crits.items()}, pairs


def _rows(db) -> list[tuple[int, int, int, int]]:
    return sorted(
        (p.criterion_id, p.task_id, p.output_a_id, p.output_b_id)
        for p in db.query(CalibrationPair).all()
    )


def _expected(pairs, seed: int, n: int) -> list[tuple[int, int, int]]:
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:n]


# ---------------------------------------------------------------------------
# Determinism does not depend on the engine's unordered row order
# ---------------------------------------------------------------------------


def test_the_reverse_unordered_pragma_really_reverses_an_unordered_task_query(db):
    """Control: without this the determinism test below could pass vacuously."""
    _world(db, n_tasks=3, n_outputs=2)
    plain = [t.id for t in db.execute(select(Task)).scalars()]
    db.execute(text("PRAGMA reverse_unordered_selects = ON"))
    db.expire_all()
    reversed_ = [t.id for t in db.execute(select(Task)).scalars()]
    assert plain == sorted(plain)
    assert reversed_ == sorted(plain, reverse=True)


def test_the_universe_is_in_task_id_order_whatever_order_the_engine_returns_tasks(db):
    _crit, pairs = _world(db, n_tasks=3, n_outputs=3)
    assert _all_pairs_by_task(db) == pairs  # positive control: rowid order

    db.execute(text("PRAGMA reverse_unordered_selects = ON"))
    db.expire_all()

    assert _all_pairs_by_task(db) == pairs


def test_the_same_seed_draws_the_same_set_whatever_order_the_engine_returns_tasks(db):
    crit, pairs = _world(db, n_tasks=3, n_outputs=3)
    want = sorted((crit["overall"], t, a, b) for t, a, b in _expected(pairs, 7, 4))
    # The reversed universe must draw a different set under this seed, or the test is vacuous.
    rev = sorted(pairs, key=lambda p: -p[0])
    assert sorted((crit["overall"], *p) for p in _expected(rev, 7, 4)) != want

    build_calibration_set(db, n_per_criterion=4, criteria_slugs=["overall"], seed=7)
    assert _rows(db) == want

    db.execute(text("PRAGMA reverse_unordered_selects = ON"))
    db.expire_all()
    build_calibration_set(db, n_per_criterion=4, criteria_slugs=["overall"], seed=7)

    assert _rows(db) == want


# ---------------------------------------------------------------------------
# n_per_criterion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [-1, -5])
def test_a_negative_count_is_refused_and_the_existing_set_is_kept(db, n):
    crit, pairs = _world(db, n_tasks=1, n_outputs=4)
    build_calibration_set(db, n_per_criterion=2, criteria_slugs=["overall"], seed=1)
    kept = _rows(db)
    assert len(kept) == 2

    with pytest.raises(ValueError, match="n_per_criterion"):
        build_calibration_set(db, n_per_criterion=n, criteria_slugs=["overall"], seed=1)

    db.rollback()
    assert _rows(db) == kept


def test_zero_draws_nothing_and_more_than_the_universe_draws_all_of_it(db):
    crit, pairs = _world(db, n_tasks=1, n_outputs=3)

    assert build_calibration_set(db, n_per_criterion=0, criteria_slugs=["overall"]) == {
        "created": 0,
        "per_criterion": {"overall": 0},
    }
    assert _rows(db) == []

    assert build_calibration_set(db, n_per_criterion=99, criteria_slugs=["overall"]) == {
        "created": 3,
        "per_criterion": {"overall": 3},
    }
    assert _rows(db) == sorted((crit["overall"], *p) for p in pairs)


# ---------------------------------------------------------------------------
# A slug listed twice
# ---------------------------------------------------------------------------


def test_a_slug_listed_twice_is_drawn_once(db):
    crit, pairs = _world(db, n_tasks=1, n_outputs=4, slugs=("overall", "visual_quality"))

    res = build_calibration_set(
        db, n_per_criterion=2, criteria_slugs=["overall", "visual_quality", "overall"], seed=3
    )

    chosen = _expected(pairs, 3, 2)
    assert res == {"created": 4, "per_criterion": {"overall": 2, "visual_quality": 2}}
    assert _rows(db) == sorted((crit[s], *p) for s in ("overall", "visual_quality") for p in chosen)


# ---------------------------------------------------------------------------
# replace=False meeting rows that are already there
# ---------------------------------------------------------------------------


def test_keeping_the_set_skips_pairs_already_in_it_and_adds_the_rest(db):
    crit, pairs = _world(db, n_tasks=1, n_outputs=4)
    first = build_calibration_set(db, n_per_criterion=2, criteria_slugs=["overall"], seed=9)
    assert first == {"created": 2, "per_criterion": {"overall": 2}}

    # Same seed, larger draw: its first two pairs are the two already kept.
    res = build_calibration_set(
        db, n_per_criterion=5, criteria_slugs=["overall"], seed=9, replace=False
    )

    assert res == {"created": 3, "per_criterion": {"overall": 3}}
    assert _rows(db) == sorted((crit["overall"], *p) for p in _expected(pairs, 9, 5))


def test_a_kept_row_stored_in_the_other_slot_order_is_the_same_pair(db):
    crit, pairs = _world(db, n_tasks=1, n_outputs=3)
    t, a, b = _expected(pairs, 4, 1)[0]
    db.add(CalibrationPair(task_id=t, output_a_id=b, output_b_id=a, criterion_id=crit["overall"]))
    db.commit()

    res = build_calibration_set(
        db, n_per_criterion=1, criteria_slugs=["overall"], seed=4, replace=False
    )

    assert res == {"created": 0, "per_criterion": {"overall": 0}}
    assert _rows(db) == [(crit["overall"], t, b, a)]


def test_a_kept_row_under_another_criterion_does_not_hide_the_pair(db):
    crit, pairs = _world(db, n_tasks=1, n_outputs=3, slugs=("overall", "visual_quality"))
    t, a, b = _expected(pairs, 4, 1)[0]
    db.add(CalibrationPair(task_id=t, output_a_id=a, output_b_id=b, criterion_id=crit["overall"]))
    db.commit()

    res = build_calibration_set(
        db, n_per_criterion=1, criteria_slugs=["visual_quality"], seed=4, replace=False
    )

    assert res == {"created": 1, "per_criterion": {"visual_quality": 1}}
    assert _rows(db) == sorted([(crit["overall"], t, a, b), (crit["visual_quality"], t, a, b)])


# ---------------------------------------------------------------------------
# canonical_label refuses a winner it does not know
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("winner", ["A", "B", "", "x", "first", None, ["a"], {"a": 1}])
def test_an_unknown_winner_is_a_value_error_not_a_silent_second(winner):
    with pytest.raises(ValueError, match="winner"):
        canonical_label(winner, 1, 2)


@pytest.mark.parametrize(
    ("winner", "a", "b", "want"),
    [
        ("a", 1, 2, "first"),
        ("b", 1, 2, "second"),
        ("a", 2, 1, "second"),
        ("b", 2, 1, "first"),
        ("tie", 1, 2, "tie"),
        ("bad", 2, 1, "bad"),
    ],
)
def test_every_known_winner_still_maps(winner, a, b, want):
    assert canonical_label(winner, a, b) == want


class _Judged:
    """Two calibration pairs under one criterion, each with a human and a judge vote."""

    def __init__(self, db):
        self.db = db
        cat = Category(slug="c", name="C")
        gen = Generator(slug="g", name="G")
        self.crit = Criterion(slug="overall", name="Overall")
        db.add_all([cat, gen, self.crit])
        db.flush()
        self.task = Task(category_id=cat.id, title="t", prompt="p")
        db.add(self.task)
        db.flush()
        outs = [
            ModelOutput(task_id=self.task.id, generator_id=gen.id, asset_path=f"o{i}.glb")
            for i in range(4)
        ]
        db.add_all(outs)
        db.flush()
        self.o = sorted(o.id for o in outs)

    def pair(self, a, b):
        cp = CalibrationPair(
            task_id=self.task.id, output_a_id=a, output_b_id=b, criterion_id=self.crit.id
        )
        self.db.add(cp)
        self.db.flush()
        return cp

    def human(self, a, b, winner):
        comp = Comparison(
            task_id=self.task.id,
            output_a_id=a,
            output_b_id=b,
            criterion_id=self.crit.id,
            session_id="s",
        )
        self.db.add(comp)
        self.db.flush()
        self.db.add(Vote(comparison_id=comp.id, winner=winner, session_id="s"))
        self.db.flush()

    def judge(self, a, b, winner, group):
        self.db.add(
            JudgeVote(
                task_id=self.task.id,
                output_a_id=a,
                output_b_id=b,
                criterion_id=self.crit.id,
                winner=winner,
                view_condition=VIEW,
                judge_model="m",
                swap_group=group,
            )
        )
        self.db.flush()


def test_a_single_pair_read_with_a_stray_human_winner_raises(db):
    w = _Judged(db)
    o1, o2 = w.o[0], w.o[1]
    cp = w.pair(o1, o2)
    w.human(o1, o2, "A")
    db.commit()

    with pytest.raises(ValueError, match="winner"):
        _human_label_for_pair(db, cp)


def test_kappa_skips_only_the_pair_with_a_stray_winner_and_logs_it(db, caplog):
    w = _Judged(db)
    o1, o2, o3, o4 = w.o
    # The bad pair is stored FIRST, so an exception or an early stop would lose the good ones.
    w.pair(o1, o2)
    w.human(o1, o2, "A")  # stray human winner
    w.judge(o1, o2, "a", "g12")
    w.pair(o3, o4)
    w.human(o3, o4, "b")
    w.judge(o3, o4, "x", "g34")  # stray judge winner
    w.pair(o1, o3)
    w.human(o1, o3, "a")  # first
    w.judge(o1, o3, "a", "g13")  # first
    w.pair(o2, o4)
    w.human(o2, o4, "b")  # second
    w.judge(o2, o4, "b", "g24")  # second
    db.commit()

    with caplog.at_level(logging.ERROR, logger="app.calibration"):
        res = human_vs_judge_kappa(db, w.crit.id, VIEW)

    assert res == {"kappa": 1.0, "n": 2}
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 2
    assert all("calibration pair" in m for m in errors)
    assert "'A'" in errors[0] and "'x'" in errors[1]


def test_self_consistency_skips_only_the_group_with_a_stray_winner_and_logs_it(db, caplog):
    w = _Judged(db)
    lo, hi = w.o[0], w.o[1]
    w.judge(lo, hi, "A", "bad-group")  # stray, stored first
    w.judge(hi, lo, "b", "bad-group")
    w.judge(lo, hi, "a", "steady")  # first, first
    w.judge(hi, lo, "b", "steady")
    w.judge(lo, hi, "a", "flip")  # first, second
    w.judge(hi, lo, "a", "flip")
    db.commit()

    with caplog.at_level(logging.ERROR, logger="app.calibration"):
        res = judge_self_consistency(db, w.crit.id, VIEW)

    assert res == {"flip_rate": 0.5, "n_groups": 2}
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "bad-group" in errors[0] and "'A'" in errors[0]
