"""`calibration.judge_self_consistency`, pinned to exact values (nightly mutation survivors, #195).

No test called it: the nightly reported all 42 of its mutants as "no tests". It groups the
judge's votes under one criterion and view by swap group, scores only groups of exactly two
(the A/B and B/A orders of one comparison), and reports the share whose two canonical labels
differ. A private in-memory database per test.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.calibration import judge_self_consistency
from app.models import Base, Category, Criterion, Generator, JudgeVote, ModelOutput, Task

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


class _World:
    def __init__(self, db):
        self.db = db
        cat = Category(slug="c", name="C")
        gen = Generator(slug="g", name="G")
        self.crit = Criterion(slug="overall", name="Overall")
        self.other = Criterion(slug="visual_quality", name="Visual")
        db.add_all([cat, gen, self.crit, self.other])
        db.flush()
        self.task = Task(category_id=cat.id, title="t", prompt="p")
        db.add(self.task)
        db.flush()
        outs = [
            ModelOutput(task_id=self.task.id, generator_id=gen.id, asset_path=f"o{i}.glb")
            for i in range(2)
        ]
        db.add_all(outs)
        db.flush()
        self.lo, self.hi = sorted(o.id for o in outs)

    def vote(self, group: str, a: int, b: int, winner: str, *, crit=None, view=VIEW) -> None:
        self.db.add(
            JudgeVote(
                task_id=self.task.id,
                output_a_id=a,
                output_b_id=b,
                criterion_id=(crit or self.crit).id,
                winner=winner,
                view_condition=view,
                judge_model="m",
                swap_group=group,
            )
        )
        self.db.flush()


def test_one_flip_in_two_scored_groups_is_one_half(db):
    w = _World(db)
    lo, hi = w.lo, w.hi
    # Stored first: a lone vote and a three-vote group, neither scored. The three agree, so
    # scoring them would add a group without a flip.
    w.vote("single", lo, hi, "a")
    w.vote("triple", lo, hi, "a")
    w.vote("triple", hi, lo, "b")
    w.vote("triple", lo, hi, "a")
    # Consistent: lo won in both orders ("first", "first"). Read with no winner, each slot-b
    # output would win instead: hi, then lo, a flip.
    w.vote("steady", lo, hi, "a")
    w.vote("steady", hi, lo, "b")
    # A flip: slot a won in both orders, so lo then hi ("first", "second").
    w.vote("flip", lo, hi, "a")
    w.vote("flip", hi, lo, "a")
    # Other criterion and other view: two flipping groups that must not be read.
    w.vote("x-crit", lo, hi, "a", crit=w.other)
    w.vote("x-crit", hi, lo, "a", crit=w.other)
    w.vote("x-view", lo, hi, "a", view="single")
    w.vote("x-view", hi, lo, "a", view="single")
    db.commit()

    assert judge_self_consistency(db, w.crit.id, VIEW) == {"flip_rate": 0.5, "n_groups": 2}


def test_two_flips_in_two_groups_is_one(db):
    w = _World(db)
    lo, hi = w.lo, w.hi
    w.vote("g1", lo, hi, "a")
    w.vote("g1", hi, lo, "a")
    w.vote("g2", lo, hi, "tie")
    w.vote("g2", hi, lo, "b")
    db.commit()

    assert judge_self_consistency(db, w.crit.id, VIEW) == {"flip_rate": 1.0, "n_groups": 2}


def test_no_complete_group_is_none_while_one_steady_group_is_zero(db):
    w = _World(db)
    lo, hi = w.lo, w.hi
    w.vote("alone", lo, hi, "a")
    w.vote("steady", lo, hi, "tie", crit=w.other)
    w.vote("steady", hi, lo, "tie", crit=w.other)
    db.commit()

    assert judge_self_consistency(db, w.crit.id, VIEW) == {"flip_rate": None, "n_groups": 0}
    assert judge_self_consistency(db, w.other.id, VIEW) == {"flip_rate": 0.0, "n_groups": 1}
