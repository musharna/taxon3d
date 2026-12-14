"""`calibration._human_label_for_pair`, pinned to exact values (nightly mutation survivors, #195).

No test called it: the nightly reported all 27 of its mutants as "no tests". It picks the latest
human vote on a calibration pair, in either slot order, under the pair's criterion, never a gold
comparison, and maps it to the order-free label.

Every distractor below would give a DIFFERENT label from the right answer if it were picked, so
dropping any one filter changes the result. A private in-memory database per test.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.calibration import _human_label_for_pair
from app.models import (
    Base,
    CalibrationPair,
    Category,
    Comparison,
    Criterion,
    Generator,
    ModelOutput,
    Task,
    Vote,
)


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
        self.other_crit = Criterion(slug="visual_quality", name="Visual")
        db.add_all([cat, gen, self.crit, self.other_crit])
        db.flush()
        self.task = Task(category_id=cat.id, title="t", prompt="p")
        db.add(self.task)
        db.flush()
        outs = [
            ModelOutput(task_id=self.task.id, generator_id=gen.id, asset_path=f"o{i}.glb")
            for i in range(3)
        ]
        db.add_all(outs)
        db.flush()
        self.o1, self.o2, self.o3 = sorted(o.id for o in outs)

    def pair(self, a: int, b: int) -> CalibrationPair:
        cp = CalibrationPair(
            task_id=self.task.id, output_a_id=a, output_b_id=b, criterion_id=self.crit.id
        )
        self.db.add(cp)
        self.db.flush()
        return cp

    def vote(self, a: int, b: int, winner: str, *, crit=None, gold=False) -> None:
        comp = Comparison(
            task_id=self.task.id,
            output_a_id=a,
            output_b_id=b,
            criterion_id=(crit or self.crit).id,
            session_id="s",
            is_gold=gold,
        )
        self.db.add(comp)
        self.db.flush()
        self.db.add(Vote(comparison_id=comp.id, winner=winner, session_id="s"))
        self.db.flush()


def test_the_latest_vote_in_either_slot_order_wins_over_every_distractor(db):
    w = _World(db)
    cp = w.pair(w.o1, w.o2)
    w.vote(w.o1, w.o2, "a")  # older, same pair: "first"
    w.vote(w.o2, w.o1, "a")  # THE answer, slots reversed: o2 won -> "second"
    w.vote(w.o1, w.o2, "a", crit=w.other_crit)  # newer, other criterion: "first"
    w.vote(w.o1, w.o2, "a", gold=True)  # newer, a gold check: "first"
    w.vote(w.o3, w.o1, "b")  # newest, another pair sharing o1: "first"
    db.commit()

    assert _human_label_for_pair(db, cp) == "second"


def test_the_slot_order_of_the_vote_not_of_the_pair_decides_the_label(db):
    """The same vote read through a pair stored the other way round gives the same label."""
    w = _World(db)
    cp_fwd = w.pair(w.o1, w.o2)
    cp_rev = w.pair(w.o2, w.o1)
    w.vote(w.o1, w.o2, "b")  # o2 won -> "second" whichever way the pair is stored
    db.commit()

    assert _human_label_for_pair(db, cp_fwd) == "second"
    assert _human_label_for_pair(db, cp_rev) == "second"


@pytest.mark.parametrize("winner", ["tie", "bad"])
def test_tie_and_bad_pass_through(db, winner):
    w = _World(db)
    cp = w.pair(w.o1, w.o2)
    w.vote(w.o1, w.o2, "a")
    w.vote(w.o1, w.o2, winner)
    db.commit()

    assert _human_label_for_pair(db, cp) == winner


def test_a_pair_with_only_gold_other_criterion_or_other_pair_votes_is_none(db):
    """None when no vote qualifies, with a qualifying vote on a second pair as the control."""
    w = _World(db)
    cp = w.pair(w.o1, w.o2)
    cp_voted = w.pair(w.o2, w.o3)
    w.vote(w.o1, w.o2, "a", gold=True)
    w.vote(w.o1, w.o2, "a", crit=w.other_crit)
    w.vote(w.o1, w.o3, "a")
    w.vote(w.o3, w.o2, "a")  # o3 won on (o2, o3) -> "second"
    db.commit()

    assert _human_label_for_pair(db, cp) is None
    assert _human_label_for_pair(db, cp_voted) == "second"
