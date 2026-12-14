"""`calibration.human_vs_judge_kappa`, pinned to exact values (nightly mutation survivors, #195).

No test called it: the nightly reported all 58 of its mutants as "no tests". It pairs the latest
human label of each calibration pair under one criterion with the judge's canonical-order vote
(output_a = lower id) under the same criterion and view, drops pairs missing either side or
labelled "bad" by either, and scores the rest with Cohen's kappa.

The four skipped pairs are stored FIRST, so a loop that stopped at a skip instead of moving past
it scores nothing. Each judge distractor would change a counted label if it were read.
A private in-memory database per test.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.calibration import human_vs_judge_kappa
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
            for i in range(5)
        ]
        db.add_all(outs)
        db.flush()
        self.o = [None, *sorted(o.id for o in outs)]  # self.o[1] .. self.o[5], ascending

    def pair(self, a: int, b: int, crit=None) -> None:
        self.db.add(
            CalibrationPair(
                task_id=self.task.id,
                output_a_id=self.o[a],
                output_b_id=self.o[b],
                criterion_id=(crit or self.crit).id,
            )
        )
        self.db.flush()

    def human(self, a: int, b: int, winner: str, crit=None) -> None:
        comp = Comparison(
            task_id=self.task.id,
            output_a_id=self.o[a],
            output_b_id=self.o[b],
            criterion_id=(crit or self.crit).id,
            session_id="s",
        )
        self.db.add(comp)
        self.db.flush()
        self.db.add(Vote(comparison_id=comp.id, winner=winner, session_id="s"))
        self.db.flush()

    def judge(self, a: int, b: int, winner: str, *, crit=None, view: str = VIEW) -> None:
        self.db.add(
            JudgeVote(
                task_id=self.task.id,
                output_a_id=self.o[a],
                output_b_id=self.o[b],
                criterion_id=(crit or self.crit).id,
                winner=winner,
                view_condition=view,
                judge_model="m",
                swap_group=f"{a}-{b}-{winner}",
            )
        )
        self.db.flush()


def test_kappa_over_the_counted_pairs_is_seven_elevenths(db):
    w = _World(db)
    # Skipped pairs, stored first.
    w.pair(1, 4)  # human only
    w.human(1, 4, "a")
    w.pair(2, 4)  # judge only
    w.judge(2, 4, "a")
    w.pair(3, 4)  # human says bad
    w.human(3, 4, "bad")
    w.judge(3, 4, "a")
    w.pair(1, 5)  # judge says bad
    w.human(1, 5, "a")
    w.judge(1, 5, "bad")

    # Counted pairs: (human, judge) = (first, first), (second, second), (second, first),
    # (tie, tie). obs 3/4, marginals (1, 2, 1) and (2, 1, 1), exp 5/16, kappa 7/11.
    w.pair(1, 2)
    w.human(1, 2, "a")
    w.pair(1, 3)
    w.human(1, 3, "b")
    w.pair(2, 3)
    w.human(2, 3, "b")
    w.pair(2, 5)
    w.human(2, 5, "tie")

    # Judge votes. Distractors for (2, 3) come before its real vote, and each reads "second"
    # where the real vote reads "first".
    w.judge(1, 2, "a")  # first
    w.judge(1, 3, "b")  # second; also has output_b == o3, the hi of (2, 3)
    w.judge(2, 5, "tie")  # tie; also has output_a == o2, the lo of (2, 3)
    w.judge(2, 3, "b", crit=w.other)  # other criterion
    w.judge(2, 3, "b", view="single")  # other view
    w.judge(3, 2, "a")  # slots reversed: not the canonical-order vote
    w.judge(2, 3, "a")  # THE vote: first

    # A pair under the other criterion, with a human vote there and a judge vote under ours.
    w.pair(3, 5, crit=w.other)
    w.human(3, 5, "a", crit=w.other)
    w.judge(3, 5, "b")
    db.commit()

    res = human_vs_judge_kappa(db, w.crit.id, VIEW)

    assert res == {"kappa": pytest.approx(7 / 11, abs=1e-12), "n": 4}
    assert set(res) == {"kappa", "n"}


def test_no_pairs_is_none_while_one_agreeing_pair_is_one(db):
    w = _World(db)
    w.pair(1, 2)
    w.human(1, 2, "a")
    w.judge(1, 2, "a")
    db.commit()

    assert human_vs_judge_kappa(db, w.other.id, VIEW) == {"kappa": None, "n": 0}
    assert human_vs_judge_kappa(db, w.crit.id, "single") == {"kappa": None, "n": 0}
    assert human_vs_judge_kappa(db, w.crit.id, VIEW) == {"kappa": 1.0, "n": 1}
