"""`completeness.enumerate_completeness_work`, pinned to exact values (nightly mutation survivors,
#195).

test_completeness_batch.py checks that one ordinary output of one covered task is *in* the
work list. Nothing checked what is left out: a task with no rubric, a rubric whose taxon has no
organ inventory, a rubric whose task row is gone, and the gold, reference-scan and untextured
outputs of a covered task. Each skipped case is placed BEFORE a kept one, so a skip that stopped
the loop instead of moving past it would drop the kept rows and fail. Each test compares the
whole returned list.

A private in-memory database per test, so the database holds only what the test made. No foreign-key pragma is set on it, as on a database another tool wrote,
so a rubric can point at a task that does not exist.
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.completeness import enumerate_completeness_work
from app.models import Base, Category, Generator, ModelOutput, Task, TraitRubric

COVERED = "Pinus sylvestris"  # has an organ inventory
COVERED_2 = "Solanum lycopersicum"
UNCOVERED = "Testus nullus"  # has none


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
        self.cat = Category(slug="c", name="C")
        self.gen = Generator(slug="g", name="G", paradigm="text_native")
        db.add_all([self.cat, self.gen])
        db.flush()

    def task(self, taxon=None) -> int:
        t = Task(category_id=self.cat.id, title="t", prompt="p")
        self.db.add(t)
        self.db.flush()
        if taxon is not None:
            self.db.add(TraitRubric(task_id=t.id, taxon=taxon))
            self.db.flush()
        return t.id

    def out(self, tid, *, gold=False, source="bio3d-arena", meta="{}") -> int:
        o = ModelOutput(
            task_id=tid,
            generator_id=self.gen.id,
            asset_path="x.glb",
            is_gold=gold,
            source=source,
            meta_json=meta,
        )
        self.db.add(o)
        self.db.flush()
        return o.id


def _seed(db):
    w = _World(db)
    ids = {}
    # task with no rubric: its output is never work
    ids["no_rubric"] = w.task()
    w.out(ids["no_rubric"])
    # rubric whose taxon has no inventory
    ids["uncovered"] = w.task(UNCOVERED)
    w.out(ids["uncovered"])
    # a rubric pointing at a task id that has no row
    ids["ghost"] = 9999
    db.add(TraitRubric(task_id=ids["ghost"], taxon=COVERED))
    db.flush()
    # a covered task: the excluded outputs come first, then two that are kept
    ids["pine"] = w.task(COVERED)
    w.out(ids["pine"], gold=True)
    w.out(ids["pine"], source="crops3d")  # a reference scan
    w.out(ids["pine"], meta=json.dumps({"untextured": True}))
    keep_1 = w.out(ids["pine"])
    keep_2 = w.out(ids["pine"], meta=json.dumps({"untextured": False}))
    # a second covered task with one kept output
    ids["tomato"] = w.task(COVERED_2)
    keep_3 = w.out(ids["tomato"], source="trellis")
    db.commit()
    return ids, (keep_1, keep_2, keep_3)


def test_work_is_one_row_per_eligible_output_of_a_covered_task(db):
    ids, (k1, k2, k3) = _seed(db)
    order = [ids["no_rubric"], ids["uncovered"], ids["ghost"], ids["pine"], ids["tomato"]]
    assert enumerate_completeness_work(db, order) == [
        {"output_id": k1, "taxon": COVERED},
        {"output_id": k2, "taxon": COVERED},
        {"output_id": k3, "taxon": COVERED_2},
    ]


def test_work_follows_the_task_ids_given(db):
    ids, (k1, k2, k3) = _seed(db)
    assert enumerate_completeness_work(db, [ids["tomato"], ids["pine"]]) == [
        {"output_id": k3, "taxon": COVERED_2},
        {"output_id": k1, "taxon": COVERED},
        {"output_id": k2, "taxon": COVERED},
    ]
    assert enumerate_completeness_work(db, [ids["tomato"]]) == [
        {"output_id": k3, "taxon": COVERED_2}
    ]
    assert enumerate_completeness_work(db, [ids["no_rubric"], ids["uncovered"]]) == []
    assert enumerate_completeness_work(db, []) == []
