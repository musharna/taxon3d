"""`difficulty._accumulate_scorecard`, pinned to exact values (nightly mutation survivor, #195).

The kingdom scope (`category_ids`) was only ever exercised through pages on the shared
database, so nothing compared which outputs it keeps: joining each output to the wrong task
row went unseen. Here a private in-memory database holds two tasks in the scoped category and
one outside it, and the whole accumulator is compared with a literal. The lookups are written
by hand, so every branch (scored or not, a None in each metric, structural and completeness
present or absent) is placed on purpose.
"""

from __future__ import annotations

import pytest

from app.difficulty import _accumulate_scorecard
from app.models import Category, Generator, ModelOutput, Task
from tests._service_db import close_db, new_db


@pytest.fixture
def db():
    session = new_db()
    try:
        yield session
    finally:
        close_db(session)


def _empty(n_outputs=0, n_scored=0, **lists):
    a = {
        "n_outputs": n_outputs,
        "n_scored": n_scored,
        "chamfer": [],
        "fscore": [],
        "structural": [],
        "verdicts": [],
        "completeness": [],
        "complete_cats": [],
    }
    a.update(lists)
    return a


def _world(db):
    cat_a = Category(slug="a", name="A")
    cat_b = Category(slug="b", name="B")
    g1 = Generator(slug="g1", name="G1")
    g2 = Generator(slug="g2", name="G2")
    db.add_all([cat_a, cat_b, g1, g2])
    db.flush()
    t_a1 = Task(category_id=cat_a.id, title="a1", prompt="p")
    t_a2 = Task(category_id=cat_a.id, title="a2", prompt="p")
    t_b = Task(category_id=cat_b.id, title="b", prompt="p")
    db.add_all([t_a1, t_a2, t_b])
    db.flush()
    outs = {
        "a1_g1": ModelOutput(task_id=t_a1.id, generator_id=g1.id, asset_path="1.glb"),
        "a1_g2": ModelOutput(task_id=t_a1.id, generator_id=g2.id, asset_path="2.glb"),
        "a2_g1": ModelOutput(task_id=t_a2.id, generator_id=g1.id, asset_path="3.glb"),
        "b_g1": ModelOutput(task_id=t_b.id, generator_id=g1.id, asset_path="4.glb"),
        "gold": ModelOutput(task_id=t_a1.id, generator_id=g1.id, asset_path="5.glb", is_gold=True),
    }
    db.add_all(outs.values())
    db.flush()
    o = {k: v.id for k, v in outs.items()}
    lookups = {
        "tier_by_task": {t_a1.id: "hard", t_b.id: "easy"},  # t_a2 untiered
        # a1_g1 fully scored; a1_g2 scored with every metric None; a2_g1 / b_g1 unscored
        "chamfer": {o["a1_g1"]: 0.25, o["a1_g2"]: None, o["gold"]: 9.0},
        "fscore": {o["a1_g1"]: 0.5, o["a1_g2"]: None, o["gold"]: 9.0},
        "verdict": {o["a1_g1"]: "PASS", o["a1_g2"]: None, o["gold"]: "PASS"},
        "structural": {o["a1_g1"]: 0.75, o["a1_g2"]: None, o["a2_g1"]: 0.125},
        "completeness": {
            o["a1_g1"]: ("complete", 1.0),
            o["a2_g1"]: ("fragment", None),
            o["b_g1"]: ("partial", 0.5),
        },
    }
    return cat_a, cat_b, g1, g2, lookups


def test_unscoped_accumulates_every_non_gold_output(db):
    cat_a, cat_b, g1, g2, lk = _world(db)
    acc = _accumulate_scorecard(db, lk, lambda out: out.generator_id)
    assert acc == {
        ("hard", g1.id): _empty(
            1,
            1,
            chamfer=[0.25],
            fscore=[0.5],
            verdicts=["PASS"],
            structural=[0.75],
            completeness=[1.0],
            complete_cats=["complete"],
        ),
        ("hard", g2.id): _empty(1, 1),
        ("untiered", g1.id): _empty(1, 0, structural=[0.125], complete_cats=["fragment"]),
        ("easy", g1.id): _empty(1, 0, completeness=[0.5], complete_cats=["partial"]),
    }


def test_category_scope_keeps_only_that_category_outputs(db):
    cat_a, cat_b, g1, g2, lk = _world(db)
    group = lambda out: out.generator_id  # noqa: E731

    acc = _accumulate_scorecard(db, lk, group, category_ids={cat_b.id})
    assert acc == {("easy", g1.id): _empty(1, 0, completeness=[0.5], complete_cats=["partial"])}

    acc = _accumulate_scorecard(db, lk, group, category_ids={cat_a.id})
    assert set(acc) == {("hard", g1.id), ("hard", g2.id), ("untiered", g1.id)}
    assert [a["n_outputs"] for a in acc.values()] == [1, 1, 1]

    assert _accumulate_scorecard(db, lk, group, category_ids=set()) == {}


def test_group_of_decides_the_second_key(db):
    cat_a, cat_b, g1, g2, lk = _world(db)
    acc = _accumulate_scorecard(db, lk, lambda out: "all", category_ids={cat_a.id})
    assert sorted(acc) == [("hard", "all"), ("untiered", "all")]
    assert acc[("hard", "all")] == _empty(
        2,
        2,
        chamfer=[0.25],
        fscore=[0.5],
        verdicts=["PASS"],
        structural=[0.75],
        completeness=[1.0],
        complete_cats=["complete"],
    )
