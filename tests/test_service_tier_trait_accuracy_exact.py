"""Exact values for `service.tier_trait_accuracy`, the per-difficulty-tier Mode-C accuracy.

No test compared its rows whole, so which scores are left out (no accuracy, a deleted or gold
output, a task with no tier), the mean and its rounding, and the canonical tier order with its
skip of an empty tier could change unseen. Each test compares the whole list on a private
in-memory database.
"""

from __future__ import annotations

import pytest

from app import service
from app.models import TaskDifficulty, TraitScore
from tests._service_db import cat, close_db, fk_off, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _score(db, output_id, acc):
    db.add(TraitScore(output_id=output_id, botanical_accuracy=acc, n_scored=1, n_total=1))
    db.flush()


def test_the_whole_list_in_tier_order(db):
    c = cat(db, "plants")
    hard, easy, untiered = task(db, c), task(db, c), task(db, c)
    db.add_all(
        [TaskDifficulty(task_id=hard.id, tier="hard"), TaskDifficulty(task_id=easy.id, tier="easy")]
    )
    g = gen(db, "g")
    h1, h2, h3 = out(db, hard, g), out(db, hard, g), out(db, hard, g)
    e1, egold, enone = out(db, easy, g), out(db, easy, g, is_gold=True), out(db, easy, g)
    u1 = out(db, untiered, g)
    fk_off(db)
    # Each kind of skipped score is stored BEFORE the ones counted, so a skip that stopped the
    # scan instead of passing over one row would lose them.
    _score(db, enone.id, None)
    _score(db, 9999, 0.0)
    _score(db, egold.id, 0.0)
    _score(db, u1.id, 0.0)
    _score(db, h1.id, 1.0)  # stored before the easy one: the order must still be easy, hard
    _score(db, h2.id, 0.0)
    _score(db, h3.id, 0.5)
    _score(db, e1.id, 2 / 3)
    db.commit()
    assert service.tier_trait_accuracy(db) == [
        {"tier": "easy", "mean_accuracy": 0.667, "n_outputs": 1},
        {"tier": "hard", "mean_accuracy": 0.5, "n_outputs": 3},
    ]


def test_every_tier_and_none(db):
    assert service.tier_trait_accuracy(db) == []
    c = cat(db, "plants")
    g = gen(db, "g")
    for tier, acc in (("moderate", 0.1234), ("hard", 0.0), ("easy", 1.0)):
        t = task(db, c)
        db.add(TaskDifficulty(task_id=t.id, tier=tier))
        _score(db, out(db, t, g).id, acc)
    db.commit()
    assert service.tier_trait_accuracy(db) == [
        {"tier": "easy", "mean_accuracy": 1.0, "n_outputs": 1},
        {"tier": "moderate", "mean_accuracy": 0.123, "n_outputs": 1},
        {"tier": "hard", "mean_accuracy": 0.0, "n_outputs": 1},
    ]
