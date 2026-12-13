"""Exact values for `service._get_or_create_judge_rating`, the row `recompute_judge_scope` writes.

No test called it directly: the recompute tests read a score or two off the board, so the four
columns it matches on (the global `category_id IS NULL` among them), the values a new row is
created with and the flush that gives it an id could change unseen. Each test reads the rows the
table holds afterwards, whole.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import service
from app.models import JudgeRating
from tests._service_db import cat, close_db, crit, gen, new_db


@pytest.fixture
def db():
    session = new_db()
    yield session
    close_db(session)


def _rows(db):
    return [
        (r.generator_id, r.criterion_id, r.view_condition, r.category_id, r.bt_score)
        for r in db.execute(select(JudgeRating).order_by(JudgeRating.id)).scalars()
    ]


def test_finds_the_global_row_that_matches_all_four_columns(db):
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    c1, c2 = crit(db, "overall"), crit(db, "shape")
    plants = cat(db, "plants")
    decoys = [
        JudgeRating(generator_id=g2.id, criterion_id=c1.id, view_condition="multi4", bt_score=1),
        JudgeRating(generator_id=g1.id, criterion_id=c2.id, view_condition="multi4", bt_score=2),
        JudgeRating(generator_id=g1.id, criterion_id=c1.id, view_condition="single", bt_score=3),
        JudgeRating(
            generator_id=g1.id,
            criterion_id=c1.id,
            view_condition="multi4",
            category_id=plants.id,
            bt_score=4,
        ),
    ]
    target = JudgeRating(
        generator_id=g1.id, criterion_id=c1.id, view_condition="multi4", bt_score=5
    )
    db.add_all(decoys + [target])
    db.flush()
    before = _rows(db)
    got = service._get_or_create_judge_rating(db, g1.id, c1.id, "multi4")
    assert got is target
    assert _rows(db) == before


def test_creates_flushes_and_then_finds_a_new_global_row(db):
    g1 = gen(db, "g1")
    c1 = crit(db, "overall")
    plants = cat(db, "plants")
    db.add(
        JudgeRating(
            generator_id=g1.id,
            criterion_id=c1.id,
            view_condition="multi4",
            category_id=plants.id,
            bt_score=4,
        )
    )
    db.flush()
    made = service._get_or_create_judge_rating(db, g1.id, c1.id, "multi4")
    assert isinstance(made.id, int)
    assert (made.generator_id, made.criterion_id, made.view_condition, made.category_id) == (
        g1.id,
        c1.id,
        "multi4",
        None,
    )
    assert _rows(db) == [
        (g1.id, c1.id, "multi4", plants.id, 4.0),
        (g1.id, c1.id, "multi4", None, 1000.0),
    ]
    assert service._get_or_create_judge_rating(db, g1.id, c1.id, "multi4") is made
    assert len(_rows(db)) == 2


def test_a_row_for_another_criterion_or_view_is_not_taken_for_this_one(db):
    g1 = gen(db, "g1")
    c1, c2 = crit(db, "overall"), crit(db, "shape")
    db.add_all(
        [
            JudgeRating(
                generator_id=g1.id, criterion_id=c2.id, view_condition="multi4", bt_score=2
            ),
            JudgeRating(
                generator_id=g1.id, criterion_id=c1.id, view_condition="single", bt_score=3
            ),
        ]
    )
    db.flush()
    made = service._get_or_create_judge_rating(db, g1.id, c1.id, "multi4")
    assert _rows(db) == [
        (g1.id, c2.id, "multi4", None, 2.0),
        (g1.id, c1.id, "single", None, 3.0),
        (g1.id, c1.id, "multi4", None, 1000.0),
    ]
    assert (made.criterion_id, made.view_condition) == (c1.id, "multi4")
