"""Exact values for `service.get_or_create_rating`, the Rating row every vote's Elo update reads.

Its callers' tests read Elo off a fresh board, so which scope a lookup matches (the global row
with a NULL category, or one category's row), and the defaults of a created row, could change
unseen. Each test here reads back the rows by id on a private database.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import service
from app.models import Rating
from tests._service_db import cat, close_db, crit, gen, new_db


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _rows(db):
    return [
        (r.generator_id, r.criterion_id, r.category_id, r.elo, r.n_games)
        for r in db.execute(select(Rating).order_by(Rating.id)).scalars()
    ]


def test_creates_a_global_row_then_returns_the_same_one(db):
    g, c = gen(db, "g1"), crit(db)
    r = service.get_or_create_rating(db, g.id, c.id)
    assert r.id is not None  # flushed, so a caller can read the id at once
    assert _rows(db) == [(g.id, c.id, None, 1000.0, 0)]
    assert service.get_or_create_rating(db, g.id, c.id) is r
    assert _rows(db) == [(g.id, c.id, None, 1000.0, 0)]


def test_a_category_row_is_separate_from_the_global_row(db):
    g, c, k1, k2 = gen(db, "g1"), crit(db), cat(db, "plants"), cat(db, "fungi")
    glob = service.get_or_create_rating(db, g.id, c.id)
    in_k1 = service.get_or_create_rating(db, g.id, c.id, k1.id)
    in_k2 = service.get_or_create_rating(db, g.id, c.id, category_id=k2.id)
    assert len({glob.id, in_k1.id, in_k2.id}) == 3
    assert _rows(db) == [
        (g.id, c.id, None, 1000.0, 0),
        (g.id, c.id, k1.id, 1000.0, 0),
        (g.id, c.id, k2.id, 1000.0, 0),
    ]
    assert service.get_or_create_rating(db, g.id, c.id, k1.id) is in_k1
    assert service.get_or_create_rating(db, g.id, c.id, None) is glob


def test_generator_and_criterion_each_select_the_row(db):
    g1, g2, c1, c2 = gen(db, "g1"), gen(db, "g2"), crit(db, "overall"), crit(db, "shape")
    a = service.get_or_create_rating(db, g1.id, c1.id)
    b = service.get_or_create_rating(db, g2.id, c1.id)
    d = service.get_or_create_rating(db, g1.id, c2.id)
    assert len({a.id, b.id, d.id}) == 3
    assert service.get_or_create_rating(db, g2.id, c1.id) is b
    assert service.get_or_create_rating(db, g1.id, c2.id) is d
