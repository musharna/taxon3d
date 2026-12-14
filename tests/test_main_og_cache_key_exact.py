"""`app.main._og_cache_key`: the exact cache key of a model's share card (#195 sweep).

The key must move whenever the card can: on any recompute (the newest rating stamp, across
every generator) and on any vote for THIS generator (its outputs' comparison total, and only
its own). A private in-memory database (tests/_service_db.py) holds exactly the rows named here.
"""

from __future__ import annotations

import datetime as dt

import pytest

from app.main import _og_cache_key
from app.models import Rating
from tests._service_db import cat, close_db, crit, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _rating(db, g, c, updated):
    db.add(Rating(generator_id=g.id, criterion_id=c.id, updated=updated))
    db.flush()


def test_the_key_is_the_newest_rating_stamp_and_this_generators_vote_total(db):
    c = crit(db)
    t = task(db, cat(db, "plants"))
    mine, other = gen(db, "mine"), gen(db, "other")
    out(db, t, mine, n_comparisons=3)
    out(db, t, mine, n_comparisons=4)
    out(db, t, other, n_comparisons=100)  # another generator's votes are not this card's
    # The newest stamp is another generator's: any recompute moves every card.
    _rating(db, mine, c, dt.datetime(2026, 3, 1, 9, 0, 0))
    _rating(db, other, c, dt.datetime(2026, 3, 2, 9, 30, 0))

    assert _og_cache_key(db, mine) == f"{mine.id}:2026-03-02 09:30:00:7"


def test_no_ratings_and_no_outputs_still_make_a_key(db):
    lonely = gen(db, "lonely")
    assert _og_cache_key(db, lonely) == f"{lonely.id}:None:None"
