"""Exact values for `service._vote_watermark`, the key the verified board's memo is refreshed on.

Reached only through the memo, which its tests never refreshed by a vote, so which numbers it
reads (vote count, newest id, newest timestamp; signed-in session count, their newest update)
and their order could change unseen. These compare the whole tuple.
"""

from __future__ import annotations

import datetime as dt

import pytest

from app import service
from app.models import User
from tests._service_db import T0, cat, close_db, crit, gen, new_db, out, task, vote, voter


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_empty_then_count_max_id_and_newest_time(db):
    assert service._vote_watermark(db) == (0, None, None, 0, None)
    t = task(db, cat(db, "plants"))
    a, b = out(db, t, gen(db, "g1")), out(db, t, gen(db, "g2"))
    c = crit(db)
    late = T0 + dt.timedelta(days=3)
    vote(db, a, b, c, "a", created=late)
    v2 = vote(db, a, b, c, "b", created=T0)
    v3 = vote(db, a, b, c, "tie", created=T0 + dt.timedelta(days=1))
    assert v3.id == v2.id + 1
    assert service._vote_watermark(db) == (3, v3.id, late, 0, None)


def test_signed_in_sessions_count_and_newest_update(db):
    voter(db, "anon")
    a, b = voter(db, "a"), voter(db, "b")
    assert service._vote_watermark(db) == (0, None, None, 0, None)  # nobody signed in
    u = User(hf_id="hf-a", username="a")
    db.add(u)
    db.flush()
    a.user_id = b.user_id = u.id  # two sign-ins, no vote: the count moves
    a.updated, b.updated = T0 + dt.timedelta(hours=1), T0
    db.flush()
    assert service._vote_watermark(db) == (0, None, None, 2, T0 + dt.timedelta(hours=1))
    a.user_id = None  # a sign-out: the count drops, the newest update is b's
    a.updated = T0 + dt.timedelta(hours=2)
    db.flush()
    assert service._vote_watermark(db) == (0, None, None, 1, T0)
