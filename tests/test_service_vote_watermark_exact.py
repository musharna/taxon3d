"""Exact values for `service._vote_watermark`, the key the verified board's memo is refreshed on.

Reached only through the memo, which its tests never refreshed by a vote, so which three numbers
it reads (count, newest id, newest timestamp) and their order could change unseen. These compare
the whole tuple.
"""

from __future__ import annotations

import datetime as dt

import pytest

from app import service
from tests._service_db import T0, cat, close_db, crit, gen, new_db, out, task, vote


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_empty_then_count_max_id_and_newest_time(db):
    assert service._vote_watermark(db) == (0, None, None)
    t = task(db, cat(db, "plants"))
    a, b = out(db, t, gen(db, "g1")), out(db, t, gen(db, "g2"))
    c = crit(db)
    late = T0 + dt.timedelta(days=3)
    vote(db, a, b, c, "a", created=late)
    v2 = vote(db, a, b, c, "b", created=T0)
    v3 = vote(db, a, b, c, "tie", created=T0 + dt.timedelta(days=1))
    assert v3.id == v2.id + 1
    assert service._vote_watermark(db) == (3, v3.id, late)
