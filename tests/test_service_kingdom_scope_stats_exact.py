"""Exact values for `service.kingdom_scope_stats`, the counts on the kingdom scope bar.

No test compared its whole result, so the active-task filter, the kingdom's category filter on
tasks and on votes, the global vote count it borrows from `matchmaking`, which timestamp is the
latest and the `None` it returns on failure could change unseen. Each test compares the whole
dict on a private in-memory database, with `_relative_time` a recorder.
"""

from __future__ import annotations

import datetime as dt

import pytest

from app import kingdoms, matchmaking, service
from tests._service_db import T0, cat, close_db, crit, gen, new_db, out, task, vote


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


@pytest.fixture
def rel(monkeypatch):
    seen = []
    monkeypatch.setattr(service, "_relative_time", lambda v: seen.append(v) or f"rel:{v}")
    return seen


def _seed(db):
    c = crit(db)
    plants, synth, fungi = cat(db, "plants"), cat(db, "synthetic-plants"), cat(db, "fungi")
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    tp, ts = task(db, plants), task(db, synth)
    task(db, plants, active=False)
    tf1 = task(db, fungi)
    task(db, fungi)
    task(db, fungi, active=False)
    p_late = T0 + dt.timedelta(hours=5)
    vote(db, out(db, tp, g1), out(db, tp, g2), c, "a", created=T0)
    vote(db, out(db, ts, g1), out(db, ts, g2), c, "b", created=p_late)
    vote(db, out(db, tf1, g1), out(db, tf1, g2), c, "a", created=T0 + dt.timedelta(hours=9))
    db.commit()
    return p_late


def test_a_kingdom_counts_its_own_categories(db, rel):
    p_late = _seed(db)
    assert service.kingdom_scope_stats(db, "plants") == {
        "tasks": 2,
        "votes": 2,
        "updated": f"rel:{p_late}",
    }
    assert rel == [p_late]
    assert service.kingdom_scope_stats(db, "fungi") == {
        "tasks": 2,
        "votes": 1,
        "updated": f"rel:{T0 + dt.timedelta(hours=9)}",
    }
    assert service.kingdom_scope_stats(db, "animals") == {
        "tasks": 0,
        "votes": 0,
        "updated": "rel:None",
    }


def test_all_counts_every_active_task_and_the_global_votes(db, rel, monkeypatch):
    _seed(db)
    asked = []
    monkeypatch.setattr(matchmaking, "total_votes", lambda d: asked.append(d) or 41)
    assert service.kingdom_scope_stats(db, "all") == {
        "tasks": 4,
        "votes": 41,
        "updated": f"rel:{T0 + dt.timedelta(hours=9)}",
    }
    assert asked == [db]
    # An unknown kingdom is read as all.
    assert service.kingdom_scope_stats(db, "protists")["tasks"] == 4


def test_real_total_votes_and_an_empty_database(db, rel):
    assert service.kingdom_scope_stats(db, "all") == {"tasks": 0, "votes": 0, "updated": "rel:None"}
    _seed(db)
    assert service.kingdom_scope_stats(db, "all")["votes"] == 3


def test_a_failure_is_none_beside_a_success(db, rel, monkeypatch):
    _seed(db)
    real = kingdoms.category_ids_for_kingdom

    def boom(d, k):
        if k == "fungi":
            raise RuntimeError("db gone")
        return real(d, k)

    monkeypatch.setattr(kingdoms, "category_ids_for_kingdom", boom)
    assert service.kingdom_scope_stats(db, "fungi") is None
    assert service.kingdom_scope_stats(db, "plants")["votes"] == 2
