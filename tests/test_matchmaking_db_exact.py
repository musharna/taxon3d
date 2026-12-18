"""`app.matchmaking`'s SQL paths on a private in-memory database (tests/_service_db.py).

The shared suite database holds every other module's tasks and votes, so counts and "which
task" answers are only exact on a private one: `pick_task`'s active / category / kingdom
scoping and `total_votes`.
"""

from __future__ import annotations

import pytest

from app import matchmaking
from tests._service_db import cat, close_db, crit, gen, new_db, out, task, vote


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _pairable(db, category, *, active=True):
    t = task(db, category, active=active)
    out(db, t, gen(db, f"a{t.id}"))
    out(db, t, gen(db, f"b{t.id}"))
    return t


def test_pick_task_scopes_to_active_tasks_in_the_category(db):
    c1, c2 = cat(db, "plants"), cat(db, "animals")
    t1 = _pairable(db, c1)
    _pairable(db, c1, active=False)
    t2 = _pairable(db, c2)
    for _ in range(20):
        assert matchmaking.pick_task(db) in (t1, t2)
        assert matchmaking.pick_task(db, category_id=c1.id) is t1
        assert matchmaking.pick_task(db, category_id=c2.id) is t2


def test_pick_task_category_ids_takes_precedence_over_category_id(db):
    c1, c2 = cat(db, "plants"), cat(db, "animals")
    _pairable(db, c1)
    t2 = _pairable(db, c2)
    for _ in range(10):
        assert matchmaking.pick_task(db, category_id=c1.id, category_ids={c2.id}) is t2


def test_pick_task_empty_category_ids_is_no_task_not_every_task(db):
    _pairable(db, cat(db, "plants"))
    assert matchmaking.pick_task(db) is not None  # positive control
    assert matchmaking.pick_task(db, category_ids=set()) is None


def test_pick_task_none_when_no_task_is_pairable(db):
    c = cat(db, "plants")
    t = task(db, c)
    g = gen(db, "solo")
    out(db, t, g)
    out(db, t, g)  # two outputs, one model: not a pair
    assert matchmaking.pick_task(db) is None


def test_pick_task_skips_a_task_whose_only_pair_the_session_voted(db):
    c = cat(db, "plants")
    t1, t2 = _pairable(db, c), _pairable(db, c)
    a, b = matchmaking._real_outputs(t1)
    for _ in range(20):
        assert matchmaking.pick_task(db, voted_pairs={frozenset((a.id, b.id))}) is t2


def test_total_votes_counts_every_vote_row(db):
    c = cat(db, "plants")
    t = _pairable(db, c)
    a, b = matchmaking._real_outputs(t)
    k = crit(db)
    assert matchmaking.total_votes(db) == 0
    vote(db, a, b, k, "a", session="s1")
    vote(db, a, b, k, "b", session="s2")
    vote(db, a, b, k, "tie", session="s3", is_gold=True)
    assert matchmaking.total_votes(db) == 3
