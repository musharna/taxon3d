"""Exact values for `service.resolve_kballot`, which turns one K-wise ballot into pairwise votes.

Its tests counted relations through the API, so every field of the comparisons and votes it
writes (task, criterion, session, ballot id, which side the best output takes, the winner) and
the vote handed to `apply_vote` could change unseen. These read back every row whole.
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy import select

from app import service
from app.models import Comparison, KBallot, Vote
from tests._service_db import cat, close_db, crit, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _ballot(db):
    t = task(db, cat(db, "plants"))
    outs = [out(db, t, gen(db, f"g{i}")) for i in range(4)]
    c = crit(db, "shape")
    b = KBallot(
        task_id=t.id,
        criterion_id=c.id,
        session_id="voter-1",
        output_ids_json=json.dumps([o.id for o in outs]),
    )
    db.add(b)
    db.flush()
    return t, outs, c, b


def _record_apply(monkeypatch):
    seen = []
    monkeypatch.setattr(service, "apply_vote", lambda db, v: seen.append(v))
    return seen


def test_best_beats_every_other_output_once(db, monkeypatch):
    t, outs, c, b = _ballot(db)
    seen = _record_apply(monkeypatch)
    best = outs[2]
    n = service.resolve_kballot(db, b, best.id, "sess-9")
    assert n == 3
    assert (b.best_output_id, b.resolved) == (best.id, True)
    comps = db.execute(select(Comparison).order_by(Comparison.id)).scalars().all()
    assert [
        (x.task_id, x.output_a_id, x.output_b_id, x.criterion_id, x.session_id, x.ballot_id)
        for x in comps
    ] == [(t.id, best.id, o.id, c.id, "sess-9", b.id) for o in (outs[0], outs[1], outs[3])]
    votes = db.execute(select(Vote).order_by(Vote.id)).scalars().all()
    assert [(v.comparison_id, v.winner, v.session_id) for v in votes] == [
        (x.id, "a", "sess-9") for x in comps
    ]
    assert seen == votes


def test_all_bad_resolves_with_no_relation(db, monkeypatch):
    t, outs, c, b = _ballot(db)
    seen = _record_apply(monkeypatch)
    assert service.resolve_kballot(db, b, None, "sess-9") == 0
    assert (b.best_output_id, b.resolved) == (None, True)
    assert db.execute(select(Comparison)).scalars().all() == []
    assert seen == []


def test_the_real_apply_vote_counts_each_relation(db):
    t, outs, c, b = _ballot(db)
    assert service.resolve_kballot(db, b, outs[0].id, "s") == 3
    assert [o.n_comparisons for o in outs] == [3, 1, 1, 1]
