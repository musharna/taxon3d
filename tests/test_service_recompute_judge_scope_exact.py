"""Exact values for `service.recompute_judge_scope`, which refits and caches one VLM-judge board.

Its tests read a score or two off the cached board after a real fit, so which rows the refit
deletes first (only this criterion, view and the global scope), the players handed to the fit
(the non-gold roster united with everyone in a match), the bootstrap and prior settings, the
BT_BASE default for a player the fit returns nothing for, the int of `n_games`, the judge model
stamped on each row, the commit and the returned counts could change unseen. The fit is a
recorder returning chosen numbers; every cached row is compared whole.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import service
from app.models import JudgeRating
from tests._service_db import (
    FakeBT,
    cat,
    close_db,
    crit,
    gen,
    judge_vote,
    new_db,
    out,
    record_bt,
    task,
)
from tests._service_judge_fixtures import plain_config


@pytest.fixture
def db(monkeypatch):
    plain_config(monkeypatch)
    session = new_db()
    yield session
    close_db(session)


def _rows(db):
    return [
        (
            r.generator_id,
            r.criterion_id,
            r.view_condition,
            r.category_id,
            r.bt_score,
            r.bt_lower,
            r.bt_upper,
            r.n_games,
            r.judge_model,
        )
        for r in db.execute(
            select(JudgeRating).order_by(
                JudgeRating.criterion_id,
                JudgeRating.view_condition,
                JudgeRating.generator_id,
                JudgeRating.id,
            )
        ).scalars()
    ]


def _seed(db):
    plants = cat(db, "plants")
    t = task(db, plants)
    g1, g2, g3, g4, gold_only, gone = (
        gen(db, "g1"),
        gen(db, "g2"),
        gen(db, "g3"),
        gen(db, "g4"),
        gen(db, "gold"),
        gen(db, "gone"),
    )
    o1, o2, o3 = out(db, t, g1), out(db, t, g2), out(db, t, g3)
    out(db, t, g4)
    og = out(db, t, gold_only, is_gold=True)
    out(db, t, gone, is_gold=True)
    c, other = crit(db, "overall"), crit(db, "shape")
    judge_vote(db, o1, o2, c, "a", model="m1")
    judge_vote(db, o3, og, c, "b", model="m2")
    judge_vote(db, o1, o3, c, "tie", model="m2")
    judge_vote(db, o1, o2, other, "a", model="m1")
    keep = [
        JudgeRating(generator_id=g1.id, criterion_id=other.id, view_condition="multi4", bt_score=7),
        JudgeRating(generator_id=g1.id, criterion_id=c.id, view_condition="single", bt_score=8),
        JudgeRating(
            generator_id=g1.id,
            criterion_id=c.id,
            view_condition="multi4",
            category_id=plants.id,
            bt_score=9,
        ),
    ]
    stale = JudgeRating(
        generator_id=gone.id, criterion_id=c.id, view_condition="multi4", bt_score=18029
    )
    db.add_all(keep + [stale])
    db.commit()
    return dict(c=c, other=other, plants=plants, g=(g1, g2, g3, g4, gold_only, gone))


_FIT = FakeBT(
    scores={1: 1100.5, 2: 900.25, 3: 1000.75, 5: 1200.0},
    lower={1: 1050.0, 2: 850.0, 3: 950.0, 5: 1150.0},
    upper={1: 1150.0, 2: 950.0, 3: 1050.0, 5: 1250.0},
    n_games={1: 3.0, 2: 1.0, 3: 4.0, 5: 1.0},
)


def test_refits_one_board_and_caches_every_player_whole(db, monkeypatch):
    w = _seed(db)
    c, other, plants = w["c"], w["other"], w["plants"]
    g1, g2, g3, g4, gold, gone = (g.id for g in w["g"])
    assert (g1, g2, g3, g4, gold, gone) == (1, 2, 3, 4, 5, 6)
    calls = record_bt(monkeypatch, _FIT)
    assert service.recompute_judge_scope(db, c, "multi4") == {"matches": 4, "players": 5}
    assert calls == [
        (
            [1, 2, 3, 4, 5],
            [(1, 2), (5, 3), (1, 3), (3, 1)],
            {"bootstrap": 17, "prior_frac": 0.375, "prior_floor": 0.625},
        )
    ]
    db.rollback()  # the commit made it durable
    assert _rows(db) == [
        (1, c.id, "multi4", plants.id, 9.0, 1000.0, 1000.0, 0, ""),
        (1, c.id, "multi4", None, 1100.5, 1050.0, 1150.0, 3, "m2"),
        (2, c.id, "multi4", None, 900.25, 850.0, 950.0, 1, "m2"),
        (3, c.id, "multi4", None, 1000.75, 950.0, 1050.0, 4, "m2"),
        (4, c.id, "multi4", None, 1000.0, 1000.0, 1000.0, 0, "m2"),
        (5, c.id, "multi4", None, 1200.0, 1150.0, 1250.0, 1, "m2"),
        (1, c.id, "single", None, 8.0, 1000.0, 1000.0, 0, ""),
        (1, other.id, "multi4", None, 7.0, 1000.0, 1000.0, 0, ""),
    ]
    assert all(type(r[7]) is int for r in _rows(db))


def test_an_existing_row_is_replaced_not_duplicated(db, monkeypatch):
    w = _seed(db)
    c = w["c"]
    record_bt(monkeypatch, _FIT)
    service.recompute_judge_scope(db, c, "multi4")
    record_bt(monkeypatch, FakeBT(scores={1: 1.0}, n_games={1: 2.0}))
    assert service.recompute_judge_scope(db, c, "multi4") == {"matches": 4, "players": 5}
    scoped = [r for r in _rows(db) if r[2] == "multi4" and r[3] is None and r[1] == c.id]
    assert scoped == [
        (1, c.id, "multi4", None, 1.0, 1000.0, 1000.0, 2, "m2"),
        (2, c.id, "multi4", None, 1000.0, 1000.0, 1000.0, 0, "m2"),
        (3, c.id, "multi4", None, 1000.0, 1000.0, 1000.0, 0, "m2"),
        (4, c.id, "multi4", None, 1000.0, 1000.0, 1000.0, 0, "m2"),
        (5, c.id, "multi4", None, 1000.0, 1000.0, 1000.0, 0, "m2"),
    ]


def test_commit_false_leaves_the_transaction_open(db, monkeypatch):
    w = _seed(db)
    c = w["c"]
    before = _rows(db)
    record_bt(monkeypatch, _FIT)
    assert service.recompute_judge_scope(db, c, "multi4", commit=False) == {
        "matches": 4,
        "players": 5,
    }
    assert len(_rows(db)) == 8
    db.rollback()
    assert _rows(db) == before
    # The same call with the default commits.
    service.recompute_judge_scope(db, c, "multi4")
    db.rollback()
    assert len(_rows(db)) == 8
