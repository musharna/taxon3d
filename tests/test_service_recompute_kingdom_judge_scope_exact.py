"""Exact values for `service.recompute_kingdom_judge_scope`, which caches one kingdom judge board.

No test read the rows it writes beside the ones it must leave: its tests rendered a kingdom
board, so the kingdom's own players and matches handed to the fit, the bootstrap and priors, the
delete (this kingdom, criterion and view only), the skip of a player with no whole game, the
BT_BASE default, the commit (off by default) and the returned counts could change unseen. The fit
is a recorder returning chosen numbers; every cached row is compared whole.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import service
from app.models import KingdomJudgeRating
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
            r.kingdom,
            r.criterion_id,
            r.view_condition,
            r.bt_score,
            r.bt_lower,
            r.bt_upper,
            r.n_games,
        )
        for r in db.execute(
            select(KingdomJudgeRating).order_by(
                KingdomJudgeRating.kingdom,
                KingdomJudgeRating.criterion_id,
                KingdomJudgeRating.view_condition,
                KingdomJudgeRating.generator_id,
            )
        ).scalars()
    ]


def _seed(db):
    plants, fungi = cat(db, "plants"), cat(db, "fungi")
    tp, tf = task(db, plants), task(db, fungi)
    g1, g2, g3, g4, g5 = (gen(db, f"g{i}") for i in range(1, 6))
    p1, p2, p3 = out(db, tp, g1), out(db, tp, g2), out(db, tp, g3)
    out(db, tp, g4)
    f1, f5 = out(db, tf, g1), out(db, tf, g5)
    c, other = crit(db, "overall"), crit(db, "shape")
    judge_vote(db, p1, p2, c, "a")
    judge_vote(db, p3, p2, c, "b")
    judge_vote(db, f5, f1, c, "a")  # fungi: not this kingdom's
    judge_vote(db, p1, p3, c, "a", view="single")
    kept = [
        KingdomJudgeRating(
            generator_id=g1.id,
            kingdom="fungi",
            criterion_id=c.id,
            view_condition="multi4",
            bt_score=11,
        ),
        KingdomJudgeRating(
            generator_id=g1.id,
            kingdom="plants",
            criterion_id=other.id,
            view_condition="multi4",
            bt_score=12,
        ),
        KingdomJudgeRating(
            generator_id=g1.id,
            kingdom="plants",
            criterion_id=c.id,
            view_condition="single",
            bt_score=13,
        ),
    ]
    stale = KingdomJudgeRating(
        generator_id=g5.id,
        kingdom="plants",
        criterion_id=c.id,
        view_condition="multi4",
        bt_score=99,
    )
    db.add_all(kept + [stale])
    db.commit()
    return c, other, plants


_FIT = FakeBT(
    scores={1: 1100.5, 3: 950.25},
    lower={1: 1050.0, 3: 900.0},
    upper={1: 1150.0, 2: 1001.0, 3: 1000.0},
    n_games={1: 2.0, 2: 1.0, 3: 0.5},
)


def test_caches_the_kingdoms_players_with_a_whole_game(db, monkeypatch):
    c, other, plants = _seed(db)
    calls = record_bt(monkeypatch, _FIT)
    got = service.recompute_kingdom_judge_scope(db, c, "plants", "multi4", {plants.id}, commit=True)
    assert got == {"matches": 2, "players": 2}
    assert calls == [
        (
            [1, 2, 3, 4],
            [(1, 2), (2, 3)],
            {"bootstrap": 17, "prior_frac": 0.375, "prior_floor": 0.625},
        )
    ]
    db.rollback()
    assert _rows(db) == [
        (1, "fungi", c.id, "multi4", 11.0, 1000.0, 1000.0, 0),
        (1, "plants", c.id, "multi4", 1100.5, 1050.0, 1150.0, 2),
        (2, "plants", c.id, "multi4", 1000.0, 1000.0, 1001.0, 1),
        (1, "plants", c.id, "single", 13.0, 1000.0, 1000.0, 0),
        (1, "plants", other.id, "multi4", 12.0, 1000.0, 1000.0, 0),
    ]


def test_does_not_commit_unless_asked(db, monkeypatch):
    c, _other, plants = _seed(db)
    before = _rows(db)
    record_bt(monkeypatch, _FIT)
    assert service.recompute_kingdom_judge_scope(db, c, "plants", "multi4", {plants.id}) == {
        "matches": 2,
        "players": 2,
    }
    assert len(_rows(db)) == 5
    db.rollback()
    assert _rows(db) == before


def test_a_player_without_a_game_is_passed_over_not_the_end_of_the_list(db, monkeypatch):
    c, _other, plants = _seed(db)
    record_bt(monkeypatch, FakeBT(scores={4: 1234.5}, n_games={1: 0.0, 4: 3.0}))
    assert service.recompute_kingdom_judge_scope(
        db, c, "plants", "multi4", {plants.id}, commit=True
    ) == {"matches": 2, "players": 1}
    assert [r for r in _rows(db) if r[1] == "plants" and r[3] == "multi4" and r[2] == c.id] == [
        (4, "plants", c.id, "multi4", 1234.5, 1000.0, 1000.0, 3)
    ]
