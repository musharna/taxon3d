"""Exact values for `service.cached_kingdom_judge_leaderboard_rows`, the cached kingdom judge board.

Its tests asked whether a cached board came back at all, so which rows it reads (kingdom,
criterion, view), the display name (the deduplicated label, not the raw name), each key of a row,
the rounding, the skip of a row whose generator is gone, and the two `None` cache misses could
change unseen. Each test compares the whole list, or the miss beside a hit.
"""

from __future__ import annotations

import pytest
from sqlalchemy import delete

from app import service
from app.models import Generator, KingdomJudgeRating
from tests._service_db import cat, close_db, crit, fk_off, gen, new_db, out, task
from tests._service_judge_fixtures import plain_config


@pytest.fixture
def db(monkeypatch):
    plain_config(monkeypatch)
    session = new_db()
    yield session
    close_db(session)


def _kjr(db, g, c, *, kingdom="plants", view="multi4", s=1000.0, lo=1000.0, hi=1000.0, n=0):
    db.add(
        KingdomJudgeRating(
            generator_id=g.id,
            kingdom=kingdom,
            criterion_id=c.id,
            view_condition=view,
            bt_score=s,
            bt_lower=lo,
            bt_upper=hi,
            n_games=n,
        )
    )
    db.flush()


def _seed(db):
    t = task(db, cat(db, "plants"))
    alpha = gen(db, "alpha", "Alpha", kind="baseline")
    gamma = gen(db, "gamma", "Gamma (fal)", paradigm="text_native")
    out(db, t, gamma, source="api:fal")
    c, other = crit(db, "overall"), crit(db, "shape")
    _kjr(db, gamma, c, s=1100.44, lo=1050.06, hi=1150.75, n=7)
    _kjr(db, alpha, c, s=999.96, lo=949.94, hi=1049.05, n=3)
    _kjr(db, alpha, c, kingdom="fungi", s=1.0)
    _kjr(db, alpha, other, s=2.0)
    _kjr(db, alpha, c, view="single", s=3.0)
    db.commit()
    return c, alpha, gamma


def test_the_whole_cached_board(db):
    _seed(db)
    assert service.cached_kingdom_judge_leaderboard_rows(db, "overall", "multi4", "plants") == [
        {
            "generator": "Gamma",
            "kind": "model",
            "paradigm": "text_native",
            "bt_score": 1100.4,
            "bt_lower": 1050.1,
            "bt_upper": 1150.8,
            "n_games": 7,
        },
        {
            "generator": "Alpha",
            "kind": "baseline",
            "paradigm": "image_recon",
            "bt_score": 1000.0,
            "bt_lower": 949.9,
            "bt_upper": 1049.0,
            "n_games": 3,
        },
    ]
    assert service.cached_kingdom_judge_leaderboard_rows(db, "overall", "single", "plants") == [
        {
            "generator": "Alpha",
            "kind": "baseline",
            "paradigm": "image_recon",
            "bt_score": 3.0,
            "bt_lower": 1000.0,
            "bt_upper": 1000.0,
            "n_games": 0,
        }
    ]


def test_an_unknown_criterion_or_an_empty_scope_is_a_miss(db):
    _seed(db)
    assert service.cached_kingdom_judge_leaderboard_rows(db, "nope", "multi4", "plants") is None
    assert service.cached_kingdom_judge_leaderboard_rows(db, "overall", "multi4", "animals") is None
    assert service.cached_kingdom_judge_leaderboard_rows(db, "shape", "single", "plants") is None
    assert [
        r["bt_score"]
        for r in service.cached_kingdom_judge_leaderboard_rows(db, "shape", "multi4", "plants")
    ] == [2.0]


def test_a_row_whose_generator_is_gone_is_skipped(db):
    c, alpha, gamma = _seed(db)
    fk_off(db)
    db.execute(delete(Generator).where(Generator.id == gamma.id))
    db.commit()
    assert service.cached_kingdom_judge_leaderboard_rows(db, "overall", "multi4", "plants") == [
        {
            "generator": "Alpha",
            "kind": "baseline",
            "paradigm": "image_recon",
            "bt_score": 1000.0,
            "bt_lower": 949.9,
            "bt_upper": 1049.0,
            "n_games": 3,
        }
    ]
