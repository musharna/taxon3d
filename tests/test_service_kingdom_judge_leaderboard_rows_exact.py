"""Exact values for `service.kingdom_judge_leaderboard_rows`, the on-the-fly kingdom judge board.

Its tests rendered a kingdom board and looked for a row, so the kingdom's players and matches
handed to the fit with its bootstrap and priors, the skip (not stop) of a player with no game,
each key of a row, the 0.0 default and the rounding of each score, `n_games` as the count the
cache stores, and the fallbacks for an output whose generator row is gone could change unseen.
The fit is a recorder returning chosen numbers; the whole list is compared with a literal.
"""

from __future__ import annotations

import pytest
from sqlalchemy import delete

from app import service
from app.models import Generator
from tests._service_db import (
    FakeBT,
    cat,
    close_db,
    crit,
    fk_off,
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


def _seed(db):
    plants, fungi = cat(db, "plants"), cat(db, "fungi")
    tp, tf = task(db, plants), task(db, fungi)
    g1 = gen(db, "g1", "One")
    g2 = gen(db, "g2", "Two (fal)", kind="baseline", paradigm="text_native")
    g3 = gen(db, "g3", "Three")
    g4 = gen(db, "g4", "Four")
    p1, p2 = out(db, tp, g1), out(db, tp, g2, source="api:fal")
    p3 = out(db, tp, g3)
    f4, f3 = out(db, tf, g4), out(db, tf, g3)
    c = crit(db, "overall")
    judge_vote(db, p1, p3, c, "a")
    judge_vote(db, f4, f3, c, "b")  # fungi
    judge_vote(db, p1, p2, c, "a")  # across paradigms: not a match
    judge_vote(db, p3, p1, c, "tie", view="single")
    db.commit()
    return plants, fungi, (g1, g2, g3, g4)


def test_the_whole_board_and_the_fit_it_comes_from(db, monkeypatch):
    plants, _fungi, gs = _seed(db)
    assert [g.id for g in gs] == [1, 2, 3, 4]
    calls = record_bt(
        monkeypatch,
        FakeBT(
            scores={2: 1100.44, 3: 899.96},
            lower={2: 1050.06, 3: 849.94},
            upper={2: 1150.75, 3: 949.05},
            n_games={1: 0, 2: 1.0, 3: 2.0},
        ),
    )
    got = service.kingdom_judge_leaderboard_rows(db, "overall", "multi4", {plants.id})
    assert calls == [
        ([1, 2, 3], [(1, 3)], {"bootstrap": 17, "prior_frac": 0.375, "prior_floor": 0.625})
    ]
    assert got == [
        {
            "generator": "Two",
            "kind": "baseline",
            "paradigm": "text_native",
            "bt_score": 1100.4,
            "bt_lower": 1050.1,
            "bt_upper": 1150.8,
            "n_games": 1,
        },
        {
            "generator": "Three",
            "kind": "model",
            "paradigm": "image_recon",
            "bt_score": 900.0,
            "bt_lower": 849.9,
            "bt_upper": 949.0,
            "n_games": 2,
        },
    ]


def test_scores_the_fit_left_out_read_as_zero(db, monkeypatch):
    plants, _fungi, _gs = _seed(db)
    record_bt(monkeypatch, FakeBT(n_games={1: 1}))
    assert service.kingdom_judge_leaderboard_rows(db, "overall", "single", {plants.id}) == [
        {
            "generator": "One",
            "kind": "model",
            "paradigm": "image_recon",
            "bt_score": 0.0,
            "bt_lower": 0.0,
            "bt_upper": 0.0,
            "n_games": 1,
        }
    ]


def test_no_category_set_is_every_category(db, monkeypatch):
    _seed(db)
    calls = record_bt(monkeypatch, FakeBT(n_games={4: 3}))
    rows = service.kingdom_judge_leaderboard_rows(db, "overall", "multi4", None)
    assert calls[0][:2] == ([1, 2, 3, 4], [(1, 3), (3, 4)])
    assert [r["generator"] for r in rows] == ["Four"]


def test_an_unknown_criterion_is_an_empty_board(db, monkeypatch):
    plants, _fungi, _gs = _seed(db)
    calls = record_bt(monkeypatch, FakeBT(n_games={3: 1}))
    assert service.kingdom_judge_leaderboard_rows(db, "nope", "multi4", {plants.id}) == []
    assert calls == []
    assert [
        r["generator"]
        for r in service.kingdom_judge_leaderboard_rows(db, "overall", "multi4", {plants.id})
    ] == ["Three"]


def test_an_output_whose_generator_row_is_gone_is_shown_by_id(db, monkeypatch):
    plants, _fungi, _gs = _seed(db)
    lost = gen(db, "lost", "Lost")
    out(db, task(db, plants), lost)
    db.commit()
    fk_off(db)
    db.execute(delete(Generator).where(Generator.id == lost.id))
    db.commit()
    calls = record_bt(monkeypatch, FakeBT(scores={5: 5.0}, n_games={5: 1}))
    assert service.kingdom_judge_leaderboard_rows(db, "overall", "multi4", {plants.id}) == [
        {
            "generator": "5",
            "kind": "model",
            "paradigm": None,
            "bt_score": 5.0,
            "bt_lower": 0.0,
            "bt_upper": 0.0,
            "n_games": 1,
        }
    ]
    assert calls[0][0] == [1, 2, 3, 5]
