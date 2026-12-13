"""Exact values for `service.apply_vote`, the per-vote bookkeeping: comparison counts and online Elo.

Its tests went through the voting API and read that Elo moved, so the score each winner maps to,
the K factor, which generator's rating is updated in which direction, the `n_games` and
`n_comparisons` counts, and the early return for a 'bad' vote could change unseen. Here
`ranking.elo_update` is a recorder beside a run of the real one, and every count is read back.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import config, ranking, service
from app.models import Rating
from tests._service_db import cat, close_db, crit, gen, new_db, out, task, vote


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _setup(db):
    t = task(db, cat(db, "plants"))
    ga, gb = gen(db, "ga"), gen(db, "gb")
    oa, ob = out(db, t, ga, n_comparisons=3), out(db, t, gb, n_comparisons=7)
    c = crit(db, "shape")
    return ga, gb, oa, ob, c


def _ratings(db):
    return [
        (r.generator_id, r.criterion_id, r.category_id, r.elo, r.n_games)
        for r in db.execute(select(Rating).order_by(Rating.id)).scalars()
    ]


@pytest.mark.parametrize("winner,score_a", [("a", 1.0), ("b", 0.0), ("tie", 0.5)])
def test_each_winner_feeds_elo_its_score_with_the_configured_k(db, monkeypatch, winner, score_a):
    ga, gb, oa, ob, c = _setup(db)
    db.add_all(
        [
            Rating(generator_id=ga.id, criterion_id=c.id, elo=1100.0, n_games=4),
            Rating(generator_id=gb.id, criterion_id=c.id, elo=900.0, n_games=9),
        ]
    )
    db.flush()
    monkeypatch.setattr(config, "ELO_K", 12.0)
    calls = []

    def fake_elo(ra, rb, s, *, k):
        calls.append((ra, rb, s, k))
        return 1111.0, 888.0

    monkeypatch.setattr(ranking, "elo_update", fake_elo)
    service.apply_vote(db, vote(db, oa, ob, c, winner))
    assert calls == [(1100.0, 900.0, score_a, 12.0)]
    assert _ratings(db) == [(ga.id, c.id, None, 1111.0, 5), (gb.id, c.id, None, 888.0, 10)]
    assert (oa.n_comparisons, ob.n_comparisons) == (4, 8)


def test_the_real_elo_update_on_fresh_ratings(db, monkeypatch):
    ga, gb, oa, ob, c = _setup(db)
    monkeypatch.setattr(config, "ELO_K", 32.0)
    service.apply_vote(db, vote(db, oa, ob, c, "b"))
    assert _ratings(db) == [(ga.id, c.id, None, 984.0, 1), (gb.id, c.id, None, 1016.0, 1)]


def test_a_bad_vote_counts_the_comparison_and_moves_no_rating(db, monkeypatch):
    ga, gb, oa, ob, c = _setup(db)
    monkeypatch.setattr(
        ranking, "elo_update", lambda *a, **k: pytest.fail("Elo updated for a bad vote")
    )
    service.apply_vote(db, vote(db, oa, ob, c, "bad"))
    assert (oa.n_comparisons, ob.n_comparisons) == (4, 8)
    assert _ratings(db) == []
