"""Exact values for `service.trait_leaderboard`, the generator-level Mode-C accuracy board.

No test compared its rows whole, so which scores are left out (no accuracy, a deleted output, a
Mode-A-excluded generator, a gold output), the mean and its rounding, the name lookup and its
fallback, and the sort could change unseen. Each test compares the whole returned list on a
private in-memory database, with the name and exclusion lookups as recorders.
"""

from __future__ import annotations

import pytest

from app import service
from app.models import TraitScore
from tests._service_db import cat, close_db, fk_off, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _score(db, output_id, acc):
    db.add(TraitScore(output_id=output_id, botanical_accuracy=acc, n_scored=1, n_total=1))
    db.flush()


def _seed(db):
    t = task(db, cat(db, "plants"))
    g1, g2, g3 = gen(db, "g1"), gen(db, "g2"), gen(db, "g3")
    a1, a2, gold = out(db, t, g1), out(db, t, g1), out(db, t, g1, is_gold=True)
    b1, b2 = out(db, t, g2), out(db, t, g2)
    c1 = out(db, t, g3)
    _score(db, a1.id, 0.5)
    _score(db, a2.id, 0.25)
    _score(db, gold.id, 1.0)
    _score(db, b1.id, 5 / 6)
    _score(db, b2.id, None)
    _score(db, c1.id, 1.0)
    db.commit()
    return g1.id, g2.id, g3.id


def _stubs(monkeypatch, names, excluded):
    calls = []
    monkeypatch.setattr(
        service, "generator_display_names", lambda d: calls.append("names") or dict(names)
    )
    monkeypatch.setattr(
        service, "mode_a_excluded_generator_ids", lambda d: calls.append("excl") or set(excluded)
    )
    return calls


def test_the_whole_board(db, monkeypatch):
    g1, g2, g3 = _seed(db)
    calls = _stubs(monkeypatch, {g1: "Alpha", g3: "Gamma"}, {g3})
    assert service.trait_leaderboard(db) == [
        {"generator": str(g2), "botanical_accuracy": 0.833, "n_outputs": 1},
        {"generator": "Alpha", "botanical_accuracy": 0.375, "n_outputs": 2},
    ]
    assert calls == ["names", "excl"]


def test_an_unexcluded_generator_ranks_by_its_mean(db, monkeypatch):
    g1, g2, g3 = _seed(db)
    _stubs(monkeypatch, {g1: "Alpha", g2: "Beta", g3: "Gamma"}, set())
    assert service.trait_leaderboard(db) == [
        {"generator": "Gamma", "botanical_accuracy": 1.0, "n_outputs": 1},
        {"generator": "Beta", "botanical_accuracy": 0.833, "n_outputs": 1},
        {"generator": "Alpha", "botanical_accuracy": 0.375, "n_outputs": 2},
    ]


def test_a_score_whose_output_is_gone_is_skipped(db, monkeypatch):
    g1, g2, g3 = _seed(db)
    fk_off(db)
    _score(db, 9999, 0.9)
    db.commit()
    _stubs(monkeypatch, {}, {g2, g3})
    assert service.trait_leaderboard(db) == [
        {"generator": str(g1), "botanical_accuracy": 0.375, "n_outputs": 2}
    ]


def test_real_lookups(db):
    g1, g2, g3 = _seed(db)
    assert service.trait_leaderboard(db) == [
        {"generator": "G3", "botanical_accuracy": 1.0, "n_outputs": 1},
        {"generator": "G2", "botanical_accuracy": 0.833, "n_outputs": 1},
        {"generator": "G1", "botanical_accuracy": 0.375, "n_outputs": 2},
    ]


def test_no_scores_is_empty(db):
    assert service.trait_leaderboard(db) == []
