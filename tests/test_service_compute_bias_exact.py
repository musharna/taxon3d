"""Exact values for `service.compute_bias`, the position/format/trust audit behind /api/bias.

Its test read `decisive > 0`, a rate's range and two key names off a shared database, so every
count, every rate and its rounding, the bucket an unrecognised winner falls in, which side of a
cross-format win is credited, the dangling-vote skip, the gold and trust tallies and the `None`
for each rate with no denominator could change unseen. Each test compares the whole dict.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from app import config, service
from tests._service_db import cat, close_db, crit, fk_off, gen, new_db, out, task, vote, voter


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(config, "TRUST_THRESHOLD", 0.5)
    s = new_db()
    yield s
    close_db(s)


def test_the_whole_audit(db):
    t = task(db, cat(db, "plants"))
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    glb1, glb2 = out(db, t, g1), out(db, t, g2)
    ply, pdb = out(db, t, g2, asset_format="ply"), out(db, t, g1, asset_format="pdb")
    gone = out(db, t, g1)
    c = crit(db)
    vote(db, gone, glb1, c, "a")  # dangling: first, and skipped
    vote(db, glb1, gone, c, "b")  # dangling on the other side
    vote(db, glb1, glb2, c, "a")
    vote(db, glb1, glb2, c, "a")
    vote(db, glb2, glb1, c, "b")
    vote(db, glb1, ply, c, "a")  # cross: glb beats ply
    vote(db, glb2, ply, c, "a")  # cross: glb beats ply again, so the credit is not symmetric
    vote(db, glb1, ply, c, "b")  # cross: ply beats glb, as the b side
    vote(db, pdb, ply, c, "tie")  # cross, tie: no format win
    vote(db, ply, pdb, c, "bad")  # cross, bad
    vote(db, glb2, glb1, c, "weird")  # an unrecognised winner is counted as bad
    vote(db, glb1, glb2, c, "a", is_gold=True)  # gold comparisons are audited too
    voter(db, "s-a", gold_seen=4, gold_passed=3, trust=0.5)
    voter(db, "s-b", gold_seen=2, gold_passed=0, trust=0.49)
    voter(db, "s-c", gold_seen=0, gold_passed=0, trust=0.1)
    fk_off(db)
    db.execute(text("DELETE FROM model_output WHERE id = :i"), {"i": gone.id})
    db.commit()
    assert service.compute_bias(db) == {
        "n_votes": 10,
        "decisive": 7,
        "left_win_rate": 0.714,
        "tie_rate": 0.1,
        "bad_rate": 0.2,
        "cross_format_comparisons": 5,
        "format_win_rate": {"glb": 0.667, "ply": 0.333},
        "gold_checks_served": 6,
        "gold_pass_rate": 0.5,
        "sessions": 3,
        "low_trust_sessions": 2,
    }


def test_an_empty_database_has_no_rates(db):
    assert service.compute_bias(db) == {
        "n_votes": 0,
        "decisive": 0,
        "left_win_rate": None,
        "tie_rate": None,
        "bad_rate": None,
        "cross_format_comparisons": 0,
        "format_win_rate": {},
        "gold_checks_served": 0,
        "gold_pass_rate": None,
        "sessions": 0,
        "low_trust_sessions": 0,
    }


def test_only_ties_and_bad_votes_have_no_left_win_rate(db):
    t = task(db, cat(db, "plants"))
    a, b = out(db, t, gen(db, "g1")), out(db, t, gen(db, "g2"), asset_format="ply")
    c = crit(db)
    vote(db, a, b, c, "tie")
    vote(db, a, b, c, "tie")
    vote(db, b, a, c, "bad")
    voter(db, "s", gold_seen=3, gold_passed=1)
    assert service.compute_bias(db) == {
        "n_votes": 3,
        "decisive": 0,
        "left_win_rate": None,
        "tie_rate": 0.667,
        "bad_rate": 0.333,
        "cross_format_comparisons": 3,
        "format_win_rate": {},
        "gold_checks_served": 3,
        "gold_pass_rate": 0.333,
        "sessions": 1,
        "low_trust_sessions": 0,
    }
