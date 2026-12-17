"""scripts/analyse_wave.py — the 20% dominance threshold is judged on the share, not its display.

Found in the 2026-12-15 module review: `analyse` rounds `top_voter_share` to three places for the
report, and `format_report` compared THAT rounded number against the pre-registered 0.2. A voter
holding 1001 of 5001 ballots (20.02%) exceeds the threshold, rounds to 0.200, and the report printed
no warning — the one line the pre-registration exists to produce went silent on a real breach.
"""

from __future__ import annotations

import uuid

import pytest

from app.database import SessionLocal, init_db
from app.models import VoterSession
from scripts import analyse_wave

WARNING = "ABOVE the 20% pre-registered threshold"


def _cohort(db, ballots: list[int]) -> str:
    cohort = f"thr-{uuid.uuid4().hex[:12]}"
    for n in ballots:
        db.add(VoterSession(session_id=uuid.uuid4().hex, cohort=cohort, n_votes=n))
    db.flush()
    return cohort


@pytest.mark.parametrize(
    "ballots",
    [
        [1001, 1000, 1000, 1000, 1000],  # 1001 / 5001 = 0.20016
        [81, 81, 81, 81, 80],  # 81 / 404 = 0.20050 — the case Hypothesis shrank to
    ],
)
def test_a_share_just_over_20_percent_is_flagged_although_it_rounds_to_0_200(ballots):
    """Over the line, and 0.200 once rounded for display."""
    init_db()
    with SessionLocal() as db:
        r = analyse_wave.analyse(db, _cohort(db, ballots))
        assert r["top_voter_share"] == 0.2, "precondition: the displayed share rounds to 0.200"
        assert r["top_voter_above_threshold"] is True
        assert WARNING in analyse_wave.format_report(r)
        db.rollback()


def test_a_share_of_exactly_20_percent_is_not_flagged():
    """Positive control at the boundary: 'exceeds 20%' is strict, so 1 in 5 is not a breach."""
    init_db()
    with SessionLocal() as db:
        r = analyse_wave.analyse(db, _cohort(db, [10, 10, 10, 10, 10]))
        assert r["top_voter_share"] == 0.2
        assert r["top_voter_above_threshold"] is False
        assert WARNING not in analyse_wave.format_report(r)
        db.rollback()


def test_a_share_clearly_over_the_threshold_is_still_flagged():
    """Positive control: the ordinary breach the existing dominance test covers still warns."""
    init_db()
    with SessionLocal() as db:
        r = analyse_wave.analyse(db, _cohort(db, [150, 10, 10]))
        assert r["top_voter_above_threshold"] is True
        assert WARNING in analyse_wave.format_report(r)
        db.rollback()


def test_an_empty_cohort_is_not_flagged():
    init_db()
    with SessionLocal() as db:
        r = analyse_wave.analyse(db, f"absent-{uuid.uuid4().hex[:8]}")
        assert r["top_voter_share"] == 0.0
        assert r["top_voter_above_threshold"] is False
        assert WARNING not in analyse_wave.format_report(r)
        db.rollback()
