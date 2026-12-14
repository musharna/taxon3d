"""Exact values for `dgen_ab.aggregate`, the totals of the cross-judge A/B report (#195). The old
test had every row carry a bucket and a verdict, so a missing verdict or bucket could be counted
anywhere; here rows lack each, and the whole dict is compared with a literal."""

from __future__ import annotations

from app.dgen_ab import aggregate


def test_aggregate_counts_each_bucket_and_rates_over_ab_only():
    rows = [
        {"bucket": "ab", "verdict": "refined"},
        {"bucket": "ab", "verdict": "refined"},
        {"bucket": "ab", "verdict": "refined"},
        {"bucket": "ab", "verdict": "baseline"},
        {"bucket": "ab", "verdict": "inconsistent"},
        {"bucket": "ab", "verdict": "inconsistent"},
        {"bucket": "ab"},  # no verdict yet: in the denominator, in no count
        {"bucket": "ab", "verdict": "other"},
        {"bucket": "repair", "verdict": "refined"},
        {"bucket": "repair"},
        {"bucket": "no-refinement", "verdict": "baseline"},
        {"bucket": "no-refinement"},
        {"bucket": "no-refinement"},
        {"verdict": "refined"},  # no bucket: counted nowhere
    ]
    assert aggregate(rows) == {
        "n_ab": 8,
        "refined": 3,
        "baseline": 1,
        "inconsistent": 2,
        "refined_rate": 3 / 8,
        "repairs": 2,
        "no_refinement": 3,
    }


def test_aggregate_with_no_ab_rows_has_no_rate():
    assert aggregate([{"bucket": "repair"}]) == {
        "n_ab": 0,
        "refined": 0,
        "baseline": 0,
        "inconsistent": 0,
        "refined_rate": None,
        "repairs": 1,
        "no_refinement": 0,
    }
    assert aggregate([]) == {
        "n_ab": 0,
        "refined": 0,
        "baseline": 0,
        "inconsistent": 0,
        "refined_rate": None,
        "repairs": 0,
        "no_refinement": 0,
    }
    # positive control: one refined A/B row is a rate of 1.0
    assert aggregate([{"bucket": "ab", "verdict": "refined"}])["refined_rate"] == 1.0
