"""`difficulty._row_stats`, pinned to exact values (nightly mutation survivor, #195).

The scorecard tests reach `pct_complete` only with one 'complete' row out of two, where
counting the complete rows and counting the others both give 0.5. Here one of three is
complete, and every field of the returned dict is compared.
"""

from __future__ import annotations

from app.difficulty import _row_stats


def _acc(**over):
    a = {
        "n_outputs": 0,
        "n_scored": 0,
        "chamfer": [],
        "fscore": [],
        "structural": [],
        "verdicts": [],
        "completeness": [],
        "complete_cats": [],
    }
    a.update(over)
    return a


def test_every_field_from_a_populated_accumulator():
    stats = _row_stats(
        _acc(
            n_outputs=5,
            n_scored=4,
            chamfer=[0.25, 0.75],
            fscore=[0.5, 1.0, 0.0],
            structural=[0.5],
            verdicts=["PASS", "FAIL", "PASS", "UNSURE"],
            completeness=[1.0, 0.5],
            complete_cats=["complete", "partial", "fragment"],
        )
    )
    assert stats == {
        "n_outputs": 5,
        "n_scored": 4,
        "mean_chamfer": 0.5,
        "mean_fscore": 0.5,
        "mean_structural": 0.5,
        "species_pass_rate": 0.5,
        "completeness_n": 3,
        "mean_completeness": 0.75,
        "pct_complete": 1 / 3,
    }


def test_an_empty_accumulator_gives_none_never_zero():
    assert _row_stats(_acc(n_outputs=2)) == {
        "n_outputs": 2,
        "n_scored": 0,
        "mean_chamfer": None,
        "mean_fscore": None,
        "mean_structural": None,
        "species_pass_rate": None,
        "completeness_n": 0,
        "mean_completeness": None,
        "pct_complete": None,
    }


def test_rates_at_their_extremes():
    all_in = _row_stats(_acc(verdicts=["PASS", "PASS"], complete_cats=["complete"]))
    none_in = _row_stats(_acc(verdicts=["FAIL", "pass"], complete_cats=["partial", "Complete"]))
    assert (all_in["species_pass_rate"], all_in["pct_complete"]) == (1.0, 1.0)
    assert (none_in["species_pass_rate"], none_in["pct_complete"]) == (0.0, 0.0)
