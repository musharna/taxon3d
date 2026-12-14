"""app.spotlight.derive_flags, pinned to the exact flag list at and around every edge (#195).

The older tests in test_spotlight_flags.py asked whether a flag kind was in the list, on
values well inside or well outside each threshold, so a mutmut run found 12 of the
function's 54 mutants alive: whether an ok row with no chamfer is unscored, the band's edges
(`>` against `>=`, `<=` against `<`), a band with one side missing, the two thresholds at
exactly 0.5 and the text of the "scored" fallback could change unseen. Every assertion here
compares the whole list.
"""

from __future__ import annotations

from app.models import Metric
from app.spotlight import COVERAGE_MIN, FSCORE_MIN, derive_flags

UNSCORED = [("unscored", "no objective score")]
SCORED = [("ok", "scored")]
WITHIN = ("ok", "within natural variation")
OUTSIDE = ("shape", "outside natural variation")
COVERAGE = ("coverage", "missing geometry")
SURFACE = ("surface", "low F-score@τ")


def _m(status="ok", chamfer=0.12, lo=0.10, hi=0.14, coverage=0.9, fscore=0.9):
    return Metric(
        output_id=1,
        status=status,
        chamfer=chamfer,
        gt_band_lo=lo,
        gt_band_hi=hi,
        coverage=coverage,
        fscore=fscore,
    )


def test_the_thresholds_are_one_half():
    assert (COVERAGE_MIN, FSCORE_MIN) == (0.5, 0.5)


def test_no_metric_an_unscored_status_or_no_chamfer_is_unscored():
    assert derive_flags(None) == UNSCORED
    assert derive_flags(_m(status="error")) == UNSCORED
    assert derive_flags(_m(status="skipped")) == UNSCORED
    assert derive_flags(_m(chamfer=None)) == UNSCORED
    # every other field bad does not matter once the row is unscored
    assert derive_flags(_m(status="error", chamfer=9.0, coverage=0.0, fscore=0.0)) == UNSCORED
    # positive control: the same row with status ok is scored
    assert derive_flags(_m()) == [WITHIN]


def test_the_band_includes_both_edges():
    assert derive_flags(_m(chamfer=0.10)) == [WITHIN]
    assert derive_flags(_m(chamfer=0.14)) == [WITHIN]
    assert derive_flags(_m(chamfer=0.12)) == [WITHIN]


def test_just_above_the_band_is_outside_and_just_below_it_has_no_band_flag():
    assert derive_flags(_m(chamfer=0.1400001)) == [OUTSIDE]
    # below the band is closer than natural variation, not a failure
    assert derive_flags(_m(chamfer=0.0999999)) == SCORED


def test_a_band_with_one_side_missing():
    # no lower edge: above the upper is still outside; under it there is no band to be within
    assert derive_flags(_m(lo=None, chamfer=0.2)) == [OUTSIDE]
    assert derive_flags(_m(lo=None, chamfer=0.12)) == SCORED
    # no upper edge: nothing can be outside or within
    assert derive_flags(_m(hi=None, chamfer=0.12)) == SCORED
    assert derive_flags(_m(hi=None, chamfer=9.0)) == SCORED
    assert derive_flags(_m(lo=None, hi=None, chamfer=0.12)) == SCORED


def test_coverage_and_fscore_are_flagged_only_below_one_half():
    assert derive_flags(_m(coverage=0.5)) == [WITHIN]
    assert derive_flags(_m(coverage=0.4999)) == [WITHIN, COVERAGE]
    assert derive_flags(_m(coverage=None)) == [WITHIN]
    assert derive_flags(_m(fscore=0.5)) == [WITHIN]
    assert derive_flags(_m(fscore=0.4999)) == [WITHIN, SURFACE]
    assert derive_flags(_m(fscore=None)) == [WITHIN]


def test_every_failure_at_once_in_order():
    assert derive_flags(_m(chamfer=0.3, coverage=0.1, fscore=0.2)) == [OUTSIDE, COVERAGE, SURFACE]
    # without a band flag the low scores stand alone, with no "scored" fallback added
    assert derive_flags(_m(hi=None, coverage=0.1, fscore=0.2)) == [COVERAGE, SURFACE]
    assert derive_flags(_m(hi=None, fscore=0.2)) == [SURFACE]
