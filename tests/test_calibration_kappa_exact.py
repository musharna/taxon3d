"""`calibration.cohens_kappa`, pinned to exact values (nightly mutation survivors, #195).

test_calibration_report.py checks a perfect-agreement case (where any marginals give 1) and a
chance case to within 0.15, so the marginal tallies were never read: starting them at 1, or
setting instead of adding, still passed. Each case here has a hand-worked value.
"""

from __future__ import annotations

import pytest

from app.calibration import cohens_kappa


def test_kappa_of_two_raters_with_unequal_marginals_is_exactly_one_half():
    """obs = 3/4; marginals a = (2, 2), b = (1, 3); exp = 1/2 * 1/4 + 1/2 * 3/4 = 1/2;
    kappa = (3/4 - 1/2) / (1 - 1/2) = 1/2."""
    a = ["first", "first", "second", "second"]
    b = ["first", "second", "second", "second"]
    assert cohens_kappa(a, b) == pytest.approx(0.5, abs=1e-12)


def test_kappa_over_three_categories_is_seven_elevenths():
    """obs = 3/4; marginals a = (2, 1, 1), b = (1, 2, 1) over (first, second, tie);
    exp = (2 + 2 + 1) / 16 = 5/16; kappa = (12/16 - 5/16) / (11/16) = 7/11."""
    a = ["first", "second", "first", "tie"]
    b = ["first", "second", "second", "tie"]
    assert cohens_kappa(a, b) == pytest.approx(7 / 11, abs=1e-12)


def test_kappa_below_chance_is_negative():
    """Total disagreement on balanced marginals: obs = 0, exp = 1/2, kappa = -1."""
    assert cohens_kappa(["a", "b"], ["b", "a"]) == pytest.approx(-1.0, abs=1e-12)


def test_one_shared_category_is_exactly_one():
    """Every label is the same category on both sides: exp = 1 and the formula divides by
    zero, so the degenerate case answers 1.0 itself."""
    assert cohens_kappa(["tie"] * 3, ["tie"] * 3) == 1.0


def test_empty_or_unequal_lengths_are_none_while_equal_lengths_are_scored():
    assert cohens_kappa([], []) is None
    assert cohens_kappa(["a"], ["a", "b"]) is None
    assert cohens_kappa(["a", "b"], ["a"]) is None
    assert cohens_kappa(["a", "b"], ["a", "b"]) == pytest.approx(1.0, abs=1e-12)
