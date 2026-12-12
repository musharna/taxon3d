"""Exact-value tests for `hero_points.crop_base` (#195).

`crop_base` drops the bottom `frac` of a specimen along its up axis (the axis of largest
extent unless one is given). The "bottom" is the sparser end: the end whose outer quarter
(`band`, a quarter of the extent) holds more points is the cap and is kept, a tie going to
the high end. Its test used one mushroom-like cloud with the cap high, so the nightly left
19 of its 38 mutants alive: the no-op cases, the axis choice, an explicit axis, the band's
width, both band boundaries, the tie, the whole low-cap branch and both cut boundaries
could change with no test failing.

Every coordinate below is a whole or half number, so every extent, band and cut is exact,
and the clouds put points exactly on the band edges and on the cut.
"""

from __future__ import annotations

import numpy as np
import pytest

from app import hero_points as hp


def _on_y(*ys: float) -> np.ndarray:
    """Points along y alone, so y is the axis of largest extent."""
    return np.array([[0.0, y, 0.0] for y in ys])


def crop(pts, frac, **kw):
    return hp.crop_base(pts, frac, **kw)


# ------------------------------------------------------------------ nothing to crop


@pytest.mark.parametrize("frac", [0.0, -0.25])
def test_a_frac_of_zero_or_less_returns_the_cloud_itself(frac):
    pts = _on_y(4.0, 6.0, 10.0, 12.0)
    assert crop(pts, frac) is pts
    assert crop(pts, 0.25).tolist() == _on_y(6.0, 10.0, 12.0).tolist()  # and 0.25 crops


def test_an_empty_cloud_is_returned_as_it_is():
    empty = np.zeros((0, 3))
    assert hp.crop_base(empty, 0.25) is empty
    assert hp.crop_base(empty, 0.25, up_axis=1) is empty


# ------------------------------------------------------------------ the up axis


# x runs -10 to -9, y 0 to 8 and z 9 to 10: y has the largest extent, z the largest sum of
# its ends, x the lowest minimum and z the highest maximum, so an axis picked by any of
# those crops a different point.
A = [-9.0, 0.0, 9.5]
B = [-10.0, 2.0, 9.5]
C = [-9.5, 7.0, 10.0]
D = [-9.5, 8.0, 9.0]
E = [-9.5, 7.5, 9.5]
SPECIMEN = np.array([A, B, C, D, E])


def test_the_up_axis_is_the_axis_of_largest_extent():
    # along y the band is 2: three points at 6 or above, two at 2 or below, so the cap is
    # high and the cut is at 0 + 0.25 * 8 = 2, which drops A and keeps B on it
    assert crop(SPECIMEN, 0.25).tolist() == [B, C, D, E]


@pytest.mark.parametrize(
    ("axis", "kept"),
    [
        (0, [A, C, D, E]),  # x: one point in each band, a tie: cap high, cut at -9.75 drops B
        (1, [B, C, D, E]),
        (2, [A, B, C, E]),  # z: a tie again, cut at 9.25 drops D
    ],
)
def test_an_up_axis_that_is_given_is_used(axis, kept):
    assert crop(SPECIMEN, 0.25, up_axis=axis).tolist() == kept


# ------------------------------------------------------------------ which end is the cap

# Both clouds run from 4 to 12 along y: the extent is 8, the band 2, so the high band is
# y >= 10 and the low band y <= 6, and a quarter of the extent is a cut at 6 (cap high) or
# at 10 (cap low).


def test_a_tie_between_the_two_bands_keeps_the_high_end_and_the_point_on_the_cut():
    # high band: 10 and 12 (10 on its edge); low band: 4 and 6 (6 on its edge): a tie
    pts = _on_y(4.0, 6.0, 10.0, 12.0, 8.0, 7.0)
    assert crop(pts, 0.25).tolist() == _on_y(6.0, 10.0, 12.0, 8.0, 7.0).tolist()


def test_a_denser_low_end_is_the_cap_and_the_high_end_is_cropped_to_the_point_on_the_cut():
    # high band: 10, 11, 12; low band: 4, 4.5, 5 and 6 on its edge, so the cap is low
    pts = _on_y(4.0, 4.5, 5.0, 6.0, 8.0, 10.0, 11.0, 12.0)
    assert crop(pts, 0.25).tolist() == _on_y(4.0, 4.5, 5.0, 6.0, 8.0, 10.0).tolist()
    assert crop(pts, 0.5).tolist() == _on_y(4.0, 4.5, 5.0, 6.0, 8.0).tolist()  # cut at 8
