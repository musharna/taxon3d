"""Exact-value tests for `hero_points.normalize` (#195).

`normalize` centres a cloud on its bounding-box midpoint, per axis, and divides by the
largest half-extent. Its test used a cloud whose minimum was 0 on every axis, so the nightly
left a mutant alive that took the minimum over the whole array instead of per axis. Every
value below is a power-of-two fraction, so the comparisons are exact.
"""

from __future__ import annotations

import numpy as np

from app import hero_points as hp


def test_each_axis_is_centred_on_its_own_midpoint_and_scaled_by_the_largest_half_extent():
    # minima (1, -2, 10), maxima (5, 6, 12): midpoint (3, 2, 11), half-extents (2, 4, 1)
    pts = np.array([[1.0, -2.0, 10.0], [5.0, 6.0, 12.0], [2.0, 0.0, 11.5]])
    out = hp.normalize(pts)
    assert out.dtype == np.float64
    assert out.tolist() == [[-0.5, -1.0, -0.25], [0.5, 1.0, 0.25], [-0.25, -0.5, 0.125]]
    assert pts.tolist() == [[1.0, -2.0, 10.0], [5.0, 6.0, 12.0], [2.0, 0.0, 11.5]]  # untouched


def test_a_cloud_of_one_repeated_point_is_centred_and_not_scaled():
    out = hp.normalize(np.array([[3.0, -4.0, 0.5], [3.0, -4.0, 0.5]]))
    assert out.tolist() == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
