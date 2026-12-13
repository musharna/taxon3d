"""Exact values for the array side of `app.points_convert`: `_as_xyz`, `array_to_glb` and
`npy_to_glb`, the points, colours and refusals an in-memory or .npy cloud becomes.

Their tests asked for a POINTS primitive, a point count, the tallest axis or a refusal of any
text, so the nightly (#195) left 28 of their 89 mutants alive: the float conversion, the default
cap and seed, the colour that rides with a subsample and the wording of each refusal could all
change with no test failing. Coordinates here are whole eighths, so float32 holds them exactly
and a stored position can be compared with `==`.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.points_convert import PointsConvertError, _as_xyz, stand_up_z


# ---------------------------------------------------------------- _as_xyz


def test_whole_numbers_and_numeric_text_become_float_points():
    """A cloud parsed from text is strings until something converts it; `_as_xyz` is that
    conversion, so the up-axis turn downstream can negate a column."""
    ints = _as_xyz([[1, 2, 3], [4, 5, 6]])
    assert ints.dtype == np.float64
    assert ints.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

    text = _as_xyz(np.array([["0.5", "2", "-3"], ["1", "0", "4.25"]]))
    assert text.dtype == np.float64
    assert text.tolist() == [[0.5, 2.0, -3.0], [1.0, 0.0, 4.25]]

    # Through the public turn: (x, y, z) -> (x, z, -y), recentred on the bounding-box centre.
    up = stand_up_z(np.array([["0", "0", "0"], ["1", "2", "4"]]))
    assert up.tolist() == [[-0.5, -2.0, 1.0], [0.5, 2.0, -1.0]]


def test_an_empty_cloud_is_refused_in_words_and_one_point_is_enough():
    with pytest.raises(PointsConvertError) as refused:
        _as_xyz(np.zeros((0, 3)))
    assert str(refused.value) == "no vertices, nothing to render"

    one = _as_xyz([[0.125, 0.25, 0.5]])
    assert one.dtype == np.float64
    assert one.tolist() == [[0.125, 0.25, 0.5]]


def test_a_non_xyz_shape_is_refused_by_its_shape_and_an_xyz_one_passes():
    for shape in ((4, 2), (3,), (2, 3, 1)):
        with pytest.raises(PointsConvertError) as refused:
            _as_xyz(np.zeros(shape))
        assert str(refused.value) == f"expected an (N,3) vertex array, got shape {shape}"

    assert _as_xyz(np.zeros((2, 3))).tolist() == [[0.0] * 3] * 2
