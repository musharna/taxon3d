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
import trimesh

from app.points_convert import (
    PointsConvertError,
    _as_xyz,
    array_to_glb,
    npy_to_glb,
    stand_up_z,
)
from tests._glb_points import glb_points


def _eighths(n, offset=0):
    """n points whose coordinates are distinct whole eighths (exact in float32)."""
    return (np.arange(3 * n, dtype=float).reshape(n, 3) + offset) / 8


def _rgba(n):
    """n distinct-enough RGBA rows, so a colour that left its point is seen."""
    return (np.arange(4 * n) % 251).astype(np.uint8).reshape(n, 4)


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


# ---------------------------------------------------------------- array_to_glb


def test_by_default_an_array_is_cut_to_200_000_points_chosen_with_seed_0():
    verts, rgba = _eighths(200_001), _rgba(200_001)
    positions, colors = glb_points(array_to_glb(verts, rgba))
    idx = np.random.RandomState(0).choice(200_001, size=200_000, replace=False)
    assert np.array_equal(positions, verts[idx])
    assert np.array_equal(colors, rgba[idx])

    # Positive control: at the cap, every point is kept in order.
    positions, colors = glb_points(array_to_glb(verts[:200_000], rgba[:200_000]))
    assert np.array_equal(positions, verts[:200_000])
    assert np.array_equal(colors, rgba[:200_000])


def test_a_seeded_cut_keeps_its_choice_of_points_and_their_colours_down_to_one_point():
    verts, rgba = _eighths(6), _rgba(6)
    for seed, cap in ((0, 3), (5, 3), (7, 1), (3, 5)):
        idx = np.random.RandomState(seed).choice(6, size=cap, replace=False)
        positions, colors = glb_points(array_to_glb(verts, rgba, max_points=cap, seed=seed))
        assert np.array_equal(positions, verts[idx]), (seed, cap)
        assert np.array_equal(colors, rgba[idx]), (seed, cap)
    # A cap of one is a cloud of one; it is also the smallest a cloud can be.
    positions, colors = glb_points(array_to_glb(verts[:1], rgba[:1], max_points=1))
    assert np.array_equal(positions, verts[:1])
    assert np.array_equal(colors, rgba[:1])


@pytest.mark.parametrize(
    "max_points, message",
    [
        (2.5, "max_points must be an int, got 2.5"),
        ("3", "max_points must be an int, got '3'"),
        (None, "max_points must be an int, got None"),
        (True, "max_points must be an int, got True"),
        (False, "max_points must be an int, got False"),
        (0, "max_points must be >= 1, got 0"),
        (-1, "max_points must be >= 1, got -1"),
    ],
)
def test_a_cap_that_is_not_a_positive_int_is_refused_and_an_int_cap_is_used(max_points, message):
    verts = _eighths(4)
    with pytest.raises(PointsConvertError) as refused:
        array_to_glb(verts, max_points=max_points)
    assert str(refused.value) == message

    for cap in (2, np.int64(2), np.int32(2)):
        idx = np.random.RandomState(0).choice(4, size=2, replace=False)
        positions, colors = glb_points(array_to_glb(verts, max_points=cap))
        assert np.array_equal(positions, verts[idx]), cap
        assert colors is None


def test_colours_of_another_length_are_dropped_and_matching_ones_kept():
    verts, rgba = _eighths(5), _rgba(5)
    for short in (rgba[:4], rgba[:4].tolist()):
        positions, colors = glb_points(array_to_glb(verts, short))
        assert np.array_equal(positions, verts)
        assert colors is None
        # Also when the cloud is cut: there is nothing to cut them with.
        idx = np.random.RandomState(0).choice(5, size=3, replace=False)
        positions, colors = glb_points(array_to_glb(verts, short, max_points=3))
        assert np.array_equal(positions, verts[idx])
        assert colors is None

    positions, colors = glb_points(array_to_glb(verts, rgba.tolist()))
    assert np.array_equal(positions, verts)
    assert np.array_equal(colors, rgba)


def test_up_axis_z_turns_the_array_about_its_bounding_box_centre_and_none_keeps_it():
    verts = np.array([[0, 0, 0], [1, 2, 4], [3, 1, 2]], dtype=float) / 8
    rgba = _rgba(3)
    lo, hi = np.array([0, 0, -2]) / 8, np.array([3, 4, 0]) / 8  # bounds of (x, z, -y)
    expect = np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]]) - (lo + hi) / 2
    positions, colors = glb_points(array_to_glb(verts, rgba, up_axis="z"))
    assert np.array_equal(positions, expect)
    assert np.array_equal(colors, rgba)
    for up_axis in (None, "y"):
        positions, colors = glb_points(array_to_glb(verts, rgba, up_axis=up_axis))
        assert np.array_equal(positions, verts), up_axis
        assert np.array_equal(colors, rgba)


def test_an_empty_export_is_refused_in_words_and_a_real_one_is_returned(monkeypatch):
    verts = _eighths(3)
    positions, _ = glb_points(array_to_glb(verts))
    assert np.array_equal(positions, verts)

    monkeypatch.setattr(trimesh.PointCloud, "export", lambda self, **kw: b"")
    with pytest.raises(PointsConvertError) as refused:
        array_to_glb(verts)
    assert str(refused.value) == "empty GLB export"


# ---------------------------------------------------------------- npy_to_glb


def _npy(tmp_path, arr, name="gt.npy"):
    path = tmp_path / name
    np.save(path, arr)
    return str(path)


def test_an_npy_cloud_becomes_its_own_points_with_no_colour(tmp_path):
    verts = _eighths(5)
    for arr in (verts, verts.astype(np.float32), (verts * 8).astype(np.int64)):
        positions, colors = glb_points(npy_to_glb(_npy(tmp_path, arr)))
        expect = verts * 8 if arr.dtype == np.int64 else verts
        assert np.array_equal(positions, expect), arr.dtype
        assert colors is None


def test_by_default_an_npy_cloud_is_cut_to_200_000_points_chosen_with_seed_0(tmp_path):
    verts = _eighths(200_001)
    positions, colors = glb_points(npy_to_glb(_npy(tmp_path, verts)))
    idx = np.random.RandomState(0).choice(200_001, size=200_000, replace=False)
    assert np.array_equal(positions, verts[idx])
    assert colors is None

    positions, _ = glb_points(npy_to_glb(_npy(tmp_path, verts[:200_000], "cap.npy")))
    assert np.array_equal(positions, verts[:200_000])


def test_an_npy_cut_follows_the_cap_and_seed_it_is_given(tmp_path):
    verts = _eighths(6)
    src = _npy(tmp_path, verts)
    for seed, cap in ((5, 3), (7, 2), (0, 4)):
        idx = np.random.RandomState(seed).choice(6, size=cap, replace=False)
        positions, colors = glb_points(npy_to_glb(src, max_points=cap, seed=seed))
        assert np.array_equal(positions, verts[idx]), (seed, cap)
        assert colors is None
    # The seeds above choose different points, so a seed that is dropped cannot pass for one.
    chosen = {tuple(np.random.RandomState(s).choice(6, size=3, replace=False)) for s in (0, 5)}
    assert len(chosen) == 2


def test_an_npy_cloud_turns_upright_only_with_up_axis_z(tmp_path):
    verts = np.array([[0, 0, 0], [1, 2, 4], [3, 1, 2]], dtype=float) / 8
    src = _npy(tmp_path, verts)
    lo, hi = np.array([0, 0, -2]) / 8, np.array([3, 4, 0]) / 8  # bounds of (x, z, -y)
    expect = np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]]) - (lo + hi) / 2
    positions, _ = glb_points(npy_to_glb(src, up_axis="z"))
    assert np.array_equal(positions, expect)
    positions, _ = glb_points(npy_to_glb(src))
    assert np.array_equal(positions, verts)


def test_an_npy_that_is_not_n_by_3_is_refused_by_name_and_shape_and_n_by_3_converts(tmp_path):
    for shape in ((10, 4), (10, 2), (6,), (2, 3, 1)):
        src = _npy(tmp_path, np.zeros(shape), f"bad{len(shape)}{shape[-1]}.npy")
        with pytest.raises(PointsConvertError) as refused:
            npy_to_glb(src)
        assert str(refused.value) == f"{src}: expected (N,3) array, got shape {shape}"

    verts = _eighths(2)
    positions, colors = glb_points(npy_to_glb(_npy(tmp_path, verts)))
    assert np.array_equal(positions, verts)
    assert colors is None


def test_an_npy_of_xyz_records_is_refused_by_its_shape_and_plain_xyz_converts(tmp_path):
    """A cloud saved as x/y/z records is a (N,) array, not (N,3). The float cast ran before the
    shape check, so it raised numpy's TypeError ("Cannot cast array data from dtype(...)")
    instead of the PointsConvertError the docstring promises for a non-(N,3) array."""
    records = np.zeros(4, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    src = _npy(tmp_path, records, "records.npy")
    with pytest.raises(PointsConvertError) as refused:
        npy_to_glb(src)
    assert str(refused.value) == f"{src}: expected (N,3) array, got shape (4,)"

    # Positive control: the same points as a plain (N,3) array convert.
    verts = _eighths(4)
    positions, colors = glb_points(npy_to_glb(_npy(tmp_path, verts, "plain.npy")))
    assert np.array_equal(positions, verts)
    assert colors is None
