"""Property tests for `app.points_convert`'s invariants, over arbitrary clouds.

- `array_to_glb` either refuses a cloud with no finite float32 point, or writes a GLB a browser can
  parse (strict JSON) holding min(finite points, max_points) points, each one an input point with
  its own colour, the same bytes for the same seed, and every point in order when under the cap.
- `stand_up_z` is the rotation (x, y, z) -> (x, z, -y) plus a translation that centres the
  bounding box on the origin.
- `npy_to_glb` writes what `array_to_glb` writes for the array the file holds.

Derandomized, so CI sees the same examples every run.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from app.points_convert import PointsConvertError, array_to_glb, npy_to_glb, stand_up_z
from tests._glb_points import glb_points
from tests.test_points_convert_nonfinite import strict_doc

_SETTINGS = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
_F32_MAX = float(np.finfo(np.float32).max)

# Whole eighths in a modest range: exact in float32, and plenty of duplicate points.
_EIGHTHS = st.integers(-64, 64).map(lambda i: i / 8)
_ANY_FLOAT = st.one_of(
    _EIGHTHS,
    st.sampled_from([np.nan, np.inf, -np.inf, 1e39, -1e39, _F32_MAX, -_F32_MAX]),
)


@st.composite
def clouds(draw, elements=_ANY_FLOAT, max_n=40):
    n = draw(st.integers(1, max_n))
    verts = draw(arrays(np.float64, (n, 3), elements=elements))
    colors = draw(st.none() | arrays(np.uint8, (n, 4)))
    return verts, colors


def _finite_rows(verts):
    return (np.abs(verts) <= _F32_MAX).all(axis=1)


def _pairs(pos, col):
    """The multiset of (point, colour) a GLB or an input holds."""
    col = col if col is not None else np.zeros((len(pos), 0), np.uint8)
    return Counter(
        (tuple(p), tuple(c)) for p, c in zip(np.asarray(pos, np.float32).tolist(), col.tolist())
    )


@_SETTINGS
@given(cloud=clouds(), max_points=st.integers(1, 50), seed=st.integers(0, 2**32 - 1))
def test_array_to_glb_writes_a_parseable_subset_of_its_finite_points_or_refuses(
    cloud, max_points, seed
):
    verts, colors = cloud
    keep = _finite_rows(verts)
    if not keep.any():
        with pytest.raises(PointsConvertError, match="no point has a finite float32 position"):
            array_to_glb(verts, colors, max_points=max_points, seed=seed)
        return
    glb = array_to_glb(verts, colors, max_points=max_points, seed=seed)
    doc = strict_doc(glb)
    pos, col = glb_points(glb)
    expected_n = min(int(keep.sum()), max_points)
    assert doc["accessors"][0]["count"] == len(pos) == expected_n
    assert np.isfinite(pos).all()
    assert (col is None) == (colors is None)
    # each written point is an input point, carrying that point's own colour
    written, given_ = (
        _pairs(pos, col),
        _pairs(verts[keep], None if colors is None else colors[keep]),
    )
    assert not written - given_
    # glTF bounds match the points written
    assert doc["accessors"][0]["min"] == pos.min(axis=0).tolist()
    assert doc["accessors"][0]["max"] == pos.max(axis=0).tolist()
    # reproducible: the same seed gives the same bytes
    assert array_to_glb(verts, colors, max_points=max_points, seed=seed) == glb


@_SETTINGS
@given(cloud=clouds(elements=_EIGHTHS))
def test_a_finite_cloud_under_the_cap_is_written_whole_and_in_order(cloud):
    verts, colors = cloud
    pos, col = glb_points(array_to_glb(verts, colors))
    assert pos.tolist() == verts.tolist()
    assert (col is None and colors is None) or col.tolist() == colors.tolist()


@_SETTINGS
@given(cloud=clouds())
def test_up_axis_z_writes_the_stood_up_finite_points(cloud):
    verts, _ = cloud
    keep = _finite_rows(verts)
    if not keep.any():
        return
    pos, _ = glb_points(array_to_glb(verts, up_axis="z"))
    assert pos.tolist() == stand_up_z(verts[keep]).astype(np.float32).tolist()


@_SETTINGS
@given(cloud=clouds(elements=_EIGHTHS))
def test_stand_up_z_rotates_z_to_y_and_centres_the_bounding_box(cloud):
    verts, _ = cloud
    up = stand_up_z(verts)
    assert up.shape == verts.shape
    rotated = np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]])
    shift = up - rotated
    # one translation for every point (exact: eighths stay exact through the arithmetic)
    assert (shift == shift[0]).all()
    assert (up.min(axis=0) + up.max(axis=0)).tolist() == [0.0, 0.0, 0.0]
    # a rigid move: the extents are the source's, with y and z swapped
    extent = verts.max(axis=0) - verts.min(axis=0)
    assert (up.max(axis=0) - up.min(axis=0)).tolist() == extent[[0, 2, 1]].tolist()


@_SETTINGS
@given(
    cloud=clouds(),
    max_points=st.integers(1, 50),
    up_axis=st.sampled_from([None, "z"]),
)
def test_npy_to_glb_writes_what_array_to_glb_writes_for_the_file(
    tmp_path, cloud, max_points, up_axis
):
    verts, _ = cloud
    path = tmp_path / "cloud.npy"
    np.save(path, verts)
    try:
        expected = array_to_glb(verts, max_points=max_points, up_axis=up_axis)
    except PointsConvertError as e:
        with pytest.raises(PointsConvertError, match=str(e)):
            npy_to_glb(str(path), max_points=max_points, up_axis=up_axis)
        return
    assert npy_to_glb(str(path), max_points=max_points, up_axis=up_axis) == expected


@_SETTINGS
@given(
    shape=st.one_of(
        st.tuples(st.integers(0, 5)),
        st.tuples(st.integers(0, 5), st.integers(0, 6).filter(lambda k: k != 3)),
        st.tuples(st.just(0), st.just(3)),
        st.tuples(st.integers(1, 3), st.integers(1, 3), st.integers(1, 3)),
    )
)
def test_an_array_that_is_not_a_nonempty_n_by_3_cloud_is_refused_by_name(shape):
    with pytest.raises(PointsConvertError):
        array_to_glb(np.zeros(shape))
    with pytest.raises(PointsConvertError):
        stand_up_z(np.zeros(shape))
