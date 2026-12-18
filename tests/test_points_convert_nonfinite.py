"""A point with no finite position must not break the whole cloud `app.points_convert` writes.

A scan's NaN or inf point (a LiDAR dropout, a padded row) went straight into the GLB. The
accessor's `min`/`max`, which glTF requires for POSITION, then became a bare `NaN` or `Infinity`
in the JSON chunk: not JSON, so a browser's `JSON.parse` refuses the file and <model-viewer>
draws none of the cloud. With `up_axis="z"` it was worse: `stand_up_z` recentres on the bounding
box, and a NaN bound made one coordinate of EVERY point NaN. A finite float64 beyond float32's
range does the same once the GLB stores it as float32.

Now the points without a finite float32 position are dropped (with their colours) and logged,
and the rest are written; a cloud with no such point left is refused. The GLB here is read with
a strict JSON parser, which is what a browser applies, and coordinates are whole eighths so a
stored position compares with `==`.
"""

from __future__ import annotations

import json
import logging
import struct

import numpy as np
import pytest

from app.points_convert import (
    PointsConvertError,
    array_to_glb,
    npy_to_glb,
    points_to_glb,
    stand_up_z,
)
from tests._glb_points import glb_points
from tests.test_points_to_glb import _ply


def _eighths(n, offset=0):
    """n points whose coordinates are distinct whole eighths (exact in float32)."""
    return (np.arange(3 * n, dtype=float).reshape(n, 3) + offset) / 8


def _rgba(n):
    return (np.arange(4 * n) % 251).astype(np.uint8).reshape(n, 4)


def _no_constant(name):
    raise ValueError(f"not JSON: {name}")


def strict_doc(glb):
    """The GLB's JSON chunk, parsed as a browser would: NaN and Infinity are not JSON."""
    (json_len,) = struct.unpack_from("<I", glb, 12)
    return json.loads(glb[20 : 20 + json_len], parse_constant=_no_constant)


_F32_MAX = float(np.finfo(np.float32).max)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1e39, -_F32_MAX * 2])
def test_a_point_with_no_finite_float32_position_is_dropped_and_the_rest_are_written(bad):
    verts = _eighths(5)
    verts[2, 1] = bad
    colors = _rgba(5)
    glb = array_to_glb(verts, colors)
    doc = strict_doc(glb)  # raised ValueError("not JSON: NaN" / "Infinity") before
    keep = [0, 1, 3, 4]
    assert doc["accessors"][0]["count"] == 4
    pos, col = glb_points(glb)
    assert pos.tolist() == verts[keep].tolist()
    assert col.tolist() == colors[keep].tolist()


def test_a_nan_point_no_longer_makes_a_coordinate_of_every_point_nan_when_stood_up():
    verts = _eighths(4)
    verts[1, 0] = np.nan
    pos, _ = glb_points(array_to_glb(verts, up_axis="z"))
    # before: every point's x was NaN, since the bounding box's x bounds were
    assert np.isfinite(pos).all()
    assert pos.tolist() == stand_up_z(verts[[0, 2, 3]]).tolist()


def test_finite_points_survive_while_a_subsample_is_drawn_from_them_only():
    verts = _eighths(10)
    verts[[0, 5, 9], 2] = np.nan
    finite = verts[[1, 2, 3, 4, 6, 7, 8]]
    pos, _ = glb_points(array_to_glb(verts, max_points=3, seed=4))
    # the same seeded choice as for the finite cloud handed in on its own
    assert pos.tolist() == glb_points(array_to_glb(finite, max_points=3, seed=4))[0].tolist()


def test_dropped_points_are_logged_by_count_and_a_clean_cloud_logs_nothing(caplog):
    verts = _eighths(6)
    verts[[1, 4], 0] = np.inf
    with caplog.at_level(logging.WARNING, logger="app.points_convert"):
        array_to_glb(_eighths(6))
        assert caplog.records == []
        array_to_glb(verts)
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert record.getMessage() == "dropped 2 of 6 points with no finite float32 position"


def test_a_cloud_with_no_finite_point_is_refused_and_one_finite_point_is_enough():
    with pytest.raises(PointsConvertError) as err:
        array_to_glb(np.full((3, 3), np.nan))
    assert str(err.value) == "no point has a finite float32 position, nothing to render"
    one = np.full((3, 3), np.nan)
    one[1] = [1.0, 2.0, 3.0]
    assert glb_points(array_to_glb(one))[0].tolist() == [[1.0, 2.0, 3.0]]


def test_a_scan_file_with_a_nan_vertex_writes_its_finite_points(tmp_path):
    verts = _eighths(4)
    verts[3, 2] = np.nan
    glb = points_to_glb(_ply(tmp_path / "scan.ply", verts))
    strict_doc(glb)
    assert glb_points(glb)[0].tolist() == verts[:3].tolist()


def test_an_npy_cloud_with_a_nan_row_writes_its_finite_points(tmp_path):
    verts = _eighths(4)
    verts[0] = np.nan
    np.save(tmp_path / "gt.npy", verts)
    glb = npy_to_glb(str(tmp_path / "gt.npy"))
    strict_doc(glb)
    assert glb_points(glb)[0].tolist() == verts[1:].tolist()


def test_a_finite_cloud_at_float32s_edge_is_written_whole():
    # positive control at the boundary: float32's largest finite value is kept, not dropped
    verts = np.array([[_F32_MAX, 0.0, -_F32_MAX], [0.0, 0.0, 0.0]])
    glb = array_to_glb(verts)
    strict_doc(glb)
    assert glb_points(glb)[0].tolist() == verts.tolist()
