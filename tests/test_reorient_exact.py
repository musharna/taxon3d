"""Exact values for `app.reorient`: the points and colours `_scene_points` reads out of a GLB,
where `needs_reorient` draws the line, and the cloud `reorient_glb_bytes` writes back.

Their tests gave one coloured or uncoloured cloud of 800 random points and asked for the tallest
axis, a centre near zero or a green channel bigger than the others, so the nightly (#195) left
26 of their 96 mutants alive: a scene with several geometries, a mesh, an empty or one-point
geometry, the threshold's exact edge and a cloud above the default cap were never given. GLBs
with shapes the exporter will not write (no geometry, a primitive with no points) are built here
byte by byte. Coordinates are whole eighths, so float32 holds them exactly and `==` compares.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
import trimesh

from app.points_convert import array_to_glb, stand_up_z
from app.reorient import _scene_points, needs_reorient, reorient_glb_bytes
from tests._glb_points import glb_points


def _eighths(n, offset=0):
    """n points whose coordinates are distinct whole eighths (exact in float32)."""
    return (np.arange(3 * n, dtype=float).reshape(n, 3) + offset) / 8


def _rgba(n, start=0):
    return ((np.arange(4 * n) + start) % 251).astype(np.uint8).reshape(n, 4)


def _scene_glb(*geometries):
    return trimesh.Scene(list(geometries)).export(file_type="glb")


def _raw_glb(doc, blob=b""):
    """A GLB of this glTF document and binary chunk, padded as the format requires."""
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    chunks = struct.pack("<I4s", len(text), b"JSON") + text
    if blob:
        chunks += struct.pack("<I4s", len(blob), b"BIN\0") + blob
    return b"glTF" + struct.pack("<II", 2, 12 + len(chunks)) + chunks


def _points_glb(*counts_and_points):
    """A GLB with one POINTS mesh per (count, points) pair, all reading the same buffer; a
    count of 0 gives a primitive with no points."""
    points = [p for _, p in counts_and_points if len(p)]
    blob = np.vstack(points).astype(np.float32).tobytes() if points else b""
    accessors, offset = [], 0
    for count, pts in counts_and_points:
        accessors.append(
            {
                "bufferView": 0,
                "byteOffset": offset,
                "componentType": 5126,
                "count": count,
                "type": "VEC3",
                **({"min": pts.min(0).tolist(), "max": pts.max(0).tolist()} if count else {}),
            }
        )
        offset += 12 * count
    n = len(counts_and_points)
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(range(n))}],
        "nodes": [{"mesh": i} for i in range(n)],
        "meshes": [{"primitives": [{"attributes": {"POSITION": i}, "mode": 0}]} for i in range(n)],
        "buffers": [{"byteLength": max(len(blob), 4)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": max(len(blob), 4)}],
        "accessors": accessors,
    }
    return _raw_glb(doc, blob or b"\0" * 4)


# ---------------------------------------------------------------- _scene_points


def test_one_coloured_cloud_gives_its_points_and_colours_as_stored():
    verts, rgba = _eighths(4, offset=1), _rgba(4)
    got, colors = _scene_points(array_to_glb(verts, rgba))
    assert got.dtype == np.float64
    assert np.array_equal(got, verts)
    assert np.array_equal(colors, rgba)


def test_a_cloud_with_no_colour_gives_none_not_an_empty_colour_array():
    """A GLB cloud with no COLOR_0 loads with `colors` as an empty array, not None."""
    verts = _eighths(3)
    got, colors = _scene_points(array_to_glb(verts))
    assert np.array_equal(got, verts)
    assert colors is None


def test_several_clouds_are_stacked_in_order_with_colours_only_when_all_have_them():
    a, b = _eighths(3), _eighths(2, offset=50)
    ca, cb = _rgba(3), _rgba(2, start=100)
    got, colors = _scene_points(
        _scene_glb(trimesh.PointCloud(a, colors=ca), trimesh.PointCloud(b, colors=cb))
    )
    assert np.array_equal(got, np.vstack([a, b]))
    assert np.array_equal(colors, np.vstack([ca, cb]))

    for first, second in (
        (trimesh.PointCloud(a, colors=ca), trimesh.PointCloud(b)),
        (trimesh.PointCloud(a), trimesh.PointCloud(b, colors=cb)),
    ):
        got, colors = _scene_points(_scene_glb(first, second))
        assert np.array_equal(got, np.vstack([a, b]))
        assert colors is None


def test_a_mesh_beside_a_cloud_gives_its_vertices_and_no_colour():
    """A Trimesh has no `colors` attribute at all, so the lookup must default to None."""
    mesh_verts = np.array([[1, 2, 3], [4, 5, 7], [9, 6, 8]], dtype=float) / 8
    cloud = _eighths(3, offset=20)
    mesh = trimesh.Trimesh(vertices=mesh_verts, faces=[[0, 1, 2]])
    got, colors = _scene_points(_scene_glb(mesh, trimesh.PointCloud(cloud, colors=_rgba(3))))
    assert np.array_equal(got, np.vstack([mesh_verts, cloud]))
    assert colors is None


def test_a_one_point_geometry_is_kept():
    one = np.array([[3, 5, 7]], dtype=float) / 8
    got, colors = _scene_points(array_to_glb(one, _rgba(1)))
    assert np.array_equal(got, one)
    assert np.array_equal(colors, _rgba(1))


def test_a_geometry_with_no_points_is_skipped_and_the_ones_after_it_are_read():
    later = np.array([[1, 2, 3], [4, 6, 5]], dtype=float) / 8
    got, colors = _scene_points(_points_glb((0, np.empty((0, 3))), (2, later)))
    assert np.array_equal(got, later)
    assert colors is None


def test_a_glb_with_no_geometry_gives_no_points_in_three_columns_and_is_left_alone():
    empty = _raw_glb({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}]})
    got, colors = _scene_points(empty)
    assert got.shape == (0, 3)
    assert colors is None
    assert reorient_glb_bytes(empty) is None
    # Positive control: a raw cloud in the same kind of hand-built GLB is turned.
    raw = np.array([[8, 8, 8], [9, 9, 10]], dtype=float)
    fixed, _ = glb_points(reorient_glb_bytes(_points_glb((2, raw))))
    assert np.array_equal(fixed, stand_up_z(raw))


# ---------------------------------------------------------------- needs_reorient


def test_no_points_and_a_single_point_need_no_turn_however_far_out():
    assert needs_reorient(np.empty((0, 3))) is False
    assert needs_reorient(np.array([[50.0, 60.0, 70.0]])) is False
    assert needs_reorient(np.array([[50.0, 60.0, 70.0]] * 3)) is False
    # Positive control: two far-out points have an extent, and a centre far off the origin.
    assert needs_reorient(np.array([[50.0, 60.0, 70.0], [51.0, 60.0, 70.0]])) is True


def test_the_line_is_a_centre_more_than_five_hundredths_of_the_extent_from_the_origin():
    # Extent 20 along x, centre x = 1.0 = 0.05 * 20 exactly: on the line is not over it.
    assert needs_reorient(np.array([[-9.0, 0.0, 0.0], [11.0, 0.0, 0.0]])) is False
    assert needs_reorient(np.array([[-8.875, 0.0, 0.0], [11.125, 0.0, 0.0]])) is True
    # The centre is the midpoint of the bounds: 0.6 here, under the line of 1.0 ...
    assert needs_reorient(np.array([[-9.4, 0.0, 0.0], [10.6, 0.0, 0.0]])) is False
    # ... and 1.2 here, over it.
    assert needs_reorient(np.array([[-8.8, 0.0, 0.0], [11.2, 0.0, 0.0]])) is True
    # The largest offset of any axis counts, against the largest extent of any axis.
    assert needs_reorient(np.array([[-10.0, -0.5, 1.5], [10.0, 0.5, 2.5]])) is True
    assert needs_reorient(np.array([[-10.0, -0.5, 0.5], [10.0, 0.5, 1.5]])) is False


@pytest.mark.parametrize("extent", [1.0, 2.0, 0.5])
def test_an_extent_of_any_size_is_judged_by_the_same_ratio(extent):
    lo = np.array([[-extent / 2, 0.0, 0.0]])
    assert needs_reorient(np.vstack([lo, lo + [extent, 0, 0]]) + [0.04 * extent, 0, 0]) is False
    assert needs_reorient(np.vstack([lo, lo + [extent, 0, 0]]) + [0.06 * extent, 0, 0]) is True


# ---------------------------------------------------------------- reorient_glb_bytes


def test_a_raw_cloud_comes_back_turned_and_recentred_with_its_colours():
    verts, rgba = np.array([[8, 8, 8], [9, 10, 12], [11, 9, 10]], dtype=float), _rgba(3)
    positions, colors = glb_points(reorient_glb_bytes(array_to_glb(verts, rgba)))
    lo, hi = np.array([8, 8, -10]), np.array([11, 12, -8])  # bounds of (x, z, -y)
    expect = np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]]) - (lo + hi) / 2
    assert np.array_equal(positions, expect)
    assert np.array_equal(colors, rgba)
    # Positive control: the same cloud already centred is left alone.
    assert reorient_glb_bytes(array_to_glb(stand_up_z(verts), rgba)) is None


def test_a_raw_cloud_above_the_ingest_cap_keeps_every_point():
    """The rewrite must not cut a cloud again: max_points is its own length, not the default."""
    verts = _eighths(200_001, offset=8)
    assert needs_reorient(verts) is True
    positions, colors = glb_points(reorient_glb_bytes(array_to_glb(verts, max_points=200_001)))
    assert np.array_equal(positions, stand_up_z(verts))
    assert colors is None
