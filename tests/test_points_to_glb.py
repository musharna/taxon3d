"""Exact values for `app.points_convert.points_to_glb`: the points, colours and refusal a scan file
becomes.

Its tests asked for a POINTS primitive, a point count, a green channel bigger than the other two
or the tallest axis of the result, so 33 of the function's 69 mutants survived the nightly (#195):
the default cap and seed, the refusal's text and the whole branch that takes a mesh's vertex
colours could all change with no test failing. No test gave it a mesh at all.

The sources are PLY files written here byte by byte, not by the library that reads them, with
coordinates that are whole eighths, so float32 holds them exactly and a position can be compared
with `==`. The GLB is read back by its own layout (header, JSON chunk, binary chunk), not by the
library that wrote it.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from app.points_convert import PointsConvertError, points_to_glb

_DTYPES = {5121: np.uint8, 5126: np.float32}
_WIDTH = {"VEC3": 3, "VEC4": 4}


def _points(glb):
    """(positions, colours or None) as the GLB stores them, from its single POINTS primitive."""
    magic, version, total = struct.unpack_from("<4sII", glb, 0)
    assert (magic, version, total) == (b"glTF", 2, len(glb))
    json_len, json_tag = struct.unpack_from("<I4s", glb, 12)
    doc = json.loads(glb[20 : 20 + json_len])
    bin_len, bin_tag = struct.unpack_from("<I4s", glb, 20 + json_len)
    assert (json_tag, bin_tag) == (b"JSON", b"BIN\x00")
    blob = glb[28 + json_len : 28 + json_len + bin_len]

    def read(index):
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        width = _WIDTH[accessor["type"]]
        flat = np.frombuffer(
            blob, _DTYPES[accessor["componentType"]], accessor["count"] * width, start
        )
        return flat.reshape(-1, width)

    (mesh,) = doc["meshes"]
    (primitive,) = mesh["primitives"]
    assert primitive["mode"] == 0  # POINTS
    # No node moves the cloud, so the stored positions are where a viewer draws them.
    assert all(set(node) <= {"name", "mesh"} for node in doc["nodes"])
    attributes = primitive["attributes"]
    assert set(attributes) <= {"POSITION", "COLOR_0"}
    colors = read(attributes["COLOR_0"]) if "COLOR_0" in attributes else None
    return read(attributes["POSITION"]), colors


def _ply(path, verts, *, colors=None, faces=None, face_colors=None, uv=None):
    """A binary PLY of these vertices (float32 x y z, then uchar RGBA or float s t), and faces
    (uchar count + three int32 indices, then uchar RGBA) when given."""
    verts = np.asarray(verts, dtype=np.float32)
    vfields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(verts)}"]
    header += [f"property float {name}" for name in "xyz"]
    if colors is not None:
        vfields += [(c, "u1") for c in ("red", "green", "blue", "alpha")]
        header += [f"property uchar {c}" for c in ("red", "green", "blue", "alpha")]
    if uv is not None:
        vfields += [("s", "<f4"), ("t", "<f4")]
        header += ["property float s", "property float t"]
    vrows = np.zeros(len(verts), dtype=vfields)
    vrows["x"], vrows["y"], vrows["z"] = verts.T
    if colors is not None:
        for i, c in enumerate(("red", "green", "blue", "alpha")):
            vrows[c] = np.asarray(colors)[:, i]
    if uv is not None:
        vrows["s"], vrows["t"] = np.asarray(uv, dtype=np.float32).T
    body = vrows.tobytes()
    if faces is not None:
        ffields = [("n", "u1"), ("i", "<i4", (3,))]
        header += [f"element face {len(faces)}", "property list uchar int vertex_indices"]
        if face_colors is not None:
            ffields += [(c, "u1") for c in ("red", "green", "blue", "alpha")]
            header += [f"property uchar {c}" for c in ("red", "green", "blue", "alpha")]
        frows = np.zeros(len(faces), dtype=ffields)
        frows["n"], frows["i"] = 3, faces
        if face_colors is not None:
            for i, c in enumerate(("red", "green", "blue", "alpha")):
                frows[c] = np.asarray(face_colors)[:, i]
        body += frows.tobytes()
    header.append("end_header")
    path.write_bytes(("\n".join(header) + "\n").encode("ascii") + body)
    return str(path)


def _eighths(n, offset=0):
    """n points whose coordinates are distinct whole eighths (exact in float32)."""
    return (np.arange(3 * n, dtype=float).reshape(n, 3) + offset) / 8


# Two triangles that share no corner, so a face colour is each of its corners' colour exactly.
_TWO_TRIANGLES = np.array([[0, 1, 2], [3, 4, 5]])
_RGBA = np.array(
    [[10, 200, 30, 255], [250, 0, 7, 128], [1, 2, 3, 4], [90, 91, 92, 93], [0, 0, 0, 0], [255] * 4],
    dtype=np.uint8,
)


def test_a_cloud_becomes_its_own_points_in_order_with_no_colour(tmp_path):
    verts = _eighths(5)
    positions, colors = _points(points_to_glb(_ply(tmp_path / "c.ply", verts)))
    assert positions.dtype == np.float32
    assert np.array_equal(positions, verts)
    assert colors is None


def test_a_clouds_own_colours_ride_with_its_points(tmp_path):
    verts = _eighths(6)
    positions, colors = _points(points_to_glb(_ply(tmp_path / "c.ply", verts, colors=_RGBA)))
    assert np.array_equal(positions, verts)
    assert np.array_equal(colors, _RGBA)


def test_a_mesh_sources_vertices_and_vertex_colours_become_the_points(tmp_path):
    verts = _eighths(6, offset=1)
    src = _ply(tmp_path / "m.ply", verts, colors=_RGBA, faces=_TWO_TRIANGLES)
    positions, colors = _points(points_to_glb(src))
    assert np.array_equal(positions, verts)
    assert np.array_equal(colors, _RGBA)


def test_a_mesh_sources_face_colours_become_its_points_colours(tmp_path):
    verts = _eighths(6, offset=2)
    face_rgba = np.array([[10, 200, 30, 255], [250, 0, 7, 128]], dtype=np.uint8)
    src = _ply(tmp_path / "m.ply", verts, faces=_TWO_TRIANGLES, face_colors=face_rgba)
    positions, colors = _points(points_to_glb(src))
    assert np.array_equal(positions, verts)
    assert np.array_equal(colors, np.repeat(face_rgba, 3, axis=0))


def test_a_mesh_source_with_no_colour_gives_points_with_no_colour(tmp_path):
    """trimesh answers `vertex_colors` on a mesh that has none with its default grey
    (102, 102, 102, 255) for every vertex; that grey was written into the GLB as the scan's
    colour. The same points as a cloud have always come out with no colour."""
    verts = _eighths(6, offset=4)
    mesh = _ply(tmp_path / "m.ply", verts, faces=_TWO_TRIANGLES)
    positions, colors = _points(points_to_glb(mesh))
    assert np.array_equal(positions, verts)
    assert colors is None
    cloud_positions, cloud_colors = _points(points_to_glb(_ply(tmp_path / "c.ply", verts)))
    assert np.array_equal(cloud_positions, verts)
    assert cloud_colors is None
    # Positive control: the same mesh with vertex colours still gives its points those colours.
    coloured = _ply(tmp_path / "mc.ply", verts, colors=_RGBA, faces=_TWO_TRIANGLES)
    positions, colors = _points(points_to_glb(coloured))
    assert np.array_equal(positions, verts)
    assert np.array_equal(colors, _RGBA)


def test_a_textured_mesh_source_gives_points_with_no_colour(tmp_path):
    """A PLY with texture coordinates loads with TextureVisuals, which has no vertex colours."""
    verts = _eighths(6, offset=3)
    uv = np.arange(12, dtype=float).reshape(6, 2) / 16
    src = _ply(tmp_path / "t.ply", verts, faces=_TWO_TRIANGLES, uv=uv)
    positions, colors = _points(points_to_glb(src))
    assert np.array_equal(positions, verts)
    assert colors is None


def test_by_default_a_cloud_is_cut_to_200_000_points_chosen_with_seed_0(tmp_path):
    verts = _eighths(200_001)
    rgba = (np.arange(4 * 200_001) % 256).astype(np.uint8).reshape(-1, 4)
    positions, colors = _points(points_to_glb(_ply(tmp_path / "big.ply", verts, colors=rgba)))
    idx = np.random.RandomState(0).choice(200_001, size=200_000, replace=False)
    assert np.array_equal(positions, verts[idx])
    assert np.array_equal(colors, rgba[idx])


def test_a_cloud_over_the_cap_keeps_the_seeded_choice_of_points_and_their_colours(tmp_path):
    verts = _eighths(6)
    src = _ply(tmp_path / "c.ply", verts, colors=_RGBA)
    for seed, kwargs in ((0, {}), (0, {"seed": 0}), (5, {"seed": 5}), (7, {"seed": 7})):
        idx = np.random.RandomState(seed).choice(6, size=3, replace=False)
        positions, colors = _points(points_to_glb(src, max_points=3, **kwargs))
        assert np.array_equal(positions, verts[idx]), (seed, kwargs)
        assert np.array_equal(colors, _RGBA[idx]), (seed, kwargs)
    # The seeds above choose different points, so a seed that is dropped cannot pass for one.
    chosen = {tuple(np.random.RandomState(s).choice(6, size=3, replace=False)) for s in (0, 5, 7)}
    assert len(chosen) == 3


def test_a_cloud_at_the_cap_keeps_every_point_in_order(tmp_path):
    verts = _eighths(6)
    positions, colors = _points(points_to_glb(_ply(tmp_path / "c.ply", verts), max_points=6))
    assert np.array_equal(positions, verts)
    assert colors is None


def test_up_axis_z_maps_x_y_z_to_x_z_minus_y_about_the_bounding_box_centre(tmp_path):
    verts = np.array([[0, 0, 0], [1, 2, 4], [3, 1, 2]], dtype=float) / 8
    lo, hi = np.array([0, 0, -2]) / 8, np.array([3, 4, 0]) / 8  # bounds of (x, z, -y)
    expect = np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]]) - (lo + hi) / 2
    positions, _ = _points(points_to_glb(_ply(tmp_path / "z.ply", verts), up_axis="z"))
    assert np.array_equal(positions, expect)
    as_is, _ = _points(points_to_glb(_ply(tmp_path / "n.ply", verts)))
    assert np.array_equal(as_is, verts)


def test_a_file_with_no_vertices_is_refused_by_name_and_one_vertex_is_enough(tmp_path):
    empty = _ply(tmp_path / "empty.ply", np.empty((0, 3)))
    with pytest.raises(PointsConvertError) as refused:
        points_to_glb(empty)
    assert str(refused.value) == f"{empty}: no vertices, nothing to render"

    one = np.array([[1, 2, 3]]) / 8
    positions, colors = _points(points_to_glb(_ply(tmp_path / "one.ply", one)))
    assert np.array_equal(positions, one)
    assert colors is None


def test_a_flat_drawing_is_refused_as_no_point_cloud_and_a_cloud_still_converts(tmp_path):
    """trimesh reads a DXF as a 2-D Path2D: vertices with two columns, no colours and no
    `visual` at all. It must reach the (N,3) check and be refused with the module's error, not
    leak an AttributeError from the colour lookup on the way."""
    drawing = tmp_path / "line.dxf"
    drawing.write_text(
        "0\nSECTION\n2\nENTITIES\n0\nLINE\n8\n0\n"
        "10\n0.0\n20\n0.0\n30\n0.0\n11\n1.0\n21\n2.0\n31\n0.0\n0\nENDSEC\n0\nEOF\n"
    )
    with pytest.raises(PointsConvertError) as refused:
        points_to_glb(str(drawing))
    assert str(refused.value) == "expected an (N,3) vertex array, got shape (2, 2)"

    verts = _eighths(2)
    positions, colors = _points(points_to_glb(_ply(tmp_path / "c.ply", verts)))
    assert np.array_equal(positions, verts)
    assert colors is None
