"""`commission.is_valid_mesh`, the check that decides whether a commissioned run built a mesh.

Its two tests read "the box has some vertices and faces" and "an empty or missing file is not
valid", so 12 of its 42 mutants survived the nightly (#195) and mutmut: the threshold on the counts,
the `force="scene"` load and the zero-byte check could all change unseen. Each test here compares
the whole returned pair with a literal.

The GLBs are built in the test: with trimesh (a box is 8 vertices and 12 faces, an icosphere of one
subdivision 42 and 80), or byte by byte where trimesh will not write the shape (a triangle list
with no indices in it, a single degenerate face). No test needs Blender, a GPU or the network.

Three mutants are equivalent: `getattr(scene, "geometry", None)` and `getattr(scene, "geometry")`
differ only for an object with no `.geometry`, and a load forced to a scene always returns a
`Scene`; `vertices >= 0` differs only for faces with no vertex to index, which no loaded mesh has.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import trimesh

from app import commission

_BOX = trimesh.creation.box().export(file_type="glb")


def _scene(**geometry) -> bytes:
    scene = trimesh.Scene()
    for name, geom in geometry.items():
        scene.add_geometry(geom, geom_name=name)
    return scene.export(file_type="glb")


def _no_geometry() -> bytes:
    """A well-formed GLB whose scene holds no mesh: what a script that built nothing exports."""
    doc = json.dumps({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}]}).encode()
    doc += b" " * (-len(doc) % 4)
    header = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(doc))
    return header + struct.pack("<I4s", len(doc), b"JSON") + doc


def _primitive_glb(positions, indices) -> bytes:
    """A GLB of one TRIANGLES primitive with exactly these positions and indices."""
    pos = np.asarray(positions, dtype=np.float32).tobytes()
    idx = np.asarray(indices, dtype=np.uint16).tobytes()
    pos_padded = pos + b"\0" * (-len(pos) % 4)
    binary = pos_padded + idx + b"\0" * (-len(idx) % 4)
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(positions),
                "type": "VEC3",
                "min": np.min(positions, axis=0).tolist(),
                "max": np.max(positions, axis=0).tolist(),
            },
            {"bufferView": 1, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
            {"buffer": 0, "byteOffset": len(pos_padded), "byteLength": len(idx)},
        ],
        "buffers": [{"byteLength": len(binary)}],
    }
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    chunks = struct.pack("<I4s", len(text), b"JSON") + text
    chunks += struct.pack("<I4s", len(binary), b"BIN\0") + binary
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


_TRIANGLE = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]


def test_one_box_is_valid_with_its_exact_counts(tmp_path):
    p = tmp_path / "box.glb"
    p.write_bytes(_BOX)

    assert commission.is_valid_mesh(p) == (True, {"meshes": 1, "vertices": 8, "faces": 12})


def test_a_path_given_as_a_string_is_read_the_same(tmp_path):
    p = tmp_path / "box.glb"
    p.write_bytes(_BOX)

    assert commission.is_valid_mesh(str(p)) == (True, {"meshes": 1, "vertices": 8, "faces": 12})


def test_every_mesh_in_the_scene_is_counted_and_summed(tmp_path):
    """Loaded as a scene, not merged: two meshes stay two, and their counts add up."""
    p = tmp_path / "two.glb"
    p.write_bytes(
        _scene(Box=trimesh.creation.box(), Ball=trimesh.creation.icosphere(subdivisions=1))
    )

    assert commission.is_valid_mesh(p) == (True, {"meshes": 2, "vertices": 50, "faces": 92})


def test_a_single_triangle_is_enough(tmp_path):
    p = tmp_path / "tri.glb"
    p.write_bytes(_primitive_glb(_TRIANGLE, [0, 1, 2]))

    assert commission.is_valid_mesh(p) == (True, {"meshes": 1, "vertices": 3, "faces": 1})


def test_vertices_with_no_faces_are_not_valid(tmp_path):
    """A triangle list whose index list is empty loads as three vertices and no faces."""
    p = tmp_path / "no_faces.glb"
    p.write_bytes(_primitive_glb(_TRIANGLE, []))
    good = tmp_path / "tri.glb"
    good.write_bytes(_primitive_glb(_TRIANGLE, [0, 1, 2]))

    assert commission.is_valid_mesh(p) == (False, {"meshes": 1, "vertices": 3, "faces": 0})
    assert commission.is_valid_mesh(good) == (True, {"meshes": 1, "vertices": 3, "faces": 1})


def test_faces_are_counted_not_judged(tmp_path):
    """One vertex and one face (a degenerate, zero-area triangle) passes: the check counts what was
    built, it does not measure it."""
    p = tmp_path / "degenerate.glb"
    p.write_bytes(_primitive_glb([[0, 0, 0]], [0, 0, 0]))

    assert commission.is_valid_mesh(p) == (True, {"meshes": 1, "vertices": 1, "faces": 1})


def test_a_glb_with_no_geometry_loads_but_is_not_valid_and_says_so(tmp_path):
    """It loaded, so it reports zero of everything (not the empty dict of a load failure)."""
    p = tmp_path / "nothing.glb"
    p.write_bytes(_no_geometry())
    good = tmp_path / "box.glb"
    good.write_bytes(_BOX)

    assert commission.is_valid_mesh(p) == (False, {"meshes": 0, "vertices": 0, "faces": 0})
    assert commission.is_valid_mesh(good) == (True, {"meshes": 1, "vertices": 8, "faces": 12})


def test_a_missing_file_is_not_valid_and_reports_nothing(tmp_path):
    good = tmp_path / "box.glb"
    good.write_bytes(_BOX)

    assert commission.is_valid_mesh(tmp_path / "nope.glb") == (False, {})
    assert commission.is_valid_mesh(good) == (True, {"meshes": 1, "vertices": 8, "faces": 12})


def test_an_empty_file_is_not_valid_and_is_never_handed_to_the_loader(tmp_path, monkeypatch):
    """A zero-byte file is refused before it is loaded: the loader is not called for it."""
    empty = tmp_path / "empty.glb"
    empty.write_bytes(b"")
    good = tmp_path / "box.glb"
    good.write_bytes(_BOX)
    loaded = []
    real_load = trimesh.load

    def recording_load(path, **kwargs):
        loaded.append((path, kwargs))
        return real_load(path, **kwargs)

    monkeypatch.setattr(commission.trimesh, "load", recording_load)

    assert commission.is_valid_mesh(empty) == (False, {})
    assert loaded == []
    assert commission.is_valid_mesh(good) == (True, {"meshes": 1, "vertices": 8, "faces": 12})
    assert loaded == [(str(good), {"force": "scene"})]


def test_a_file_that_does_not_parse_is_not_valid_and_reports_nothing(tmp_path):
    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"glTF this is not a GLB")
    good = tmp_path / "box.glb"
    good.write_bytes(_BOX)

    assert commission.is_valid_mesh(bad) == (False, {})
    assert commission.is_valid_mesh(good) == (True, {"meshes": 1, "vertices": 8, "faces": 12})


# --- points and lines are not meshes ---------------------------------------------------------
#
# A GLB can hold POINTS and LINES primitives besides triangles; trimesh loads them as a PointCloud
# and a Path3D, neither of which has faces. is_valid_mesh read `.faces` off every geometry, so
# such a file raised AttributeError out of the mesh check instead of being measured. Under
# run_batch that exception was taken for a dispatch failure: no row, counted "dispatch_failed",
# and the cell billed again on the next run.

_POINTS = trimesh.PointCloud([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
_LINES = trimesh.load_path(np.array([[[0, 0, 0], [1, 0, 0]], [[1, 0, 0], [1, 1, 0]]], dtype=float))


def test_a_glb_of_only_points_or_lines_is_not_a_mesh(tmp_path):
    points = tmp_path / "points.glb"
    points.write_bytes(_scene(Points=_POINTS))
    lines = tmp_path / "lines.glb"
    lines.write_bytes(_scene(Lines=_LINES))
    box = tmp_path / "box.glb"
    box.write_bytes(_BOX)

    assert commission.is_valid_mesh(points) == (False, {"meshes": 0, "vertices": 0, "faces": 0})
    assert commission.is_valid_mesh(lines) == (False, {"meshes": 0, "vertices": 0, "faces": 0})
    assert commission.is_valid_mesh(box) == (True, {"meshes": 1, "vertices": 8, "faces": 12})


def test_points_and_lines_beside_a_mesh_are_left_out_of_its_counts(tmp_path):
    p = tmp_path / "mixed.glb"
    p.write_bytes(_scene(Points=_POINTS, Box=trimesh.creation.box(), Lines=_LINES))

    assert commission.is_valid_mesh(p) == (True, {"meshes": 1, "vertices": 8, "faces": 12})
