"""Regressions beside the three audit xfails fixed together (mesh_subject, points_convert,
hero_points); the audit tests themselves stay in test_audit_apimisuse.py and
test_audit_numerics.py.

- `hero_points.mesh_arrays` read `meshes[]` and never walked the scene's node tree, so every
  node transform was dropped and a mesh two nodes place was read once. The audit test covers
  one translated root; these cover a nested parent, TRS order, instancing and a malformed
  node graph, each beside a mesh that reads.
- `points_convert.array_to_glb` compared `up_axis` with "z" alone and read every other value
  as None; "y" (glTF's own up) is still accepted, anything else is refused.
- `mesh_subject._rewrite_without` copied over an existing backup; the scenery strip shares it.
"""

from __future__ import annotations

import json
import re
import struct

import numpy as np
import pytest
import trimesh

from app import hero_points as hp

# One triangle at (0,0,0), (1,0,0), (0,1,0).
_TRI = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
_BIN = struct.pack("<9f", *(v for r in _TRI for v in r))


def _glb(nodes: list | None, scenes: list | None = None) -> bytes:
    js: dict = {
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
        "bufferViews": [{"byteOffset": 0}],
    }
    if nodes is not None:
        js["nodes"] = nodes
    if scenes is not None:
        js["scenes"], js["scene"] = scenes, 0
    body = json.dumps(js).encode()
    body += b" " * (-len(body) % 4)
    return (
        struct.pack("<III", 0x46546C67, 2, 28 + len(body) + len(_BIN))
        + struct.pack("<II", len(body), 0x4E4F534A)
        + body
        + struct.pack("<II", len(_BIN), 0x004E4942)
        + _BIN
    )


def test_a_document_without_nodes_reads_each_mesh_as_defined():
    # Control: hand-packed GLBs with no scene graph read exactly as before.
    p, t = hp.mesh_arrays(_glb(None))
    assert p.tolist() == _TRI and t.tolist() == [[0, 1, 2]]


def test_a_child_node_composes_its_parent_transform():
    nodes = [
        {"children": [1], "translation": [10.0, 0.0, 0.0]},
        {"mesh": 0, "scale": [2.0, 2.0, 2.0]},
    ]
    p, _ = hp.mesh_arrays(_glb(nodes, [{"nodes": [0]}]))
    assert p.tolist() == [[10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [10.0, 2.0, 0.0]]


def test_trs_applies_scale_then_rotation_then_translation():
    # 90 degrees about +Z: (x, y) -> (-y, x). Scale x by 3 first, then turn, then move up 5.
    h = float(np.sqrt(0.5))
    node = {"mesh": 0, "scale": [3.0, 1.0, 1.0], "rotation": [0.0, 0.0, h, h]}
    node["translation"] = [0.0, 0.0, 5.0]
    p, _ = hp.mesh_arrays(_glb([node], [{"nodes": [0]}]))
    assert np.allclose(p, [[0, 0, 5], [0, 3, 5], [-1, 0, 5]], atol=1e-12)


def test_a_mesh_two_nodes_place_is_read_at_both_places():
    nodes = [{"mesh": 0}, {"mesh": 0, "translation": [0.0, 0.0, 7.0]}]
    p, t = hp.mesh_arrays(_glb(nodes, [{"nodes": [0, 1]}]))
    assert p.tolist() == _TRI + [[x, y, 7.0] for x, y, _ in _TRI]
    assert t.tolist() == [[0, 1, 2], [3, 4, 5]]


def test_without_scenes_the_parentless_nodes_are_the_roots():
    nodes = [{"mesh": 0, "translation": [1.0, 0.0, 0.0]}, {"children": [0]}]
    p, _ = hp.mesh_arrays(_glb(nodes))
    assert p[:, 0].tolist() == [1.0, 2.0, 1.0]  # read once, through node 0 only


def test_a_trimesh_scene_with_a_rotated_part_comes_back_in_scene_space():
    scene = trimesh.Scene()
    scene.add_geometry(
        trimesh.creation.box(extents=(1.0, 1.0, 4.0)),
        node_name="n",
        geom_name="g",
        transform=trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)),
    )
    p, _ = hp.mesh_arrays(scene.export(file_type="glb"))
    # The 4-long Z extent lies along Y once turned about X.
    assert np.allclose(p.max(0) - p.min(0), [1.0, 4.0, 1.0])


@pytest.mark.parametrize(
    "nodes,scenes,message",
    [
        ([{"mesh": 0, "children": [0]}], [{"nodes": [0]}], "nodes [0] lie on a cycle"),
        ([{"mesh": 0}], [{"nodes": [0, 0]}], "nodes[0] is reached twice"),
        # A cycle no root reaches: the walk never enters it, so only a check of the whole
        # graph sees it (review of #508). With no scenes, and with a scene that skips it.
        ([{"mesh": 0}, {"children": [2]}, {"children": [1], "mesh": 0}], None, "nodes [1, 2]"),
        ([{"mesh": 0, "children": [1]}, {"children": [0]}], None, "nodes [0, 1] lie on a cycle"),
        ([{"mesh": 0}, {"children": [2]}, {"children": [1]}], [{"nodes": [0]}], "nodes [1, 2]"),
        (
            [{"children": [2]}, {"children": [2]}, {"mesh": 0}],
            None,
            "nodes[2] is a child of nodes[0] and nodes[1]",
        ),
        ([{"mesh": 0, "matrix": [1.0] * 15}], [{"nodes": [0]}], "nodes[0].matrix is not 16"),
        ([{"mesh": 0, "translation": [1, "x", 0]}], [{"nodes": [0]}], "translation is not 3"),
        ([{"mesh": 3}], [{"nodes": [0]}], "nodes[0].mesh 3 is not an index"),
        ([{"mesh": 0, "children": [5]}], [{"nodes": [0]}], "nodes[0].children[0] 5"),
        ([{"mesh": 0}], [{"nodes": [2]}], "scenes[0].nodes[0] 2"),
    ],
)
def test_a_malformed_node_graph_is_a_malformed_glb(nodes, scenes, message):
    assert len(hp.mesh_arrays(_glb([{"mesh": 0}], [{"nodes": [0]}]))[0]) == 3  # control
    with pytest.raises(hp.MalformedGLB, match=re.escape(message)):
        hp.mesh_arrays(_glb(nodes, scenes))


# --- points_convert.array_to_glb: up_axis -------------------------------------------------


@pytest.mark.parametrize("bad", ["Z", "x", "", 2, ["z"]])
def test_array_to_glb_refuses_an_up_axis_it_does_not_handle(bad):
    from app.points_convert import PointsConvertError, array_to_glb

    verts = np.random.RandomState(1).uniform(0, 1, size=(20, 3))
    for ok in (None, "y", "z"):  # control
        assert array_to_glb(verts, up_axis=ok)[:4] == b"glTF"
    with pytest.raises(PointsConvertError) as err:
        array_to_glb(verts, up_axis=bad)
    assert str(err.value) == f"up_axis must be None, 'y' or 'z', got {bad!r}"


# --- mesh_subject: the scenery strip shares the backup -------------------------------------


def test_a_second_scenery_strip_keeps_the_first_backup(tmp_path):
    from app import mesh_subject

    def scene_with(*names):
        s = trimesh.Scene()
        s.add_geometry(trimesh.creation.icosphere(subdivisions=2), geom_name="Body")
        for n in names:
            plane = trimesh.creation.box(extents=(4.0, 0.01, 4.0))
            s.add_geometry(plane, geom_name=n)
        return s

    glb, bak = tmp_path / "m.glb", tmp_path / "bak"
    scene_with("Plane").export(str(glb))
    first = mesh_subject.strip_scenery_from_glb(glb, apply=True, backup_dir=bak)
    assert first["action"] == "stripped"  # control
    original = (bak / "m.glb").read_bytes()
    # A new floor arrives (a re-generated file under the same name) and is stripped too.
    scene_with("Ground").export(str(glb))
    assert mesh_subject.strip_scenery_from_glb(glb, apply=True, backup_dir=bak)["action"] == (
        "stripped"
    )
    assert (bak / "m.glb").read_bytes() == original
