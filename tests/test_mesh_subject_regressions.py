"""Regression tests for ``app.mesh_subject`` found by the 2026-12-15 module review.

Each test below failed on the code before its fix and sits beside a positive
control that the valid path still works:

* a line primitive (``Path3D``) anywhere in a scene, or an empty mesh, crashed
  ``_world_bounds_by_geom`` with ``AttributeError``, so ``commission.run_bpy``
  logged a "scenery strip failed" and the floor stayed in the output;
* a flat point cloud named like scenery crashed the face-count check;
* a mesh no node places counted as kept geometry, so the floor under it was
  stripped and the file rendered nothing (the "never empty the scene" rule);
* the scenery regex let ``Plane\\n`` (``$`` matches before a final newline)
  and Unicode case-folds / digits (``ſoil``, ``Plane.١``) through;
* ``strip_named_geometry_from_glb`` iterated a ``str`` of names one character
  at a time, and reported a duplicated name twice;
* ``_rewrite_without`` left its ``.glb.tmp`` behind when the export or the
  verifying reload raised.

trimesh on ``tmp_path`` GLBs only: no Blender, no subprocess, no network.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from app import mesh_subject


def _quad(x0, x1, z0, z1, y=0.0) -> trimesh.Trimesh:
    return trimesh.Trimesh(
        vertices=[[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )


def _named(**geoms) -> trimesh.Scene:
    s = trimesh.Scene()
    for name, geom in geoms.items():
        s.add_geometry(geom, geom_name=name)
    return s


def _whisker() -> trimesh.path.Path3D:
    """A single line segment, as trimesh loads a glTF LINES primitive."""
    return trimesh.load_path(np.array([[[-0.5, 0.0, 0.0], [0.5, 1.0, 0.0]]]))


def _flat_points(half: float = 3.0) -> trimesh.PointCloud:
    """A flat horizontal square of points, as trimesh loads a glTF POINTS primitive."""
    return trimesh.PointCloud(
        [[-half, 0, -half], [half, 0, -half], [half, 0, half], [-half, 0, half]]
    )


def _on_disk(path) -> dict:
    loaded = trimesh.load(str(path), file_type="glb", force="scene")
    return {k: type(v).__name__ for k, v in loaded.geometry.items()}


# --- non-triangle geometry --------------------------------------------------------


def test_a_line_primitive_does_not_stop_the_floor_strip(tmp_path):
    glb = tmp_path / "whiskered.glb"
    _named(
        Body=trimesh.creation.icosphere(radius=1.0),
        Plane=_quad(-3, 3, -3, 3),
        Whisker=_whisker(),
    ).export(str(glb))
    # The file really loads with a Path3D in it: this is what a GLB with loose
    # edges (a LINES primitive) gives trimesh.
    assert _on_disk(glb) == {"Body": "Trimesh", "Plane": "Trimesh", "Whisker": "Path3D"}

    loaded = trimesh.load(str(glb), force="scene")
    assert mesh_subject.scenery_plane_names(loaded) == ["Plane"]
    assert mesh_subject.strip_scenery_from_glb(glb, apply=True) == {
        "file": "whiskered.glb",
        "action": "stripped",
        "stripped": ["Plane"],
        "kept": 2,
    }
    assert _on_disk(glb) == {"Body": "Trimesh", "Whisker": "Path3D"}


def test_a_line_primitive_named_like_scenery_is_not_a_floor():
    # A flat horizontal line drawing named Plane spanning the scene has no
    # faces: it is not a slab, so it is never a candidate.
    flat_line = trimesh.load_path(np.array([[[-3.0, 0.0, -3.0], [3.0, 0.0, 3.0]]]))
    s = _named(Body=trimesh.creation.icosphere(radius=1.0), Plane=flat_line)
    assert mesh_subject.scenery_plane_names(s) == []
    # Positive control: a real floor beside it still goes.
    s.add_geometry(_quad(-3, 3, -3, 3, y=-1.0), geom_name="Ground")
    assert mesh_subject.scenery_plane_names(s) == ["Ground"]


def test_a_flat_point_cloud_named_like_scenery_is_not_a_floor():
    s = _named(Body=trimesh.creation.icosphere(radius=1.0), Plane=_flat_points())
    assert mesh_subject.scenery_plane_names(s) == []
    s.add_geometry(_quad(-3, 3, -3, 3, y=-1.0), geom_name="Soil")
    assert mesh_subject.scenery_plane_names(s) == ["Soil"]


def test_an_empty_mesh_in_the_scene_does_not_stop_the_floor_strip():
    s = _named(
        Body=trimesh.creation.icosphere(radius=1.0),
        Plane=_quad(-3, 3, -3, 3),
        Empty=trimesh.Trimesh(),
    )
    assert "Empty" in s.geometry
    assert mesh_subject.scenery_plane_names(s) == ["Plane"]


def test_an_empty_mesh_is_not_what_is_kept():
    # Stripping the floor would leave only a mesh with no vertices: nothing
    # renders, so this is the "never empty the scene" refusal.
    s = _named(Plane=_quad(-3, 3, -3, 3), Empty=trimesh.Trimesh())
    assert mesh_subject.scenery_plane_names(s) == []


# --- geometry no node places --------------------------------------------------------


def _floor_with_unplaced_body() -> trimesh.Scene:
    s = _named(Plane=_quad(-3, 3, -3, 3))
    s.geometry["Body"] = trimesh.creation.icosphere(radius=1.0)  # in the file, on no node
    return s


def test_an_unplaced_mesh_does_not_count_as_kept_by_the_classifier(tmp_path):
    glb = tmp_path / "unplaced.glb"
    _floor_with_unplaced_body().export(str(glb))
    before = glb.read_bytes()
    loaded = trimesh.load(str(glb), force="scene")
    # The GLB really holds a mesh no node references.
    assert set(loaded.geometry) == {"Plane", "Body"}
    assert {loaded.graph[n][1] for n in loaded.graph.nodes_geometry} == {"Plane"}

    assert mesh_subject.scenery_plane_names(loaded) == []
    assert mesh_subject.strip_scenery_from_glb(glb, apply=True) == {
        "file": "unplaced.glb",
        "action": "skip_no_scenery",
    }
    assert glb.read_bytes() == before


def test_an_unplaced_mesh_does_not_count_as_kept_by_the_named_strip(tmp_path):
    glb = tmp_path / "unplaced.glb"
    _floor_with_unplaced_body().export(str(glb))
    before = glb.read_bytes()
    assert mesh_subject.strip_named_geometry_from_glb(glb, ["Plane"], apply=True) == {
        "file": "unplaced.glb",
        "action": "skip_would_empty",
        "stripped": ["Plane"],
    }
    assert glb.read_bytes() == before


def test_a_placed_body_beside_an_unplaced_mesh_still_lets_the_floor_go(tmp_path):
    s = _floor_with_unplaced_body()
    s.add_geometry(trimesh.creation.icosphere(radius=1.0), geom_name="Cap")
    glb = tmp_path / "placed.glb"
    s.export(str(glb))
    assert mesh_subject.scenery_plane_names(trimesh.load(str(glb), force="scene")) == ["Plane"]
    res = mesh_subject.strip_named_geometry_from_glb(glb, ["Plane"], apply=False)
    assert res == {"file": "placed.glb", "action": "would_strip", "stripped": ["Plane"], "kept": 2}


# --- the scenery name pattern ------------------------------------------------------------


@pytest.mark.parametrize("name", ["Plane\n", "Soil.001\n", "ſoil", "Plane.١٢"])
def test_scenery_name_must_be_exactly_an_ascii_scenery_word(name):
    s = _named(Body=trimesh.creation.icosphere(radius=1.0))
    s.add_geometry(_quad(-3, 3, -3, 3), geom_name=name)
    assert list(s.geometry) == ["Body", name]
    assert mesh_subject.scenery_plane_names(s) == []


@pytest.mark.parametrize("name", ["Plane", "PLANE.001", "soil", "Terrain.12", "dirt"])
def test_scenery_names_still_match(name):
    s = _named(Body=trimesh.creation.icosphere(radius=1.0))
    s.add_geometry(_quad(-3, 3, -3, 3), geom_name=name)
    assert mesh_subject.scenery_plane_names(s) == [name]


# --- strip_named_geometry_from_glb's names --------------------------------------------


def _letters_scene(tmp_path):
    glb = tmp_path / "letters.glb"
    _named(
        Body=trimesh.creation.icosphere(radius=1.0),
        B=trimesh.creation.box((0.2, 0.2, 0.2)),
        Plinth=trimesh.creation.box((3.0, 0.5, 3.0)),
    ).export(str(glb))
    return glb


def test_strip_named_refuses_a_bare_string_of_names(tmp_path):
    # "Body" iterated as B, o, d, y would strip the geometry named "B".
    glb = _letters_scene(tmp_path)
    before = glb.read_bytes()
    for names in ("Body", b"Body"):
        with pytest.raises(TypeError, match="names must be a collection of geometry names"):
            mesh_subject.strip_named_geometry_from_glb(glb, names, apply=True)
    assert glb.read_bytes() == before
    # Positive control: the same name in a list strips that geometry only.
    assert mesh_subject.strip_named_geometry_from_glb(glb, ["Plinth"], apply=True) == {
        "file": "letters.glb",
        "action": "stripped",
        "stripped": ["Plinth"],
        "kept": 2,
    }
    assert set(_on_disk(glb)) == {"Body", "B"}


def test_strip_named_reports_a_repeated_name_once(tmp_path):
    glb = _letters_scene(tmp_path)
    strip = mesh_subject.strip_named_geometry_from_glb
    assert strip(glb, ["Plinth", "B", "Plinth"], apply=False) == {
        "file": "letters.glb",
        "action": "would_strip",
        "stripped": ["Plinth", "B"],
        "kept": 1,
    }
    assert strip(glb, ("Plinth", "Plinth"), apply=True) == {
        "file": "letters.glb",
        "action": "stripped",
        "stripped": ["Plinth"],
        "kept": 2,
    }
    assert set(_on_disk(glb)) == {"Body", "B"}


def test_strip_named_accepts_any_iterable_of_names(tmp_path):
    glb = _letters_scene(tmp_path)
    res = mesh_subject.strip_named_geometry_from_glb(glb, (n for n in ["Plinth"]), apply=False)
    assert res == {
        "file": "letters.glb",
        "action": "would_strip",
        "stripped": ["Plinth"],
        "kept": 2,
    }


# --- _rewrite_without's temp file -------------------------------------------------------


def _floor_glb(tmp_path):
    path = tmp_path / "spec.glb"
    _named(Body=trimesh.creation.icosphere(radius=1.0), Plane=_quad(-3, 3, -3, 3)).export(str(path))
    return path, path.read_bytes()


def test_rewrite_without_removes_its_temp_file_when_the_reload_raises(tmp_path, monkeypatch):
    path, before = _floor_glb(tmp_path)
    scene = trimesh.load(str(path), force="scene")

    def unreadable(*a, **kw):
        raise ValueError("not a GLB trimesh can read")

    monkeypatch.setattr(mesh_subject.trimesh, "load", unreadable)
    with pytest.raises(ValueError, match="not a GLB trimesh can read"):
        mesh_subject._rewrite_without(path, scene, ["Plane"], ["Body"], None)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["spec.glb"]
    assert path.read_bytes() == before


def test_rewrite_without_removes_its_temp_file_when_the_export_raises(tmp_path):
    path, before = _floor_glb(tmp_path)
    scene = trimesh.load(str(path), force="scene")
    real_export = scene.export

    def half_written(file_obj, **kw):
        with open(file_obj, "wb") as fh:
            fh.write(real_export(file_type="glb")[:20])
        raise OSError(28, "No space left on device")

    scene.export = half_written
    with pytest.raises(OSError, match="No space left on device"):
        mesh_subject._rewrite_without(path, scene, ["Plane"], ["Body"], None)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["spec.glb"]
    assert path.read_bytes() == before


def test_rewrite_without_still_lands_a_good_rewrite(tmp_path):
    path, _ = _floor_glb(tmp_path)
    scene = trimesh.load(str(path), force="scene")
    mesh_subject._rewrite_without(path, scene, ["Plane"], ["Body"], None)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["spec.glb"]
    assert set(_on_disk(path)) == {"Body"}
