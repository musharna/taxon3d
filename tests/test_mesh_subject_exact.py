"""Exact-value tests for every function in ``app.mesh_subject`` (#195).

``tests/test_mesh_subject.py`` checks the classifier's verdicts on whole,
realistic scenes. These tests pin each step: the world bounds a geometry gets
when it is placed more than once, the footprint and flatness arithmetic on
boxes whose every coordinate differs, each threshold at its edge, and every
key of the status dicts the two strip entry points return, each refusal beside
an input that goes through.

Everything here is trimesh on in-memory or ``tmp_path`` GLBs: no Blender, no
subprocess, no network.
"""

from __future__ import annotations

import os

import numpy as np
import trimesh

from app import mesh_subject


def _bounds(lo, hi):
    return (np.array(lo, dtype=float), np.array(hi, dtype=float))


def _as_lists(world: dict) -> dict:
    return {k: (lo.tolist(), hi.tolist()) for k, (lo, hi) in world.items()}


# --- _world_bounds_by_geom ---------------------------------------------------


def test_world_bounds_unions_every_node_that_places_the_same_geometry():
    # One 2x4x6 box placed twice. Each axis takes its low end from one
    # placement and its high end from the other, so the union needs both the
    # min of the lows and the max of the highs.
    box = trimesh.creation.box((2.0, 4.0, 6.0))
    s = trimesh.Scene()
    s.add_geometry(
        box,
        geom_name="Box",
        node_name="a",
        transform=trimesh.transformations.translation_matrix([10.0, 0.0, 0.0]),
    )
    # A second node referencing the SAME geometry (an instance, as a GLB with
    # two nodes on one mesh loads); add_geometry would copy it under a new name.
    s.graph.update(
        frame_to="b",
        frame_from=s.graph.base_frame,
        geometry="Box",
        matrix=trimesh.transformations.translation_matrix([-5.0, 1.0, 2.0]),
    )
    assert sorted(s.graph.nodes_geometry) == ["a", "b"]
    assert {s.graph[n][1] for n in s.graph.nodes_geometry} == {"Box"}

    assert _as_lists(mesh_subject._world_bounds_by_geom(s)) == {
        "Box": ([-6.0, -2.0, -3.0], [11.0, 3.0, 5.0]),
    }


def test_world_bounds_of_a_single_placement_apply_its_transform():
    # A 2x2x2 cube turned 90 degrees about X and moved: the world box is its
    # own, not the local one, and each geometry gets its own entry.
    turn = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    turn[:3, 3] = [3.0, -4.0, 7.0]
    s = trimesh.Scene()
    s.add_geometry(trimesh.creation.box((2.0, 8.0, 0.5)), geom_name="Slab", transform=turn)
    s.add_geometry(trimesh.creation.box((1.0, 1.0, 1.0)), geom_name="Cube")

    world = _as_lists(mesh_subject._world_bounds_by_geom(s))
    assert set(world) == {"Slab", "Cube"}
    assert world["Cube"] == ([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
    lo, hi = world["Slab"]
    # Rotating 90 degrees about X swaps the Y (8) and Z (0.5) extents.
    assert np.allclose(lo, [2.0, -4.25, 3.0]) and np.allclose(hi, [4.0, -3.75, 11.0])


# --- _footprint ---------------------------------------------------------------


def test_footprint_is_x_extent_times_z_extent():
    # Every coordinate differs, so reading Y for X (or the wrong end) shows.
    assert mesh_subject._footprint(_bounds([1.0, 2.0, 3.0], [5.0, 11.0, 17.0])) == 56.0
    assert mesh_subject._footprint(_bounds([-2.0, 0.0, -1.0], [2.0, 9.0, 0.5])) == 6.0


# --- _is_flat_horizontal --------------------------------------------------------


def test_is_flat_horizontal_reads_each_axis_from_its_own_coordinates():
    # x=10, y=0.5, z=8 three times over, offset so that reading Y's low or
    # high end for X's (or adding the Y ends) gives a different box.
    flat = mesh_subject._is_flat_horizontal
    assert flat(_bounds([-3.0, 5.0, 2.0], [7.0, 5.5, 10.0])) is True
    assert flat(_bounds([2.0, -10.0, 0.0], [12.0, -9.5, 8.0])) is True
    assert flat(_bounds([0.0, 20.0, 0.0], [10.0, 20.5, 8.0])) is True


def test_is_flat_horizontal_refuses_a_box_with_no_width_on_one_horizontal_axis():
    flat = mesh_subject._is_flat_horizontal
    # Zero X extent (a line along Z): no area, so not a floor.
    assert flat(_bounds([1.0, 1.0, 1.0], [1.0, 1.0, 5.0])) is False
    assert flat(_bounds([1.0, 1.0, 1.0], [5.0, 1.0, 1.0])) is False
    # The same line given width on X is a floor.
    assert flat(_bounds([1.0, 1.0, 1.0], [5.0, 1.0, 5.0])) is True


def test_is_flat_horizontal_holds_for_a_slab_smaller_than_one_unit():
    # Scale does not matter: a 0.5 x 0.4 slab 0.01 thick is flat.
    assert mesh_subject._is_flat_horizontal(_bounds([0.0, 0.0, 0.0], [0.5, 0.01, 0.4])) is True


def test_is_flat_horizontal_thinnest_axis_edge():
    flat = mesh_subject._is_flat_horizontal
    # Y equal to the narrower horizontal extent still counts as thinnest
    # (0.5 <= 0.5), and 0.5 < 0.10 * 10, so flat.
    assert flat(_bounds([0.0, 0.0, 0.0], [10.0, 0.5, 0.5])) is True
    # Y just past the narrower extent is not thinnest, although it is under
    # 10% of the wider one.
    assert flat(_bounds([0.0, 0.0, 0.0], [10.0, 0.75, 0.5])) is False


def test_is_flat_horizontal_ratio_edge_is_strict():
    flat = mesh_subject._is_flat_horizontal
    # x=10, y=1, z=2: Y is exactly 10% of the wider extent, which is not under it.
    assert flat(_bounds([1.0, 2.0, 3.0], [11.0, 3.0, 5.0])) is False
    # A little thinner and it is.
    assert flat(_bounds([1.0, 2.0, 3.0], [11.0, 2.875, 5.0])) is True


# --- scenery_plane_names --------------------------------------------------------


def _quad(x0, x1, z0, z1, y=0.0) -> trimesh.Trimesh:
    """A flat horizontal quad (2 faces) over [x0, x1] x [z0, z1] at height y."""
    return trimesh.Trimesh(
        vertices=[[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )


def _grid(cells_x: int, cells_z: int, half: float = 3.0) -> trimesh.Trimesh:
    """A flat horizontal grid of 2 * cells_x * cells_z faces, 2*half square."""
    xs = np.linspace(-half, half, cells_x + 1)
    zs = np.linspace(-half, half, cells_z + 1)
    verts = [[x, 0.0, z] for z in zs for x in xs]
    faces = []
    for j in range(cells_z):
        for i in range(cells_x):
            a = j * (cells_x + 1) + i
            b, c, d = a + 1, a + cells_x + 2, a + cells_x + 1
            faces += [[a, b, c], [a, c, d]]
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _box(lo, hi) -> trimesh.Trimesh:
    lo, hi = np.array(lo, dtype=float), np.array(hi, dtype=float)
    return trimesh.creation.box(
        extents=hi - lo, transform=trimesh.transformations.translation_matrix((lo + hi) / 2)
    )


def _named(**geoms) -> trimesh.Scene:
    s = trimesh.Scene()
    for name, geom in geoms.items():
        s.add_geometry(geom, geom_name=name)
    return s


def test_scenery_plane_names_face_cap_is_inclusive():
    body = trimesh.creation.icosphere(radius=1.0)
    at_cap = _grid(10, 10)
    over_cap = _grid(101, 1)
    assert (len(at_cap.faces), len(over_cap.faces)) == (200, 202)
    assert mesh_subject.scenery_plane_names(_named(Body=body, Plane=at_cap)) == ["Plane"]
    assert mesh_subject.scenery_plane_names(_named(Body=body, Plane=over_cap)) == []


def test_scenery_plane_names_strips_two_floors_in_scene_order_but_not_three():
    body = trimesh.creation.icosphere(radius=1.0)
    two = _named(Ground=_quad(-3, 3, -3, 3), Body=body, Plane=_quad(-3, 3, -3, 3, y=-0.5))
    assert mesh_subject.scenery_plane_names(two) == ["Ground", "Plane"]
    three = _named(
        Ground=_quad(-3, 3, -3, 3),
        Body=body,
        Plane=_quad(-3, 3, -3, 3, y=-0.5),
        Soil=_quad(-3, 3, -3, 3, y=-1.0),
    )
    assert mesh_subject.scenery_plane_names(three) == []


def test_scenery_plane_names_measures_the_scene_on_x_and_z():
    # Scene bounds (0, -50, 0)-(4, 0, 4): a tall organism standing on a 4x4
    # floor that covers the whole X*Z footprint (16). Reading Y into the X
    # extent gives 0 or 54 instead of 4, and the floor would be dropped.
    s = _named(Body=_box([1, -50, 1], [3, 0, 3]), Plane=_quad(0, 4, 0, 4))
    assert s.bounds.tolist() == [[0.0, -50.0, 0.0], [4.0, 0.0, 4.0]]
    assert mesh_subject.scenery_plane_names(s) == ["Plane"]


def test_scenery_plane_names_compares_the_floor_with_the_scene_area_not_a_ratio():
    # Scene footprint 4 x 8 = 32; a 2x2 Plane (4) is under half of it, so it is
    # a part of the organism, not a floor. (X / Z would be 0.5, and 4 >= 0.25.)
    s = _named(Body=_box([0, 0, 0], [4, 3, 8]), Plane=_quad(1, 3, 1, 3, y=1.5))
    assert mesh_subject.scenery_plane_names(s) == []
    # The same Plane over the whole footprint is the floor.
    s = _named(Body=_box([0, 0, 0], [4, 3, 8]), Plane=_quad(0, 4, 0, 8))
    assert mesh_subject.scenery_plane_names(s) == ["Plane"]


def test_scenery_plane_names_half_the_scene_footprint_is_enough():
    # Scene footprint 4 x 2 = 8; a Plane over x in [-2, 2], z in [-1, 0] is 4,
    # exactly half: still a floor.
    s = _named(Body=_box([-2, 0, -1], [2, 3, 1]), Plane=_quad(-2, 2, -1, 0))
    assert mesh_subject.scenery_plane_names(s) == ["Plane"]
    # A little under half is not.
    s = _named(Body=_box([-2, 0, -1], [2, 3, 1]), Plane=_quad(-2, 1.875, -1, 0))
    assert mesh_subject.scenery_plane_names(s) == []


def test_scenery_plane_names_strips_a_floor_under_a_scene_smaller_than_one_unit():
    # Scale does not matter: the scene footprint here is 0.64.
    s = _named(Body=trimesh.creation.icosphere(radius=0.2), Plane=_quad(-0.4, 0.4, -0.4, 0.4))
    assert mesh_subject.scenery_plane_names(s) == ["Plane"]


def test_scenery_plane_names_never_names_every_geometry():
    # A floor alone in the scene: stripping it would leave nothing.
    assert mesh_subject.scenery_plane_names(_named(Plane=_quad(-3, 3, -3, 3))) == []
    # Two floors and nothing else: the same.
    both = _named(Plane=_quad(-3, 3, -3, 3), Ground=_quad(-3, 3, -3, 3, y=-1.0))
    assert mesh_subject.scenery_plane_names(both) == []
    # Add the organism and both go.
    both.add_geometry(trimesh.creation.icosphere(radius=1.0), geom_name="Body")
    assert mesh_subject.scenery_plane_names(both) == ["Plane", "Ground"]


# --- _rewrite_without -----------------------------------------------------------


def _floor_scene() -> trimesh.Scene:
    return _named(Body=trimesh.creation.icosphere(radius=1.0), Plane=_quad(-3, 3, -3, 3))


def _write(path, scene=None):
    (scene or _floor_scene()).export(str(path))
    return path.read_bytes()


def _geometry_on_disk(path) -> set:
    return set(trimesh.load(str(path), file_type="glb", force="scene").geometry)


def test_rewrite_without_backs_up_into_a_nested_dir_and_reuses_it(tmp_path):
    backups = tmp_path / "a" / "b" / "bak"  # none of it exists yet
    first, second = tmp_path / "first.glb", tmp_path / "second.glb"
    first_bytes, second_bytes = _write(first), _write(second)

    scene = trimesh.load(str(first), force="scene")
    assert mesh_subject._rewrite_without(first, scene, ["Plane"], ["Body"], str(backups)) is None
    # The dir now exists; a second file backs up into it too.
    scene = trimesh.load(str(second), force="scene")
    mesh_subject._rewrite_without(second, scene, ["Plane"], ["Body"], backups)

    assert sorted(p.name for p in backups.iterdir()) == ["first.glb", "second.glb"]
    assert (backups / "first.glb").read_bytes() == first_bytes
    assert (backups / "second.glb").read_bytes() == second_bytes
    assert _geometry_on_disk(first) == _geometry_on_disk(second) == {"Body"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "first.glb", "second.glb"]


def test_rewrite_without_swaps_a_sibling_temp_file_in_with_os_replace(tmp_path, monkeypatch):
    path = tmp_path / "spec.glb"
    _write(path)
    calls = []
    real_replace = mesh_subject.os.replace

    def spy(src, dst):
        calls.append((src, dst, _geometry_on_disk(src)))
        real_replace(src, dst)

    monkeypatch.setattr(mesh_subject.os, "replace", spy)
    scene = trimesh.load(str(path), force="scene")
    mesh_subject._rewrite_without(path, scene, ["Plane"], ["Body"], None)

    assert calls == [(tmp_path / "spec.glb.tmp", path, {"Body"})]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["spec.glb"]
    assert _geometry_on_disk(path) == {"Body"}


def test_rewrite_without_refuses_a_result_whose_geometry_set_changed(tmp_path):
    path = tmp_path / "spec.glb"
    before = _write(path)

    # Told to keep a geometry that is not there and not the one that is.
    scene = trimesh.load(str(path), force="scene")
    try:
        mesh_subject._rewrite_without(path, scene, ["Plane"], ["Ghost"], None)
    except RuntimeError as e:
        assert str(e) == "spec.glb: kept geometry set changed (-{'Ghost'} +{'Body'})"
    else:
        raise AssertionError("no RuntimeError")
    # Only one side differs.
    scene = trimesh.load(str(path), force="scene")
    try:
        mesh_subject._rewrite_without(path, scene, ["Plane"], ["Body", "Ghost"], None)
    except RuntimeError as e:
        assert str(e) == "spec.glb: kept geometry set changed (-{'Ghost'} +set())"
    else:
        raise AssertionError("no RuntimeError")

    # Neither landed, and neither left its temp file behind.
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["spec.glb"]

    # The rewrite it was asked for goes through.
    scene = trimesh.load(str(path), force="scene")
    mesh_subject._rewrite_without(path, scene, ["Plane"], ["Body"], None)
    assert _geometry_on_disk(path) == {"Body"}


def test_rewrite_without_still_reports_the_set_when_the_temp_file_is_already_gone(
    tmp_path, monkeypatch
):
    # Something else (a cleaner, a second run) removed the temp file between
    # the reload and the cleanup: the error must still be the one that names
    # the geometry, not a FileNotFoundError from the cleanup.
    path = tmp_path / "spec.glb"
    before = _write(path)
    real_load = mesh_subject.trimesh.load

    def load_then_vanish(p, **kw):
        loaded = real_load(p, **kw)
        os.remove(p)
        return loaded

    with monkeypatch.context() as m:
        m.setattr(mesh_subject.trimesh, "load", load_then_vanish)
        scene = real_load(str(path), force="scene")
        try:
            mesh_subject._rewrite_without(path, scene, ["Plane"], ["Ghost"], None)
        except RuntimeError as e:
            assert str(e) == "spec.glb: kept geometry set changed (-{'Ghost'} +{'Body'})"
        else:
            raise AssertionError("no RuntimeError")
    assert path.read_bytes() == before

    # With the temp file left alone, the same rewrite with the right set lands.
    scene = trimesh.load(str(path), force="scene")
    mesh_subject._rewrite_without(path, scene, ["Plane"], ["Body"], None)
    assert _geometry_on_disk(path) == {"Body"}


# --- strip_scenery_from_glb -----------------------------------------------------


def _organism_on_floor() -> trimesh.Scene:
    return _named(
        Body=trimesh.creation.icosphere(radius=1.0),
        Plane=_quad(-3, 3, -3, 3),
        Stem=_box([-0.1, -1.5, -0.1], [0.1, -0.5, 0.1]),
    )


def test_strip_scenery_reports_each_action_whole(tmp_path):
    clean = tmp_path / "clean.glb"
    clean_bytes = _write(clean, _named(Body=trimesh.creation.icosphere(radius=1.0)))
    floor = tmp_path / "floor.glb"
    floor_bytes = _write(floor, _organism_on_floor())
    backups = tmp_path / "bak"

    assert mesh_subject.strip_scenery_from_glb(str(clean), apply=True, backup_dir=backups) == {
        "file": "clean.glb",
        "action": "skip_no_scenery",
    }
    assert clean.read_bytes() == clean_bytes and not backups.exists()

    assert mesh_subject.strip_scenery_from_glb(floor, apply=False, backup_dir=backups) == {
        "file": "floor.glb",
        "action": "would_strip",
        "stripped": ["Plane"],
        "kept": 2,
    }
    assert floor.read_bytes() == floor_bytes and not backups.exists()

    assert mesh_subject.strip_scenery_from_glb(floor, apply=True, backup_dir=backups) == {
        "file": "floor.glb",
        "action": "stripped",
        "stripped": ["Plane"],
        "kept": 2,
    }
    assert _geometry_on_disk(floor) == {"Body", "Stem"}
    assert (backups / "floor.glb").read_bytes() == floor_bytes


def test_strip_scenery_reads_a_single_mesh_file_as_a_scene(tmp_path):
    # force="scene": a file trimesh would otherwise hand back as a bare
    # Trimesh (a one-mesh PLY) is still classified, not an AttributeError.
    solo = tmp_path / "solo.ply"
    trimesh.creation.box((1.0, 1.0, 1.0)).export(str(solo))
    before = solo.read_bytes()
    assert mesh_subject.strip_scenery_from_glb(solo, apply=False) == {
        "file": "solo.ply",
        "action": "skip_no_scenery",
    }
    assert solo.read_bytes() == before


# --- strip_named_geometry_from_glb ----------------------------------------------


def test_strip_named_reports_each_action_whole(tmp_path):
    path = tmp_path / "plinth.glb"
    before = _write(path, _organism_on_floor())
    backups = tmp_path / "bak"
    strip = mesh_subject.strip_named_geometry_from_glb

    assert strip(str(path), ["Cube.001"], apply=True, backup_dir=backups) == {
        "file": "plinth.glb",
        "action": "skip_absent",
    }
    assert strip(path, ["Body", "Plane", "Stem"], apply=True, backup_dir=backups) == {
        "file": "plinth.glb",
        "action": "skip_would_empty",
        "stripped": ["Body", "Plane", "Stem"],
    }
    # The caller's order, not the scene's, and absent names dropped.
    assert strip(path, ["Stem", "Gone", "Plane"], apply=False, backup_dir=backups) == {
        "file": "plinth.glb",
        "action": "would_strip",
        "stripped": ["Stem", "Plane"],
        "kept": 1,
    }
    assert path.read_bytes() == before and not backups.exists()

    assert strip(path, ["Stem", "Gone", "Plane"], apply=True, backup_dir=backups) == {
        "file": "plinth.glb",
        "action": "stripped",
        "stripped": ["Stem", "Plane"],
        "kept": 1,
    }
    assert _geometry_on_disk(path) == {"Body"}
    assert (backups / "plinth.glb").read_bytes() == before


def test_strip_named_reads_a_single_mesh_file_as_a_scene(tmp_path):
    # force="scene": a one-mesh PLY loads as a scene holding one geometry
    # named after the file, so naming it is the would-empty refusal and naming
    # anything else is absent, not an AttributeError.
    solo = tmp_path / "solo.ply"
    trimesh.creation.box((1.0, 1.0, 1.0)).export(str(solo))
    before = solo.read_bytes()
    strip = mesh_subject.strip_named_geometry_from_glb
    assert strip(solo, ["solo.ply"], apply=False) == {
        "file": "solo.ply",
        "action": "skip_would_empty",
        "stripped": ["solo.ply"],
    }
    assert strip(solo, ["Other"], apply=False) == {"file": "solo.ply", "action": "skip_absent"}
    assert solo.read_bytes() == before
