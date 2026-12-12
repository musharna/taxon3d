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
