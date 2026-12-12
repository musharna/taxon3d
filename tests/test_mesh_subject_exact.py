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
