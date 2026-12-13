"""`app.mesh_lod`'s pure helpers, pinned to exact values (nightly mutation survivors, #195).

test_mesh_lod.py checks these on one side of each boundary and reads one element of each
command, so the edges (a size exactly at the floor, a ratio exactly at the bar, a source of
exactly 1,000 triangles), the refusal messages and the rest of each command line were never
read. Each section below is one function.
"""

from __future__ import annotations

from pathlib import Path

from app import mesh_lod

# --------------------------------------------------------------------------- lod_path


def test_lod_path_renames_only_a_glb_and_keeps_its_stem_and_case():
    assert mesh_lod.lod_path("outputs/a.glb") == "outputs/a.lod.glb"
    assert mesh_lod.lod_path(Path("outputs/B.GLB")) == "outputs/B.lod.glb"
    assert mesh_lod.lod_path("outputs/a.ply") == "outputs/a.ply"
    assert mesh_lod.lod_path("outputs/a.nii.gz") == "outputs/a.nii.gz"
    assert mesh_lod.lod_path("outputs/a.LOD.GLB") == "outputs/a.LOD.GLB"


# --------------------------------------------------------------------------- is_lod_candidate


def test_a_glb_of_exactly_the_minimum_size_is_a_candidate_and_one_byte_less_is_not():
    floor = mesh_lod.LOD_MIN_SOURCE_BYTES
    assert floor == 1_000_000
    assert mesh_lod.is_lod_candidate("a.glb", floor) is True
    assert mesh_lod.is_lod_candidate("a.glb", floor - 1) is False
    assert mesh_lod.is_lod_candidate("A.GLB", floor) is True
    assert mesh_lod.is_lod_candidate("a.lod.glb", floor) is False


# --------------------------------------------------------------------------- worth_keeping


def test_worth_keeping_refuses_an_empty_lod_and_keeps_one_exactly_at_the_ratio():
    assert mesh_lod.LOD_MIN_USEFUL_RATIO == 1.5
    assert mesh_lod.worth_keeping(10, 0) is False  # an empty file earns nothing
    assert mesh_lod.worth_keeping(10, -1) is False
    assert mesh_lod.worth_keeping(2, 1) is True  # a 1-byte LOD is still a real file
    assert mesh_lod.worth_keeping(150, 100) is True  # exactly 1.5x
    assert mesh_lod.worth_keeping(149, 100) is False
