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
