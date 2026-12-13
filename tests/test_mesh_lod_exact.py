"""`app.mesh_lod`'s pure helpers, pinned to exact values (nightly mutation survivors, #195).

test_mesh_lod.py checks these on one side of each boundary and reads one element of each
command, so the edges (a size exactly at the floor, a ratio exactly at the bar, a source of
exactly 1,000 triangles), the refusal messages and the rest of each command line were never
read. Each section below is one function.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from app import mesh_lod


def _glb(tris: int, *, materials: int = 1, attrs: tuple[str, ...] = ("POSITION",)) -> bytes:
    """A JSON-only GLB: one indexed triangle primitive of `tris` triangles."""
    doc = {
        "asset": {"version": "2.0"},
        "accessors": [{"count": tris * 3}],
        "meshes": [{"primitives": [{"attributes": {a: 0 for a in attrs}, "indices": 0}]}],
        "materials": [{} for _ in range(materials)],
    }
    raw = json.dumps(doc).encode()
    raw += b" " * ((4 - len(raw) % 4) % 4)
    return (
        b"glTF"
        + struct.pack("<II", 2, 12 + 8 + len(raw))
        + struct.pack("<II", len(raw), 0x4E4F534A)
        + raw
    )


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


# --------------------------------------------------------------------------- check_lod


def test_a_changed_model_is_refused_with_every_difference_named():
    before = _glb(2_000, materials=1, attrs=("POSITION", "TEXCOORD_0"))
    after = _glb(500, materials=0, attrs=("POSITION",))

    with pytest.raises(mesh_lod.LodChangedTheModel) as exc:
        mesh_lod.check_lod(before, after)

    assert str(exc.value) == (
        "LOD altered the model — attributes: ('POSITION', 'TEXCOORD_0') -> ('POSITION',); "
        "materials: 1 -> 0. Refusing to serve it."
    )
    assert mesh_lod.check_lod(before, _glb(500, attrs=("POSITION", "TEXCOORD_0"))) is None


def test_a_collapsed_lod_is_refused_with_its_counts_share_and_floor():
    with pytest.raises(mesh_lod.LodCollapsed) as exc:
        mesh_lod.check_lod(_glb(1_000_000), _glb(12_345))

    assert str(exc.value) == (
        "LOD kept only 12,345 of 1,000,000 triangles (1.23%), below the 20,000 floor. "
        "The structure survived but the geometry did not — refusing to serve it."
    )
    assert mesh_lod.check_lod(_glb(1_000_000), _glb(20_000)) is None


def test_the_floor_applies_from_exactly_1000_triangles_and_is_inclusive():
    """At 1,000 source triangles the floor is int(1,000 x 0.02) = 20: 20 passes, 19 does not.
    One triangle fewer and the source is exempt."""
    assert mesh_lod.LOD_TRIANGLE_FLOOR_EXEMPT_BELOW == 1_000
    assert mesh_lod.LOD_MIN_TRIANGLE_FRACTION == 0.02
    assert mesh_lod.check_lod(_glb(1_000), _glb(20)) is None
    with pytest.raises(mesh_lod.LodCollapsed, match=r"\ALOD kept only 19 of 1,000 triangles "):
        mesh_lod.check_lod(_glb(1_000), _glb(19))
    assert mesh_lod.check_lod(_glb(999), _glb(0)) is None


# --------------------------------------------------------------------------- weld_command


def test_weld_command_is_the_whole_argv_with_paths_as_text():
    assert mesh_lod.weld_command("node", Path("cli.js"), Path("in.glb"), Path("out.glb")) == [
        "node",
        "cli.js",
        "weld",
        "in.glb",
        "out.glb",
    ]


# --------------------------------------------------------------------------- simplify_command


def test_simplify_command_is_the_whole_argv_with_the_default_bounds():
    assert mesh_lod.simplify_command("node", Path("cli.js"), Path("w.glb"), Path("r.glb")) == [
        "node",
        "cli.js",
        "simplify",
        "w.glb",
        "r.glb",
        "--ratio",
        "0.25",
        "--error",
        "0.001",
        "--lock-border",
        "false",
    ]


def test_simplify_command_passes_its_bounds_through():
    cmd = mesh_lod.simplify_command("n", "c", "w", "r", ratio=0.5, error=0.02)
    assert cmd == ["n", "c", "simplify", "w", "r"] + [
        "--ratio",
        "0.5",
        "--error",
        "0.02",
        "--lock-border",
        "false",
    ]


# --------------------------------------------------------------------------- draco_command


def test_draco_command_is_the_whole_argv_with_paths_as_text():
    assert mesh_lod.draco_command("node", Path("cli.js"), Path("r.glb"), Path("a.lod.glb")) == [
        "node",
        "cli.js",
        "draco",
        "r.glb",
        "a.lod.glb",
    ]
