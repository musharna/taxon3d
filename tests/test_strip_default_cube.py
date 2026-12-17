"""Tests for scripts/archive/strip_default_cube.py.

Every GLB here is built in-process with trimesh: no Blender, GPU or network.
Each regression test sits beside a positive control showing the valid path
still does what the script promises.
"""

from __future__ import annotations

import io
import os
import runpy
import tempfile
from pathlib import Path

import numpy as np
import pytest
import trimesh
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from scripts.archive import strip_default_cube as sdc

IDENTITY = np.eye(4)


def _cube(extents=(2.0, 2.0, 2.0), center=(0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=extents)
    box.apply_translation(center)
    return box


def _plant() -> trimesh.Trimesh:
    return trimesh.creation.icosphere(subdivisions=1, radius=0.3)


def _scene(parts) -> trimesh.Scene:
    """parts: iterable of (name, geometry, transform-or-None)."""
    scene = trimesh.Scene()
    for name, geom, transform in parts:
        scene.add_geometry(geom, geom_name=name, node_name=name, transform=transform)
    return scene


def _write(path: Path, parts) -> Path:
    path.write_bytes(_scene(parts).export(file_type="glb"))
    return path


def _reload(scene: trimesh.Scene) -> trimesh.Scene:
    """Round-trip through GLB bytes, as the script sees a file on disk."""
    return trimesh.load(io.BytesIO(scene.export(file_type="glb")), file_type="glb", force="scene")


def _names(path: Path) -> list[str]:
    return sorted(trimesh.load(str(path), force="scene").geometry)


# --------------------------------------------------------------------------- is_startup_cube


def test_the_default_cube_is_recognised():
    assert sdc.is_startup_cube("Cube", _cube()) is True
    assert sdc.is_startup_cube("Cube.001", _cube()) is True
    assert sdc.is_startup_cube("Cube.1000", _cube()) is True


@pytest.mark.parametrize(
    "name, geom",
    [
        ("Cube", _cube(extents=(2.0, 2.0, 2.2))),  # wrong size
        ("Cube", _cube(center=(0.0, 0.0, 0.1))),  # off centre
        ("Box", _cube()),  # wrong name
        ("cube", _cube()),  # case matters: Blender names it "Cube"
        ("Cube.", _cube()),  # suffix without digits
        ("Cube.001.002", _cube()),
        ("MyCube", _cube()),
        ("Cube", trimesh.creation.icosphere(subdivisions=1, radius=1.0)),  # not 12 faces
        ("Cube", trimesh.Trimesh()),  # empty mesh
    ],
)
def test_near_misses_are_not_the_default_cube(name, geom):
    assert sdc.is_startup_cube(name, geom) is False


@pytest.mark.parametrize("name", ["Cube\n", "Cube.001\n", "Cube.١٢٣"])
def test_the_name_must_be_exactly_cube_or_cube_dot_ascii_digits(name):
    # `re.match(r"...$")` also accepts a trailing newline, and `\d` accepts any
    # Unicode digit; Blender's own suffix is ".NNN" in ASCII digits.
    assert sdc.is_startup_cube(name, _cube()) is False


def test_non_mesh_geometry_is_never_the_default_cube():
    cloud = trimesh.PointCloud(np.zeros((8, 3)))
    assert sdc.is_startup_cube("Cube", cloud) is False


def test_a_transform_places_the_cube_in_the_world_before_it_is_measured():
    moved = trimesh.transformations.translation_matrix([0.0, 0.0, 3.0])
    assert sdc.is_startup_cube("Cube", _cube(), [IDENTITY]) is True
    assert sdc.is_startup_cube("Cube", _cube(), [moved]) is False
    # A cube whose mesh is off-centre but whose node puts it back at the origin
    # IS where the startup cube sits.
    back = trimesh.transformations.translation_matrix([0.0, 0.0, -3.0])
    assert sdc.is_startup_cube("Cube", _cube(center=(0, 0, 3)), [back]) is True
    # Every instance must sit where the startup cube sits.
    assert sdc.is_startup_cube("Cube", _cube(), [IDENTITY, moved]) is False


# --------------------------------------------------------------------------- classify


def test_classify_splits_cube_from_plant():
    scene = _reload(_scene([("Stem", _plant(), None), ("Cube", _cube(), None)]))
    assert sdc.classify(scene) == (["Cube"], ["Stem"])


def test_a_moved_cube_primitive_is_the_models_geometry_not_the_startup_cube():
    # A model script that adds its own cube (Blender names it Cube.001 while the
    # startup cube exists) and places it with the object transform -- a pot,
    # a soil slab -- exports a 2x2x2 mesh at the origin in LOCAL coordinates and
    # a node that moves and scales it. The docstring's signature is "centred at
    # the origin"; the world-space box here is 10 x 10 x 0.2 at z = -3.
    slab = trimesh.transformations.translation_matrix([0, 0, -3]) @ np.diag([5, 5, 0.1, 1])
    scene = _reload(_scene([("Stem", _plant(), None), ("Cube.001", _cube(), slab)]))
    assert sdc.classify(scene) == ([], ["Stem", "Cube.001"])


def test_a_linked_duplicate_of_the_cube_elsewhere_keeps_it_out_of_the_cube_list():
    scene = _scene([("Stem", _plant(), None), ("Cube", _cube(), None)])
    scene.graph.update(
        frame_to="CubeCopy",
        geometry="Cube",
        matrix=trimesh.transformations.translation_matrix([4.0, 0.0, 0.0]),
    )
    scene = _reload(scene)
    assert sorted(scene.graph.geometry_nodes["Cube"]) == ["Cube", "CubeCopy"]
    assert sdc.classify(scene) == ([], ["Stem", "Cube"])


def test_a_point_cloud_beside_the_cube_does_not_crash_classify():
    cloud = trimesh.PointCloud(np.random.default_rng(0).random((10, 3)))
    scene = _reload(_scene([("Cube", _cube(), None), ("Pollen", cloud, None)]))
    assert {k: type(v).__name__ for k, v in scene.geometry.items()} == {
        "Cube": "Trimesh",
        "Pollen": "PointCloud",
    }
    assert sdc.classify(scene) == (["Cube"], ["Pollen"])


def test_an_empty_scene_has_neither_cube_nor_plant():
    assert sdc.classify(trimesh.Scene()) == ([], [])


# --------------------------------------------------------------------------- strip_file


def test_strip_file_removes_the_cube_and_keeps_the_plant(tmp_path):
    glb = _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    original = glb.read_bytes()
    backups = tmp_path / "bk"

    res = sdc.strip_file(glb, backups, apply=True)

    assert res == {"file": "a.glb", "action": "stripped", "cubes": ["Cube"], "plants": 1}
    assert _names(glb) == ["Stem"]
    assert (backups / "a.glb").read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.glb", "bk"]


def test_a_dry_run_writes_nothing(tmp_path):
    glb = _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    before = (glb.read_bytes(), glb.stat().st_mtime_ns)
    backups = tmp_path / "bk"

    res = sdc.strip_file(glb, backups, apply=False)

    assert res == {"file": "a.glb", "action": "would_strip", "cubes": ["Cube"], "plants": 1}
    assert (glb.read_bytes(), glb.stat().st_mtime_ns) == before
    assert not backups.exists()


def test_cube_only_and_cube_free_files_are_left_alone(tmp_path):
    only = _write(tmp_path / "only.glb", [("Cube", _cube(), None)])
    free = _write(tmp_path / "free.glb", [("Stem", _plant(), None)])
    before = {p: p.read_bytes() for p in (only, free)}
    backups = tmp_path / "bk"

    assert sdc.strip_file(only, backups, apply=True) == {
        "file": "only.glb",
        "action": "skip_cube_only",
        "cubes": ["Cube"],
    }
    assert sdc.strip_file(free, backups, apply=True) == {
        "file": "free.glb",
        "action": "skip_no_cube",
    }
    assert {p: p.read_bytes() for p in (only, free)} == before
    assert not backups.exists()


def test_strip_file_leaves_a_moved_cube_primitive_in_place(tmp_path):
    slab = trimesh.transformations.translation_matrix([0, 0, -3]) @ np.diag([5, 5, 0.1, 1])
    glb = _write(tmp_path / "pot.glb", [("Stem", _plant(), None), ("Cube.001", _cube(), slab)])
    before = glb.read_bytes()

    assert sdc.strip_file(glb, tmp_path / "bk", apply=True) == {
        "file": "pot.glb",
        "action": "skip_no_cube",
    }
    assert glb.read_bytes() == before


def test_strip_file_keeps_a_point_cloud_plant(tmp_path):
    cloud = trimesh.PointCloud(np.random.default_rng(1).random((10, 3)))
    glb = _write(tmp_path / "p.glb", [("Cube", _cube(), None), ("Pollen", cloud, None)])

    res = sdc.strip_file(glb, tmp_path / "bk", apply=True)

    assert res["action"] == "stripped"
    assert _names(glb) == ["Pollen"]


def test_strip_file_is_idempotent(tmp_path):
    glb = _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    backups = tmp_path / "bk"
    assert sdc.strip_file(glb, backups, apply=True)["action"] == "stripped"
    after_first = glb.read_bytes()
    backup_first = (backups / "a.glb").read_bytes()

    assert sdc.strip_file(glb, backups, apply=True) == {"file": "a.glb", "action": "skip_no_cube"}
    assert glb.read_bytes() == after_first
    assert (backups / "a.glb").read_bytes() == backup_first


def _fail_on_second_load(monkeypatch, exc):
    real = trimesh.load
    calls = []

    def load(*args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            raise exc
        return real(*args, **kwargs)

    monkeypatch.setattr(sdc.trimesh, "load", load)
    return calls


def test_a_temp_file_is_removed_when_the_verify_load_raises(tmp_path, monkeypatch):
    glb = _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    original = glb.read_bytes()
    calls = _fail_on_second_load(monkeypatch, ValueError("unreadable rewrite"))

    with pytest.raises(ValueError, match="^unreadable rewrite$"):
        sdc.strip_file(glb, tmp_path / "bk", apply=True)

    assert len(calls) == 2
    assert glb.read_bytes() == original
    assert not (tmp_path / "a.glb.tmp").exists()


def test_a_temp_file_is_removed_when_the_export_raises_midway(tmp_path, monkeypatch):
    glb = _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    original = glb.read_bytes()

    def export(self, file_obj=None, file_type=None, **kwargs):
        Path(file_obj).write_bytes(b"glTF partial")
        raise OSError("disk full")

    monkeypatch.setattr(trimesh.Scene, "export", export)

    with pytest.raises(OSError, match="^disk full$"):
        sdc.strip_file(glb, tmp_path / "bk", apply=True)

    assert glb.read_bytes() == original
    assert not (tmp_path / "a.glb.tmp").exists()


def test_a_cube_that_survives_the_rewrite_is_refused(tmp_path, monkeypatch):
    glb = _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    original = glb.read_bytes()
    monkeypatch.setattr(trimesh.Scene, "delete_geometry", lambda self, name: None)

    with pytest.raises(RuntimeError, match=r"^a\.glb: cube survived the strip \(\['Cube'\]\)$"):
        sdc.strip_file(glb, tmp_path / "bk", apply=True)

    assert glb.read_bytes() == original
    assert not (tmp_path / "a.glb.tmp").exists()


def test_a_plant_lost_in_the_rewrite_is_refused(tmp_path, monkeypatch):
    glb = _write(
        tmp_path / "a.glb",
        [("Stem", _plant(), None), ("Leaf", _plant(), None), ("Cube", _cube(), None)],
    )
    original = glb.read_bytes()
    real_delete = trimesh.Scene.delete_geometry

    def delete_too_much(self, name):
        real_delete(self, name)
        real_delete(self, "Leaf")

    monkeypatch.setattr(trimesh.Scene, "delete_geometry", delete_too_much)

    with pytest.raises(RuntimeError, match=r"^a\.glb: plant geometry set changed"):
        sdc.strip_file(glb, tmp_path / "bk", apply=True)

    assert glb.read_bytes() == original
    assert not (tmp_path / "a.glb.tmp").exists()


def test_an_existing_different_backup_is_not_overwritten(tmp_path):
    # Two directories hold a file of the same name and share the default
    # backup dir: the second strip must not replace the first file's original.
    backups = tmp_path / "bk"
    (tmp_path / "A").mkdir()
    first = _write(tmp_path / "A" / "x.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    first_original = first.read_bytes()
    assert sdc.strip_file(first, backups, apply=True)["action"] == "stripped"

    (tmp_path / "B").mkdir()
    second = _write(
        tmp_path / "B" / "x.glb",
        [
            ("Root", trimesh.creation.icosphere(subdivisions=2, radius=0.4), None),
            ("Cube", _cube(), None),
        ],
    )
    second_original = second.read_bytes()
    assert second_original != first_original

    with pytest.raises(FileExistsError, match=r"x\.glb"):
        sdc.strip_file(second, backups, apply=True)

    assert (backups / "x.glb").read_bytes() == first_original
    assert second.read_bytes() == second_original


def test_a_backup_that_fails_midway_is_removed_and_the_file_left_alone(tmp_path, monkeypatch):
    glb = _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    original = glb.read_bytes()
    backups = tmp_path / "bk"

    def copyfileobj(src, dst, *args, **kwargs):
        dst.write(src.read(10))
        raise OSError("disk full")

    monkeypatch.setattr(sdc.shutil, "copyfileobj", copyfileobj)

    with pytest.raises(OSError, match="^disk full$"):
        sdc.strip_file(glb, backups, apply=True)

    # A partial backup left behind would make every later run refuse this file
    # as "a different backup already exists".
    assert list(backups.iterdir()) == []
    assert glb.read_bytes() == original

    monkeypatch.undo()
    assert sdc.strip_file(glb, backups, apply=True)["action"] == "stripped"
    assert (backups / "a.glb").read_bytes() == original


def test_an_identical_backup_is_reused(tmp_path):
    # Restoring a file from its backup and stripping again is the documented
    # undo/redo path: the backup already holds these exact bytes.
    backups = tmp_path / "bk"
    glb = _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    original = glb.read_bytes()
    assert sdc.strip_file(glb, backups, apply=True)["action"] == "stripped"
    glb.write_bytes((backups / "a.glb").read_bytes())  # restore

    assert sdc.strip_file(glb, backups, apply=True)["action"] == "stripped"
    assert (backups / "a.glb").read_bytes() == original
    assert _names(glb) == ["Stem"]


# --------------------------------------------------------------------------- main


def test_main_reports_no_glbs(tmp_path, capsys):
    assert sdc.main(["--dir", str(tmp_path)]) == 1
    assert capsys.readouterr().err == f"no GLBs under {tmp_path}\n"


def test_main_dry_run_summary(tmp_path, capsys):
    _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    _write(tmp_path / "b.glb", [("Cube", _cube(), None)])
    _write(tmp_path / "c.glb", [("Stem", _plant(), None)])
    backups = tmp_path / "bk"

    rc = sdc.main(["--dir", str(tmp_path), "--backup-dir", str(backups)])

    assert rc == 0
    assert capsys.readouterr().out == (
        "  would_strip a.glb  cubes=['Cube'] plants=1\n"
        "\nDRY RUN (pass --apply to write)\n"
        "  stripped/would-strip : 1\n"
        "  skipped (no cube)    : 1\n"
        "  skipped (cube-only)  : 1  ['b.glb']\n"
    )
    assert not backups.exists()


def test_main_apply_summary(tmp_path, capsys):
    _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    backups = tmp_path / "bk"

    rc = sdc.main(["--dir", str(tmp_path), "--backup-dir", str(backups), "--apply"])

    assert rc == 0
    assert capsys.readouterr().out == (
        "  stripped    a.glb  cubes=['Cube'] plants=1\n"
        "\nAPPLIED\n"
        "  stripped/would-strip : 1\n"
        "  skipped (no cube)    : 0\n"
        "  skipped (cube-only)  : 0  []\n"
        f"  backups              : {backups}\n"
    )
    assert _names(tmp_path / "a.glb") == ["Stem"]


def test_one_unreadable_glb_does_not_stop_the_batch(tmp_path, capsys):
    _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    (tmp_path / "b.glb").write_bytes(b"not a glb")
    _write(tmp_path / "c.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    backups = tmp_path / "bk"

    rc = sdc.main(["--dir", str(tmp_path), "--backup-dir", str(backups), "--apply"])

    out, err = capsys.readouterr()
    assert rc == 1
    assert _names(tmp_path / "a.glb") == ["Stem"]
    assert _names(tmp_path / "c.glb") == ["Stem"]
    assert (tmp_path / "b.glb").read_bytes() == b"not a glb"
    assert err.startswith("  error       b.glb  ValueError: ")
    assert "  stripped/would-strip : 2\n" in out
    assert "  errors               : 1  ['b.glb']\n" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.glb", "b.glb", "bk", "c.glb"]


def test_a_failed_verification_does_not_stop_the_batch(tmp_path, capsys, monkeypatch):
    _write(tmp_path / "a.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    _write(tmp_path / "b.glb", [("Stem", _plant(), None), ("Cube", _cube(), None)])
    real_strip = sdc.strip_file

    def strip(path, backup_dir, *, apply):
        if path.name == "a.glb":
            raise RuntimeError("a.glb: cube survived the strip (['Cube'])")
        return real_strip(path, backup_dir, apply=apply)

    monkeypatch.setattr(sdc, "strip_file", strip)

    rc = sdc.main(["--dir", str(tmp_path), "--backup-dir", str(tmp_path / "bk"), "--apply"])

    out, err = capsys.readouterr()
    assert rc == 1
    assert err == "  error       a.glb  RuntimeError: a.glb: cube survived the strip (['Cube'])\n"
    assert _names(tmp_path / "b.glb") == ["Stem"]
    assert "  errors               : 1  ['a.glb']\n" in out


def test_the_script_runs_as_a_program(tmp_path, capsys, monkeypatch):
    script = Path(sdc.__file__)
    monkeypatch.setattr("sys.argv", [str(script), "--dir", str(tmp_path)])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(script), run_name="__main__")

    assert exit_info.value.code == 1
    assert capsys.readouterr().err == f"no GLBs under {tmp_path}\n"


# --------------------------------------------------------------------------- properties

_OK = st.floats(min_value=-0.04, max_value=0.04)
_BAD = st.one_of(
    st.floats(min_value=0.06, max_value=50.0), st.floats(min_value=-50.0, max_value=-0.06)
)


@settings(max_examples=60, derandomize=True, deadline=None)
@given(dx=_OK, dy=_OK, dz=_OK, sx=_OK, sy=_OK, sz=_OK)
def test_property_a_box_within_tolerance_is_the_cube(dx, dy, dz, sx, sy, sz):
    geom = _cube(extents=(2 + sx, 2 + sy, 2 + sz), center=(dx, dy, dz))
    assert sdc.is_startup_cube("Cube", geom) is True


@settings(max_examples=60, derandomize=True, deadline=None)
@given(axis=st.integers(0, 2), off=_BAD, size_axis=st.integers(0, 2), grow=st.booleans())
def test_property_a_box_off_centre_or_off_size_is_not_the_cube(axis, off, size_axis, grow):
    center = [0.0, 0.0, 0.0]
    extents = [2.0, 2.0, 2.0]
    if grow:
        extents[size_axis] = max(0.01, 2.0 + off)
    else:
        center[axis] = off
    assert sdc.is_startup_cube("Cube", _cube(extents=extents, center=center)) is False


@settings(max_examples=60, derandomize=True, deadline=None)
@given(axis=st.integers(0, 2), off=_BAD)
def test_property_a_node_translation_moves_the_cube_out_of_the_signature(axis, off):
    t = [0.0, 0.0, 0.0]
    t[axis] = off
    moved = trimesh.transformations.translation_matrix(t)
    assert sdc.is_startup_cube("Cube", _cube(), [moved]) is False


@settings(max_examples=60, derandomize=True, deadline=None)
@given(quarter_turns=st.integers(0, 3), axis=st.sampled_from([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
def test_property_quarter_turns_about_the_origin_keep_the_cube(quarter_turns, axis):
    # The startup cube is symmetric under these: rotating it is not "moving" it.
    turn = trimesh.transformations.rotation_matrix(quarter_turns * np.pi / 2, axis)
    assert sdc.is_startup_cube("Cube", _cube(), [turn]) is True


@settings(max_examples=100, derandomize=True)
@given(st.from_regex(r"\ACube(\.[0-9]{1,6})?\Z", fullmatch=True))
def test_property_cube_names_match(name):
    assert sdc.is_startup_cube(name, _cube()) is True


@settings(max_examples=200, derandomize=True)
@given(st.text(max_size=12))
def test_property_other_names_never_match(name):
    expected = name == "Cube" or (
        name.startswith("Cube.") and len(name) > 5 and all(c in "0123456789" for c in name[5:])
    )
    assert sdc.is_startup_cube(name, _cube()) is expected


_PART = st.sampled_from(["cube", "plant", "moved_cube", "cloud"])


@settings(
    max_examples=25,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(kinds=st.lists(_PART, max_size=5))
def test_property_classify_partitions_every_geometry_once(kinds, tmp_path):
    parts = []
    expected_cubes = []
    for i, kind in enumerate(kinds):
        name = f"Cube.{i:03d}" if "cube" in kind else f"Part{i}"
        if kind == "cube":
            parts.append((name, _cube(), None))
            expected_cubes.append(name)
        elif kind == "moved_cube":
            parts.append((name, _cube(), trimesh.transformations.translation_matrix([0, 5, 0])))
        elif kind == "plant":
            parts.append((name, _plant(), None))
        else:
            parts.append((name, trimesh.PointCloud(np.full((4, 3), float(i))), None))
    scene = _reload(_scene(parts)) if parts else trimesh.Scene()

    cubes, plants = sdc.classify(scene)

    assert sorted(cubes + plants) == sorted(scene.geometry)
    assert not set(cubes) & set(plants)
    assert sorted(cubes) == sorted(expected_cubes)


@settings(max_examples=20, derandomize=True, deadline=None)
@given(n_plants=st.integers(0, 3), n_cubes=st.integers(0, 2), apply=st.booleans())
def test_property_strip_file_outcome_and_effects(n_plants, n_cubes, apply):
    assume(n_plants + n_cubes > 0)  # trimesh cannot write a GLB with no geometry
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        parts = [(f"Plant{i}", _plant(), None) for i in range(n_plants)]
        parts += [("Cube" if i == 0 else f"Cube.{i:03d}", _cube(), None) for i in range(n_cubes)]
        glb = _write(work / "x.glb", parts)
        before = glb.read_bytes()
        backups = work / "bk"

        res = sdc.strip_file(glb, backups, apply=apply)

        if n_cubes == 0:
            assert res["action"] == "skip_no_cube"
        elif n_plants == 0:
            assert res["action"] == "skip_cube_only"
        else:
            assert res["action"] == ("stripped" if apply else "would_strip")
        if res["action"] == "stripped":
            assert _names(glb) == [f"Plant{i}" for i in range(n_plants)]
            assert (backups / "x.glb").read_bytes() == before
            assert sorted(os.listdir(work)) == ["bk", "x.glb"]
        else:
            assert glb.read_bytes() == before
            assert os.listdir(work) == ["x.glb"]
