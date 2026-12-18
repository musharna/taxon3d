"""Property tests for ``scripts/archive/strip_ground_plane.py`` over generated
directories of GLBs (derandomized, so a failure reproduces in CI).

Invariants:

* a dry run changes no byte on disk and creates no backup directory;
* ``--apply`` leaves each file with exactly its original geometry minus what
  ``mesh_subject.scenery_plane_names`` named, and backs up exactly those files,
  byte for byte;
* a second ``--apply`` changes nothing, neither file nor backup;
* unreadable files mixed in fail on their own: every readable file ends up
  exactly as it would without them, and the exit status says something failed.
"""

from __future__ import annotations

import contextlib
import io
import tempfile
from pathlib import Path

import trimesh
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import mesh_subject
from scripts.archive import strip_ground_plane as sgp

SETTINGS = settings(
    max_examples=30,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_NAMES = ["Plane", "Plane.001", "Ground", "soil", "Floor.002", "Leaf", "Wing_L"]

_extent = st.floats(min_value=0.05, max_value=6.0, allow_nan=False, allow_infinity=False)
_height = st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False)


def _plane(half_x: float, half_z: float, y: float) -> trimesh.Trimesh:
    return trimesh.Trimesh(
        vertices=[
            [-half_x, y, -half_z],
            [half_x, y, -half_z],
            [half_x, y, half_z],
            [-half_x, y, half_z],
        ],
        faces=[[0, 1, 2], [0, 2, 3]],
    )


@st.composite
def _scene_spec(draw):
    body = (draw(_extent), draw(_extent), draw(_extent))
    names = draw(st.lists(st.sampled_from(_NAMES), max_size=3, unique=True))
    planes = [(n, draw(_extent), draw(_extent), draw(_height)) for n in names]
    return body, planes


def _write(path: Path, spec) -> None:
    body, planes = spec
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box(body), geom_name="Body")
    for name, hx, hz, y in planes:
        scene.add_geometry(_plane(hx, hz, y), geom_name=name)
    scene.export(str(path), file_type="glb")


def _names(path: Path) -> set[str]:
    return set(trimesh.load(str(path), force="scene").geometry)


def _main(*argv: str) -> int:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return sgp.main(list(argv))


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


_specs = st.lists(_scene_spec(), min_size=1, max_size=3)


@SETTINGS
@given(_specs)
def test_dry_run_writes_nothing(specs):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        d = root / "glbs"
        d.mkdir()
        for i, spec in enumerate(specs):
            _write(d / f"{i}.glb", spec)
        before = _snapshot(root)
        assert _main("--dir", str(d), "--backup-dir", str(root / "bk")) == 0
        assert _snapshot(root) == before
        assert not (root / "bk").exists()


@SETTINGS
@given(_specs)
def test_apply_strips_exactly_the_classified_planes_then_is_a_no_op(specs):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        d, bk = root / "glbs", root / "bk"
        d.mkdir()
        expected = {}
        for i, spec in enumerate(specs):
            path = d / f"{i}.glb"
            _write(path, spec)
            scene = trimesh.load(str(path), force="scene")
            strip = mesh_subject.scenery_plane_names(scene)
            expected[path.name] = (set(scene.geometry) - set(strip), bool(strip), path.read_bytes())

        assert _main("--dir", str(d), "--apply", "--backup-dir", str(bk)) == 0
        for name, (kept, stripped, original) in expected.items():
            assert _names(d / name) == kept
            if stripped:
                assert (bk / name).read_bytes() == original
            else:
                assert not (bk / name).exists()
                assert (d / name).read_bytes() == original

        once = _snapshot(root)
        assert _main("--dir", str(d), "--apply", "--backup-dir", str(bk)) == 0
        assert _snapshot(root) == once


@SETTINGS
@given(
    st.floats(min_value=0.3, max_value=2.0),
    st.floats(min_value=0.3, max_value=2.0),
    st.floats(min_value=0.1, max_value=1.5),
)
def test_backup_of_an_original_survives_any_number_of_applies(body_w, body_h, leaf_half):
    # A floor under a body with a flat Plane.001 leaf on top: once the floor
    # is gone the leaf may span half the smaller scene. However the classifier
    # answers on later passes, the backup must stay the original's bytes.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        d, bk = root / "glbs", root / "bk"
        d.mkdir()
        path = d / "x.glb"
        floor = max(body_w, leaf_half) * 4
        _write(
            path,
            (
                (body_w, body_h, body_w),
                [
                    ("Plane", floor, floor, -body_h / 2),
                    ("Plane.001", leaf_half, leaf_half, body_h / 2),
                ],
            ),
        )
        original = path.read_bytes()
        for _ in range(3):
            assert _main("--dir", str(d), "--apply", "--backup-dir", str(bk)) == 0
            if (bk / "x.glb").exists():
                assert (bk / "x.glb").read_bytes() == original
        assert "Body" in _names(path)


_junk = st.sampled_from([b"", b"not a glb", b"glTF\x02\x00\x00\x00", b"\x00" * 64])


@SETTINGS
@given(_specs, st.lists(_junk, min_size=1, max_size=3))
def test_bad_files_fail_alone(specs, junk):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clean_dir, mixed_dir = root / "clean", root / "mixed"
        clean_dir.mkdir()
        mixed_dir.mkdir()
        for i, spec in enumerate(specs):
            _write(clean_dir / f"{i}.glb", spec)
            _write(mixed_dir / f"{i}.glb", spec)
        # Interleave by name: junk sorts between the good files.
        for j, blob in enumerate(junk):
            (mixed_dir / f"{j}_bad.glb").write_bytes(blob)

        assert _main("--dir", str(clean_dir), "--apply", "--backup-dir", str(root / "bk1")) == 0
        assert _main("--dir", str(mixed_dir), "--apply", "--backup-dir", str(root / "bk2")) == 1
        for i in range(len(specs)):
            name = f"{i}.glb"
            assert _names(mixed_dir / name) == _names(clean_dir / name)
            assert (root / "bk1" / name).exists() == (root / "bk2" / name).exists()
        for j, blob in enumerate(junk):
            assert (mixed_dir / f"{j}_bad.glb").read_bytes() == blob


@settings(max_examples=60, derandomize=True, deadline=None)
@given(st.text(), st.sampled_from(["utf-8", "ascii", "cp1252", "latin-1"]))
def test_say_never_raises_and_round_trips_what_the_stream_can_encode(text, encoding):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, errors="strict", write_through=True)
    sgp._say(text, stream)
    shown = raw.getvalue().decode(encoding)
    assert shown.endswith("\n")
    try:
        text.encode(encoding)
    except UnicodeEncodeError:
        return
    assert shown == text + "\n"
