"""``scripts/archive/strip_ground_plane.py``: the batch CLI that strips stray
scenery floors from GLBs generated before ``app.mesh_subject`` ran at ingest.

The classifier and the atomic rewrite are ``app.mesh_subject``'s and are tested
in ``tests/test_mesh_subject.py``; these tests cover what the script adds on top:
running from its archived location, walking a directory, keeping one bad file
from stopping the rest, printing what it did, and never destroying the backup
of an original. Real GLBs are written to temp dirs; nothing touches the network.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest
import trimesh

from app import mesh_subject
from scripts.archive import strip_ground_plane as sgp

SCRIPT = Path(sgp.__file__).resolve()


# --- builders ---------------------------------------------------------------


def _plane(half_x: float, half_z: float, y: float = 0.0) -> trimesh.Trimesh:
    """A flat horizontal quad (2 tris) of size 2*half_x by 2*half_z at height y."""
    return trimesh.Trimesh(
        vertices=[
            [-half_x, y, -half_z],
            [half_x, y, -half_z],
            [half_x, y, half_z],
            [-half_x, y, half_z],
        ],
        faces=[[0, 1, 2], [0, 2, 3]],
    )


def _write(path: Path, **named) -> Path:
    scene = trimesh.Scene()
    for name, geom in named.items():
        scene.add_geometry(geom, geom_name=name)
    scene.export(str(path), file_type="glb")
    return path


def _floored(path: Path) -> Path:
    """An organism standing on a floor the classifier strips."""
    return _write(path, Body=trimesh.creation.icosphere(radius=1.0), Plane=_plane(3, 3))


def _clean(path: Path) -> Path:
    return _write(path, Body=trimesh.creation.icosphere(radius=1.0))


def _names(path: Path) -> list[str]:
    return sorted(trimesh.load(str(path), force="scene").geometry)


def _run(*argv: str) -> int:
    return sgp.main(list(argv))


# --- the script must run from where it lives --------------------------------


def test_runs_as_a_script_from_outside_the_repo(tmp_path):
    # Archived on 2026-09-04 one directory deeper, the script kept inserting
    # `parent.parent` (= scripts/) on sys.path, so `from app import ...` was a
    # ModuleNotFoundError however it was launched as a file.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--dir", str(tmp_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "ModuleNotFoundError" not in proc.stderr, proc.stderr
    # Positive control: it got as far as scanning the (empty) directory.
    assert proc.returncode == 1
    assert "no GLBs under" in proc.stderr


def test_main_guard_exits_with_mains_status(tmp_path, monkeypatch):
    import runpy

    _floored(tmp_path / "a.glb")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--dir", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code == 0


# --- dry run / apply / skip: the valid paths --------------------------------


def test_dry_run_reports_and_writes_nothing(tmp_path, capsys):
    glb = _floored(tmp_path / "a.glb")
    before = glb.read_bytes()
    assert _run("--dir", str(tmp_path), "--backup-dir", str(tmp_path / "bk")) == 0
    out = capsys.readouterr().out
    assert "would_strip" in out and "a.glb" in out and "DRY RUN" in out
    assert glb.read_bytes() == before
    assert not (tmp_path / "bk").exists()


def test_apply_strips_backs_up_and_skips_clean_files(tmp_path, capsys):
    glb = _floored(tmp_path / "a.glb")
    original = glb.read_bytes()
    _clean(tmp_path / "b.glb")
    bk = tmp_path / "bk"
    assert _run("--dir", str(tmp_path), "--apply", "--backup-dir", str(bk)) == 0
    out = capsys.readouterr().out
    assert _names(glb) == ["Body"]
    assert (bk / "a.glb").read_bytes() == original
    assert not (bk / "b.glb").exists()
    assert "APPLIED" in out
    assert "stripped/would-strip : 1" in out
    assert "skipped (no scenery) : 1" in out


def test_no_glbs_is_exit_1(tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("x")
    assert _run("--dir", str(tmp_path)) == 1
    assert "no GLBs under" in capsys.readouterr().err


def test_missing_dir_is_exit_1(tmp_path, capsys):
    assert _run("--dir", str(tmp_path / "nope")) == 1
    assert "no GLBs under" in capsys.readouterr().err


# --- one bad file must not stop the batch -----------------------------------


def test_one_unreadable_glb_does_not_abort_the_batch(tmp_path, capsys):
    # trimesh raised ValueError on b.glb and the loop died: c.glb was never
    # looked at and no summary was printed.
    _floored(tmp_path / "a.glb")
    (tmp_path / "b.glb").write_bytes(b"not a glb")
    _floored(tmp_path / "c.glb")
    rc = _run("--dir", str(tmp_path), "--apply", "--backup-dir", str(tmp_path / "bk"))
    out, err = capsys.readouterr()
    assert _names(tmp_path / "a.glb") == ["Body"]
    assert _names(tmp_path / "c.glb") == ["Body"]
    assert "b.glb" in err and "ValueError" in err
    assert "stripped/would-strip : 2" in out
    assert "errors               : 1" in out
    assert rc == 1  # a failed file is not a clean run


def test_a_failed_rewrite_is_scoped_to_its_file(tmp_path, monkeypatch, capsys):
    # The verified rewrite raises RuntimeError when the reloaded geometry set
    # changed; that refusal belongs to one file, not the directory.
    _floored(tmp_path / "a.glb")
    _floored(tmp_path / "b.glb")
    real = mesh_subject.strip_scenery_from_glb

    def flaky(path, **kw):
        if Path(path).name == "a.glb":
            raise RuntimeError("a.glb: kept geometry set changed")
        return real(path, **kw)

    monkeypatch.setattr(mesh_subject, "strip_scenery_from_glb", flaky)
    rc = _run("--dir", str(tmp_path), "--apply", "--backup-dir", str(tmp_path / "bk"))
    out, err = capsys.readouterr()
    assert rc == 1
    assert "a.glb" in err and "kept geometry set changed" in err
    assert _names(tmp_path / "b.glb") == ["Body"]
    assert "stripped/would-strip : 1" in out


def test_a_directory_named_like_a_glb_is_one_error(tmp_path, capsys):
    (tmp_path / "dir.glb").mkdir()
    _floored(tmp_path / "z.glb")
    rc = _run("--dir", str(tmp_path), "--apply", "--backup-dir", str(tmp_path / "bk"))
    out, err = capsys.readouterr()
    assert rc == 1
    assert "dir.glb" in err
    assert _names(tmp_path / "z.glb") == ["Body"]


def test_keyboard_interrupt_is_not_swallowed(tmp_path, monkeypatch):
    _floored(tmp_path / "a.glb")

    def interrupted(path, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(mesh_subject, "strip_scenery_from_glb", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _run("--dir", str(tmp_path))


# --- printing file names ----------------------------------------------------


def _strict_stdout(monkeypatch, encoding: str = "utf-8") -> io.BytesIO:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, errors="strict", write_through=True)
    monkeypatch.setattr(sys, "stdout", stream)
    return raw


def test_an_undecodable_file_name_does_not_crash_after_stripping(tmp_path, monkeypatch):
    # A name that is not valid UTF-8 comes back from glob with a surrogate
    # escape; printing it to a strict UTF-8 stdout raised UnicodeEncodeError
    # AFTER the file had been rewritten, and every later file was skipped.
    bad = tmp_path / os.fsdecode(b"bad\xff.glb")
    _floored(bad)
    _floored(tmp_path / "z.glb")
    raw = _strict_stdout(monkeypatch)
    rc = _run("--dir", str(tmp_path), "--apply", "--backup-dir", str(tmp_path / "bk"))
    out = raw.getvalue().decode("utf-8")
    assert rc == 0
    assert _names(bad) == ["Body"] and _names(tmp_path / "z.glb") == ["Body"]
    assert "bad\\udcff.glb" in out


def test_a_non_ascii_file_name_prints_verbatim_on_utf8(tmp_path, monkeypatch):
    # Positive control: a name the stream can encode is printed unchanged.
    _floored(tmp_path / "rosé_花.glb")
    raw = _strict_stdout(monkeypatch)
    assert _run("--dir", str(tmp_path)) == 0
    assert "rosé_花.glb" in raw.getvalue().decode("utf-8")


def test_a_name_the_console_cannot_encode_is_escaped(tmp_path, monkeypatch):
    # A cp1252 console (Windows) cannot encode CJK; the name is escaped, not fatal.
    _floored(tmp_path / "花.glb")
    raw = _strict_stdout(monkeypatch, encoding="cp1252")
    assert _run("--dir", str(tmp_path)) == 0
    assert "\\u82b1.glb" in raw.getvalue().decode("cp1252")


# --- re-running must not destroy the only copy of an original ---------------


def _leaf_on_floor(path: Path) -> Path:
    """A body, a floor, and a flat ``Plane.001`` leaf on top of the body.

    With the floor present the leaf is a small fraction of the scene and is
    kept. Once the floor is gone the scene shrinks to the body, and the leaf
    spans more than half of it, so the classifier names it on a second pass.
    """
    return _write(
        path,
        Body=trimesh.creation.box((1.0, 2.0, 1.0)),
        Plane=_plane(5, 5, y=-1.0),
        **{"Plane.001": _plane(0.9, 0.9, y=1.0)},
    )


def test_a_second_apply_does_not_overwrite_the_backup_of_the_original(tmp_path, capsys):
    # Docstring: "Idempotent: a clean file is skipped, so re-running is safe."
    # A second --apply stripped the leaf AND copied the already-stripped file
    # over the backup, so the original (floor + leaf) was gone for good.
    glb = _leaf_on_floor(tmp_path / "x.glb")
    original = glb.read_bytes()
    bk = tmp_path / "bk"
    assert _run("--dir", str(tmp_path), "--apply", "--backup-dir", str(bk)) == 0
    assert _names(glb) == ["Body", "Plane.001"]
    once = glb.read_bytes()
    capsys.readouterr()

    rc = _run("--dir", str(tmp_path), "--apply", "--backup-dir", str(bk))
    out = capsys.readouterr().out
    assert rc == 0
    assert (bk / "x.glb").read_bytes() == original
    assert glb.read_bytes() == once
    assert "skip_backup_exists" in out and "x.glb" in out
    assert "skipped (backup held): 1" in out


def test_dry_run_predicts_the_backup_refusal(tmp_path, capsys):
    glb = _leaf_on_floor(tmp_path / "x.glb")
    bk = tmp_path / "bk"
    _run("--dir", str(tmp_path), "--apply", "--backup-dir", str(bk))
    capsys.readouterr()
    assert _run("--dir", str(tmp_path), "--backup-dir", str(bk)) == 0
    out = capsys.readouterr().out
    assert "skip_backup_exists" in out
    assert "would_strip" not in out
    assert _names(glb) == ["Body", "Plane.001"]


def test_retry_after_a_rewrite_that_never_landed_still_applies(tmp_path):
    # Positive control: a failed verify leaves a backup identical to the file;
    # a retry must still strip it (the backup copy is the same bytes).
    glb = _floored(tmp_path / "a.glb")
    bk = tmp_path / "bk"
    bk.mkdir()
    (bk / "a.glb").write_bytes(glb.read_bytes())
    assert _run("--dir", str(tmp_path), "--apply", "--backup-dir", str(bk)) == 0
    assert _names(glb) == ["Body"]


def test_a_held_backup_of_a_clean_file_is_a_plain_skip(tmp_path, capsys):
    # A file already stripped to nothing more to strip reports skip_no_scenery,
    # not a backup conflict.
    glb = _floored(tmp_path / "a.glb")
    bk = tmp_path / "bk"
    assert _run("--dir", str(tmp_path), "--apply", "--backup-dir", str(bk)) == 0
    capsys.readouterr()
    assert _run("--dir", str(tmp_path), "--apply", "--backup-dir", str(bk)) == 0
    out = capsys.readouterr().out
    assert "skipped (no scenery) : 1" in out
    assert "skip_backup_exists" not in out
    assert _names(glb) == ["Body"]
