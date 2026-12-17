"""`generate_helios.main()` and `ingest_helios` edges, with every external piece faked.

The Helios binary is never run: `subprocess.run` is replaced by `_FakeRun`, which resolves the
program the way POSIX exec does (a name with no `/` is looked up on PATH only, never in the
working directory) and writes the OBJ the real `tomato_gen <out.obj> <seed>` would. The database
is a `_FakeDB`, `ingest.register_output` a recorder, and Blender is made absent, so nothing here
touches a GPU, Blender, the network or the shared test DB.
"""

from __future__ import annotations

import errno
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.generate_helios as gh
from app.mesh_convert import MeshConvertError


class _FakeResult:
    def __init__(self, task):
        self._task = task

    def scalars(self):
        return self

    def first(self):
        return self._task


class _FakeDB:
    def __init__(self, task=SimpleNamespace(id=7)):
        self.task = task
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def execute(self, _stmt):
        return _FakeResult(self.task)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


class _FakeRun:
    """Stands in for subprocess.run on the tomato_gen binary."""

    def __init__(self, fail=None):
        self.calls: list[list[str]] = []
        self.fail = fail or {}  # seed -> exception to raise for that seed

    def __call__(self, argv, check=False, timeout=None):
        argv = list(argv)
        self.calls.append(argv)
        prog = argv[0]
        if os.sep not in prog:  # execvp: PATH only, never the cwd
            if shutil.which(prog) is None:
                raise FileNotFoundError(errno.ENOENT, "No such file or directory", prog)
        elif not Path(prog).is_file():
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", prog)
        seed = int(argv[2])
        if seed in self.fail:
            raise self.fail[seed]
        Path(argv[1]).write_text(f"# tomato seed {seed}\n")
        return subprocess.CompletedProcess(argv, 0)


class _Harness:
    def __init__(self, monkeypatch, tmp_path, capsys):
        self.mp = monkeypatch
        self.capsys = capsys
        self.tmp_root = tmp_path / "tmproot"
        self.tmp_root.mkdir()
        self.bin = tmp_path / "bin" / "tomato_gen"
        self.bin.parent.mkdir()
        self.bin.write_text("#!/bin/sh\n")
        self.run = _FakeRun()
        self.db = _FakeDB()
        self.glb_calls: list[tuple[str, object]] = []
        self.registered: list[dict] = []
        self.obj_existed_at_convert: list[bool] = []

        empty_path = tmp_path / "emptypath"
        empty_path.mkdir()
        monkeypatch.setenv("PATH", str(empty_path))
        monkeypatch.delenv("HELIOS_TOMATO_BIN", raising=False)
        monkeypatch.setattr(subprocess, "run", self.run)
        monkeypatch.setattr(tempfile, "tempdir", str(self.tmp_root))

        import app.database
        import app.mesh_convert
        import scripts.helios_glb

        monkeypatch.setattr(app.database, "SessionLocal", lambda: self.db)
        monkeypatch.setattr(app.mesh_convert, "to_glb", self._to_glb)
        monkeypatch.setattr(scripts.helios_glb, "DEFAULT_BLENDER", str(tmp_path / "no-blender"))
        monkeypatch.setattr(gh.ingest, "register_output", self._register)

    def _to_glb(self, path, *, max_faces=None):
        self.glb_calls.append((path, max_faces))
        self.obj_existed_at_convert.append(Path(path).is_file())
        return b"glb:" + Path(path).name.encode()

    def _register(self, db, **kw):
        self.registered.append(kw)
        return SimpleNamespace(id=len(self.registered)), True

    def main(self, *args):
        self.mp.setattr(sys, "argv", ["generate_helios.py", *args])
        return gh.main()

    def report(self):
        out = self.capsys.readouterr().out
        line = [ln for ln in out.splitlines() if ln.startswith("{'hosted'")]
        assert len(line) == 1, out
        import ast

        return ast.literal_eval(line[0])


@pytest.fixture
def h(monkeypatch, tmp_path, capsys):
    return _Harness(monkeypatch, tmp_path, capsys)


# --- -n above ingest_helios' default limit -------------------------------------------------------


def test_more_than_ten_seeds_are_all_ingested(h):
    """`-n` is the number of plants to generate; all of them are ingested, not the first 10."""
    assert h.main("--bin", str(h.bin), "-n", "12", "--no-score", "--no-texture") == 0
    assert len(h.run.calls) == 12
    report = h.report()
    assert report["hosted"] == 12
    assert [r["title"] for r in h.registered] == [f"tomato_{i}" for i in range(12)]


@pytest.mark.parametrize("n", [1, 3, 10, 11, 25])
def test_every_generated_plant_is_ingested_and_scratch_removed(h, n):
    assert h.main("--bin", str(h.bin), "-n", str(n), "--no-score", "--no-texture") == 0
    assert h.report() == {"hosted": n, "skipped": 0, "errors": 0, "by_variant": {"tomato": n}}
    assert [c[2] for c in h.run.calls] == [str(i) for i in range(n)]
    assert list(h.tmp_root.iterdir()) == []


@pytest.mark.parametrize("n", ["0", "-3"])
def test_no_seeds_returns_1(h, n):
    assert h.main("--bin", str(h.bin), "-n", n, "--no-score", "--no-texture") == 1
    assert h.run.calls == [] and h.registered == []
    assert list(h.tmp_root.iterdir()) == []


# --- a relative --bin runs the file that was checked ---------------------------------------------


def test_relative_bin_runs_the_file_that_was_checked(h, monkeypatch, tmp_path):
    """`--bin tomato_gen` passes the exists() check against the cwd, so the cwd file is what runs.

    exec looks a slash-less name up on PATH only: it either fails every seed or runs a different
    `tomato_gen` that happens to be on PATH.
    """
    monkeypatch.chdir(h.bin.parent)
    other = tmp_path / "onpath"
    other.mkdir()
    (other / "tomato_gen").write_text("#!/bin/sh\n")
    (other / "tomato_gen").chmod(0o755)
    monkeypatch.setenv("PATH", str(other))

    assert h.main("--bin", "tomato_gen", "-n", "2", "--no-score", "--no-texture") == 0
    assert all(Path(c[0]).is_absolute() for c in h.run.calls)
    assert [Path(c[0]).resolve() for c in h.run.calls] == [h.bin.resolve()] * 2
    assert h.report()["hosted"] == 2


def test_relative_bin_with_no_path_copy_still_runs(h, monkeypatch):
    monkeypatch.chdir(h.bin.parent)
    assert h.main("--bin", "tomato_gen", "-n", "1", "--no-score", "--no-texture") == 0
    assert h.report()["hosted"] == 1


def test_absolute_bin_is_run_as_given(h):
    assert h.main("--bin", str(h.bin), "-n", "1", "--no-score", "--no-texture") == 0
    assert h.run.calls[0][0] == str(h.bin)
    assert h.run.calls[0][2] == "0"


def test_missing_bin_returns_1_without_running(h, tmp_path):
    assert h.main("--bin", str(tmp_path / "nope"), "-n", "2") == 1
    assert h.run.calls == []
    assert list(h.tmp_root.iterdir()) == []


# --- the OBJ scratch directory -------------------------------------------------------------------


def test_scratch_dir_removed_after_a_successful_run(h):
    assert h.main("--bin", str(h.bin), "-n", "2", "--no-score", "--no-texture") == 0
    assert h.obj_existed_at_convert == [True, True]  # OBJs live while they are converted
    assert list(h.tmp_root.iterdir()) == []


def test_scratch_dir_removed_when_no_obj_is_produced(h):
    h.run.fail = {0: subprocess.CalledProcessError(3, "tomato_gen")}
    assert h.main("--bin", str(h.bin), "-n", "1", "--no-score", "--no-texture") == 1
    assert list(h.tmp_root.iterdir()) == []


def test_scratch_dir_removed_when_ingest_raises(h):
    h.db.task = None  # subject task missing -> ingest_helios raises RuntimeError
    with pytest.raises(RuntimeError, match="subject task not found"):
        h.main("--bin", str(h.bin), "-n", "1", "--no-score", "--no-texture")
    assert h.db.closed
    assert list(h.tmp_root.iterdir()) == []


# --- a binary that cannot be executed ------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        OSError(errno.ENOEXEC, "Exec format error"),  # built for another arch
        PermissionError(errno.EACCES, "Permission denied"),  # not chmod +x
    ],
    ids=["enoexec", "eacces"],
)
def test_unexecutable_bin_is_a_seed_failure_not_a_crash(h, exc):
    h.run.fail = {0: exc, 1: exc}
    assert h.main("--bin", str(h.bin), "-n", "2", "--no-score", "--no-texture") == 1
    out = h.capsys.readouterr().out
    assert "helios seed 0 failed" in out and "helios seed 1 failed" in out
    assert list(h.tmp_root.iterdir()) == []


def test_one_failing_seed_does_not_stop_the_others(h):
    h.run.fail = {
        0: subprocess.CalledProcessError(1, "tomato_gen"),
        1: subprocess.TimeoutExpired("tomato_gen", 600),
    }
    assert h.main("--bin", str(h.bin), "-n", "3", "--no-score", "--no-texture") == 0
    assert [r["title"] for r in h.registered] == ["tomato_2"]


def test_seed_that_exits_0_without_writing_is_dropped(h, monkeypatch):
    def run(argv, check=False, timeout=None):
        h.run.calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert h.main("--bin", str(h.bin), "-n", "2", "--no-score", "--no-texture") == 1
    assert h.registered == []


# --- --max-faces ---------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["-1", "-150000"])
def test_negative_max_faces_is_refused_before_generating(h, bad):
    """A negative budget made every plant fail in trimesh after all of them were generated."""
    with pytest.raises(SystemExit) as ei:
        h.main("--bin", str(h.bin), "-n", "2", "--max-faces", bad, "--no-texture")
    assert ei.value.code == 2
    assert h.run.calls == []
    assert "--max-faces" in h.capsys.readouterr().err


@pytest.mark.parametrize(("arg", "want"), [("0", None), ("500", 500), (None, 150_000)])
def test_max_faces_reaches_the_flat_converter(h, arg, want):
    extra = [] if arg is None else ["--max-faces", arg]
    assert h.main("--bin", str(h.bin), "-n", "1", "--no-score", "--no-texture", *extra) == 0
    assert [mf for _p, mf in h.glb_calls] == [want]


# --- caveat, scoring and the textured path --------------------------------------------------------


def test_default_caveat_and_empty_caveat(h):
    assert h.main("--bin", str(h.bin), "-n", "1", "--no-score", "--no-texture") == 0
    assert h.registered[-1]["meta"]["caveat"] == gh.HELIOS_CAVEAT
    assert h.main("--bin", str(h.bin), "-n", "1", "--no-score", "--no-texture", "--caveat", "") == 0
    assert "caveat" not in h.registered[-1]["meta"]


def test_score_runs_unless_no_score(h, monkeypatch):
    import app.recon_service

    scored = []
    monkeypatch.setattr(app.recon_service, "score_and_store", lambda db, out: scored.append(out.id))
    assert h.main("--bin", str(h.bin), "-n", "2", "--no-texture") == 0
    assert scored == [1, 2]
    assert h.main("--bin", str(h.bin), "-n", "1", "--no-texture", "--no-score") == 0
    assert scored == [1, 2]


def test_textured_path_used_when_blender_and_texture_exist(h, monkeypatch, tmp_path):
    import scripts.helios_glb

    blender = tmp_path / "blender"
    tex = tmp_path / "leaf.png"
    blender.write_text("")
    tex.write_bytes(b"")
    monkeypatch.setattr(scripts.helios_glb, "DEFAULT_BLENDER", str(blender))
    monkeypatch.setattr(scripts.helios_glb, "DEFAULT_LEAF_TEX", str(tex))
    textured = []
    monkeypatch.setattr(
        scripts.helios_glb, "to_textured_glb", lambda p: textured.append(p) or b"textured"
    )
    assert h.main("--bin", str(h.bin), "-n", "1", "--no-score") == 0
    assert len(textured) == 1 and h.glb_calls == []
    assert h.registered[0]["data"] == b"textured"


def test_flat_path_when_blender_missing(h, capsys):
    assert h.main("--bin", str(h.bin), "-n", "1", "--no-score") == 0
    assert len(h.glb_calls) == 1
    assert "flat/untextured" in capsys.readouterr().out


def test_bin_default_comes_from_env(h, monkeypatch):
    monkeypatch.setenv("HELIOS_TOMATO_BIN", str(h.bin))
    assert h.main("-n", "1", "--no-score", "--no-texture") == 0
    assert h.run.calls[0][0] == str(h.bin)


# --- ingest_helios batch edges -------------------------------------------------------------------


def _glb(path):
    return b"glb"


def _ingest(db, paths, monkeypatch, **kw):
    registered = []

    def reg(_db, **k):
        registered.append(k)
        return SimpleNamespace(id=len(registered)), True

    monkeypatch.setattr(gh.ingest, "register_output", reg)
    return gh.ingest_helios(db, paths, to_glb=kw.pop("to_glb", _glb), **kw), registered


@pytest.mark.parametrize("bad", [None, 5, b"bytes.obj"], ids=["none", "int", "bytes"])
def test_a_bad_path_item_is_scoped_to_that_item(monkeypatch, capsys, bad):
    """One record that is not a path is counted as an error; the rest of the batch is hosted."""
    report, registered = _ingest(_FakeDB(), ["a/p0.obj", bad, "a/p2.obj"], monkeypatch)
    assert report == {"hosted": 2, "skipped": 0, "errors": 1, "by_variant": {"tomato": 2}}
    assert [r["title"] for r in registered] == ["p0", "p2"]
    assert f"error {bad!r}" in capsys.readouterr().out


def test_pathlike_items_are_accepted(monkeypatch):
    report, registered = _ingest(_FakeDB(), [Path("x/ué.obj")], monkeypatch)
    assert report["hosted"] == 1
    assert registered[0]["title"] == "ué"


@pytest.mark.parametrize("bad", [-1, -10])
def test_negative_limit_is_refused(monkeypatch, bad):
    """A negative limit sliced from the end, silently dropping the last plants."""
    seen = []
    with pytest.raises(ValueError, match="limit"):
        _ingest(
            _FakeDB(),
            ["a.obj", "b.obj", "c.obj"],
            monkeypatch,
            limit=bad,
            to_glb=lambda p: seen.append(p) or b"g",
        )
    assert seen == []


@pytest.mark.parametrize(("limit", "n"), [(0, 0), (2, 2), (None, 3), (10, 3)])
def test_limit_none_or_non_negative(monkeypatch, limit, n):
    report, registered = _ingest(_FakeDB(), ["a.obj", "b.obj", "c.obj"], monkeypatch, limit=limit)
    assert report["hosted"] == n
    assert [r["title"] for r in registered] == ["a", "b", "c"][:n]


def test_missing_task_raises_before_converting(monkeypatch):
    seen = []
    with pytest.raises(RuntimeError, match="subject task not found"):
        _ingest(_FakeDB(task=None), ["a.obj"], monkeypatch, to_glb=lambda p: seen.append(p))
    assert seen == []


def test_failing_rollback_does_not_abort_the_batch(monkeypatch):
    db = _FakeDB()

    def bad_rollback():
        db.rollbacks += 1
        raise RuntimeError("connection gone")

    db.rollback = bad_rollback

    def to_glb(p):
        if "bad" in p:
            raise RuntimeError("blender crashed")
        return b"g"

    def score(_db, out):
        raise RuntimeError("scorer down")

    report, _ = _ingest(db, ["bad.obj", "ok.obj"], monkeypatch, to_glb=to_glb, score_fn=score)
    assert report == {"hosted": 1, "skipped": 0, "errors": 1, "by_variant": {"tomato": 1}}
    assert db.rollbacks == 2


def test_mesh_convert_error_is_a_skip(monkeypatch):
    def to_glb(p):
        raise MeshConvertError("no faces")

    db = _FakeDB()
    report, registered = _ingest(db, ["a.obj"], monkeypatch, to_glb=to_glb)
    assert report == {"hosted": 0, "skipped": 1, "errors": 0, "by_variant": {}}
    assert registered == [] and db.rollbacks == 0
