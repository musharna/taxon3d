"""`scripts/generate_partcrafter.py` main() and batch edges, with subprocess, Blender and the DB faked.

The fake `subprocess.run` keeps the two behaviours of the real tools that this module depends on:

* a child started with `cwd=` resolves a relative executable, a relative argument and a relative
  `PYTHONPATH` entry against that `cwd`, not the caller's directory (POSIX `subprocess` and
  PartCrafter's own `open(image_path)` / `import src`);
* `blender -b -P script.py` exits 0 when the script raises, unless `--python-exit-code N` comes
  before `-P` (Blender's documented default is 0, "disabled").
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.database
from scripts import generate_partcrafter as gp

GLB = b"glTF-raw-high-poly"


class FakeRun:
    """Stand-in for subprocess.run covering the PartCrafter inference and the Blender decimate."""

    def __init__(self, *, infer="ok", blender="ok"):
        self.infer = infer  # ok | fail | timeout | no_output
        self.blender = blender  # ok | fail | script_error
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, cmd, **kw):
        cmd = list(cmd)
        self.calls.append((cmd, kw))
        if "scripts/inference_partcrafter.py" in cmd:
            return self._infer(cmd, kw)
        return self._blender(cmd, kw)

    def _infer(self, cmd, kw):
        cwd = kw["cwd"]
        if not os.path.exists(os.path.join(cwd, cmd[0])):
            raise FileNotFoundError(2, "No such file or directory", cmd[0])
        if self.infer == "timeout":
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
        if self.infer == "fail":
            raise subprocess.CalledProcessError(1, cmd)
        # PartCrafter imports `src.*` through PYTHONPATH and opens --image_path, both from cwd.
        pythonpath = kw["env"]["PYTHONPATH"]
        image = cmd[cmd.index("--image_path") + 1]
        if not os.path.isdir(os.path.join(cwd, pythonpath, "src")):
            raise subprocess.CalledProcessError(1, cmd, stderr="ModuleNotFoundError: src")
        if not os.path.isfile(os.path.join(cwd, image)):
            raise subprocess.CalledProcessError(1, cmd, stderr=f"FileNotFoundError: {image}")
        if self.infer == "no_output":
            return subprocess.CompletedProcess(cmd, 0)
        out_dir = Path(cwd, cmd[cmd.index("--output_dir") + 1]) / cmd[cmd.index("--tag") + 1]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "object.glb").write_bytes(GLB)
        return subprocess.CompletedProcess(cmd, 0)

    def _blender(self, cmd, kw):
        if self.blender == "fail":
            raise subprocess.CalledProcessError(1, cmd)
        a = json.loads(cmd[cmd.index("--") + 1])
        if self.blender == "script_error":
            # The decimate script raised: Blender reports it and exits 0 unless told otherwise.
            exit_flag = "--python-exit-code"
            before_p = cmd[: cmd.index("-P")]
            if exit_flag in before_p and before_p[before_p.index(exit_flag) + 1] != "0":
                raise subprocess.CalledProcessError(1, cmd)
            return subprocess.CompletedProcess(cmd, 0)
        Path(a["out"]).write_bytes(b"glTF-decimated:" + Path(a["src"]).read_bytes())
        return subprocess.CompletedProcess(cmd, 0)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """A PartCrafter checkout, env python, Blender and photo on disk; DB and ingest recorded."""
    pc_dir = tmp_path / "PartCrafter"
    (pc_dir / "src").mkdir(parents=True)
    pc_py = tmp_path / "envs" / "partcrafter" / "bin" / "python"
    pc_py.parent.mkdir(parents=True)
    pc_py.write_text("#!/bin/sh\n")
    blender = tmp_path / "blender" / "blender"
    blender.parent.mkdir()
    blender.write_text("#!/bin/sh\n")
    image = tmp_path / "photos" / "tomato.jpg"
    image.parent.mkdir()
    image.write_bytes(b"jpeg")

    workdirs: list[Path] = []
    real_mkdtemp = tempfile.mkdtemp

    def mkdtemp(*a, **kw):
        kw["dir"] = str(tmp_path)
        d = real_mkdtemp(*a, **kw)
        workdirs.append(Path(d))
        return d

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)

    closed = []
    monkeypatch.setattr(
        app.database, "SessionLocal", lambda: SimpleNamespace(close=lambda: closed.append(1))
    )

    ingested: list[dict] = []

    def fake_ingest(db, items, *, to_glb, score_fn=None, variant, task_title):
        items = list(items)
        ingested.append(
            {
                "items": items,
                "bytes": [to_glb(p) if Path(p).is_file() else None for p, _ in items],
                "score_fn": score_fn,
                "variant": variant,
                "task_title": task_title,
            }
        )
        return {"hosted": len(items), "skipped": 0, "errors": 0, "by_variant": {variant: 1}}

    monkeypatch.setattr(gp, "ingest_partcrafter", fake_ingest)

    def run_main(*argv, run=None):
        fake = run or FakeRun()
        monkeypatch.setattr(subprocess, "run", fake)
        monkeypatch.setattr(sys, "argv", ["generate_partcrafter.py", *argv])
        rc = gp.main()
        return rc, fake

    return SimpleNamespace(
        tmp=tmp_path,
        pc_dir=pc_dir,
        pc_py=pc_py,
        blender=blender,
        image=image,
        workdirs=workdirs,
        ingested=ingested,
        closed=closed,
        run_main=run_main,
    )


def _abs_args(h, **over):
    args = {
        "--pc-dir": str(h.pc_dir),
        "--pc-python": str(h.pc_py),
        "--blender": str(h.blender),
        "--image": str(h.image),
    }
    args.update(over)
    return [x for kv in args.items() for x in kv]


# --- positive controls: the valid paths ---------------------------------------------------------


def test_main_happy_path_decimates_then_ingests(harness):
    rc, fake = harness.run_main(*_abs_args(harness), "--crop", "maize", "--num-parts", "5")
    assert rc == 0
    infer_cmd, infer_kw = fake.calls[0]
    assert infer_cmd[0] == str(harness.pc_py)
    assert infer_cmd[infer_cmd.index("--num_parts") + 1] == "5"
    assert infer_cmd[infer_cmd.index("--tag") + 1] == "maize"
    assert infer_kw["cwd"] == str(harness.pc_dir)
    assert infer_kw["env"]["PYTHONPATH"] == str(harness.pc_dir)
    assert infer_kw["env"]["CUDA_HOME"] == str(harness.pc_py.parent.parent)
    assert infer_kw["check"] is True
    (rec,) = harness.ingested
    assert rec["variant"] == "maize"
    assert rec["task_title"] == gp.MAIZE_TITLE
    assert rec["items"][0][1] == 5
    assert Path(rec["items"][0][0]).name == "maize_decimated.glb"
    assert rec["bytes"] == [b"glTF-decimated:" + GLB]
    assert rec["score_fn"] is not None
    assert harness.closed == [1]


def test_main_no_score_passes_no_scorer(harness):
    rc, _ = harness.run_main(*_abs_args(harness), "--no-score")
    assert rc == 0
    assert harness.ingested[0]["score_fn"] is None


def test_main_without_blender_ingests_full_res(harness):
    rc, fake = harness.run_main(*_abs_args(harness, **{"--blender": str(harness.tmp / "nope")}))
    assert rc == 0
    assert len(fake.calls) == 1  # inference only
    assert harness.ingested[0]["bytes"] == [GLB]


def test_main_default_image_is_the_crops_reference_photo(harness, monkeypatch):
    # The real CC photos are gitignored; point the crop at one on disk. An absolute entry joined
    # onto the repo root is itself, so this exercises the same `repo / crop["image"]` line.
    monkeypatch.setitem(gp.CROPS, "rose", {**gp.CROPS["rose"], "image": str(harness.image)})
    args = _abs_args(harness)
    i = args.index("--image")
    del args[i : i + 2]
    rc, fake = harness.run_main(*args, "--crop", "rose")
    assert rc == 0
    cmd = fake.calls[0][0]
    assert Path(cmd[cmd.index("--image_path") + 1]) == harness.image
    assert harness.ingested[0]["task_title"] == gp.ROSE_TITLE


def test_main_missing_default_photo_exits_1_before_any_subprocess(harness, monkeypatch):
    monkeypatch.setitem(
        gp.CROPS, "rose", {**gp.CROPS["rose"], "image": str(harness.tmp / "gone.jpg")}
    )
    args = _abs_args(harness)
    i = args.index("--image")
    del args[i : i + 2]
    rc, fake = harness.run_main(*args, "--crop", "rose")
    assert rc == 1 and fake.calls == []


@pytest.mark.parametrize(
    "missing,mode",
    [
        ("--pc-python", None),
        ("--image", None),
        (None, ("infer", "fail")),
        (None, ("infer", "timeout")),
        (None, ("infer", "no_output")),
        (None, ("blender", "fail")),
    ],
)
def test_main_failures_exit_1_and_ingest_nothing(harness, missing, mode):
    over = {missing: str(harness.tmp / "absent")} if missing else {}
    run = FakeRun(**{mode[0]: mode[1]}) if mode else FakeRun()
    rc, _ = harness.run_main(*_abs_args(harness, **over), run=run)
    assert rc == 1
    assert harness.ingested == []


def test_main_blender_is_told_to_fail_on_a_script_exception(harness):
    rc, fake = harness.run_main(*_abs_args(harness))
    assert rc == 0
    blender_cmd = fake.calls[1][0]
    flag = blender_cmd.index("--python-exit-code")
    assert flag < blender_cmd.index("-P") and blender_cmd[flag + 1] != "0"


# --- regressions: each of these failed on the unfixed module ------------------------------------


def test_relative_image_is_found_from_the_callers_directory(harness, monkeypatch):
    """--image photos/tomato.jpg passed the existence check from the caller's directory, then was
    handed to PartCrafter as-is, which opened it relative to --pc-dir and failed."""
    monkeypatch.chdir(harness.tmp)
    rc, fake = harness.run_main(*_abs_args(harness, **{"--image": "photos/tomato.jpg"}))
    assert rc == 0
    image_arg = fake.calls[0][0][fake.calls[0][0].index("--image_path") + 1]
    assert Path(image_arg) == harness.image


def test_relative_pc_python_and_pc_dir_resolve_from_the_callers_directory(harness, monkeypatch):
    """A relative --pc-python passed `exists()` here but was resolved against cwd=pc_dir by the
    child (FileNotFoundError); a relative --pc-dir became a PYTHONPATH entry relative to itself."""
    monkeypatch.chdir(harness.tmp)
    rc, fake = harness.run_main(
        *_abs_args(
            harness,
            **{"--pc-dir": "PartCrafter", "--pc-python": "envs/partcrafter/bin/python"},
        )
    )
    assert rc == 0
    cmd, kw = fake.calls[0]
    assert Path(kw["env"]["PYTHONPATH"]) == harness.pc_dir
    assert Path(kw["env"]["CUDA_HOME"]) == harness.pc_py.parent.parent


def test_pc_python_symlink_is_not_resolved_out_of_its_env(harness, tmp_path):
    """The fix makes paths absolute without resolving symlinks: a venv's bin/python links to the
    base interpreter, and resolving it would point CUDA_HOME outside the env."""
    base = tmp_path / "base" / "bin" / "python3"
    base.parent.mkdir(parents=True)
    base.write_text("#!/bin/sh\n")
    link = tmp_path / "venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.symlink_to(base)
    rc, fake = harness.run_main(*_abs_args(harness, **{"--pc-python": str(link)}))
    assert rc == 0
    cmd, kw = fake.calls[0]
    assert cmd[0] == str(link)
    assert kw["env"]["CUDA_HOME"] == str(tmp_path / "venv")


def test_a_decimate_script_exception_is_a_failure_not_a_silent_ingest(harness):
    """Blender exits 0 when the -P script raises, so check=True never fired: main went on to ingest
    a file that was never written, logged an ingest error, and exited 0."""
    rc, _ = harness.run_main(*_abs_args(harness), run=FakeRun(blender="script_error"))
    assert rc == 1
    assert harness.ingested == []


def test_a_decimate_that_writes_nothing_is_a_failure(harness):
    """Guard for a Blender that exits 0 without the exit-code flag taking effect: no file → 1."""

    class NoOutput(FakeRun):
        def _blender(self, cmd, kw):
            return subprocess.CompletedProcess(cmd, 0)

    rc, _ = harness.run_main(*_abs_args(harness), run=NoOutput())
    assert rc == 1
    assert harness.ingested == []


@pytest.mark.parametrize(
    "run",
    [
        FakeRun(),
        FakeRun(infer="fail"),
        FakeRun(infer="no_output"),
        FakeRun(blender="fail"),
        FakeRun(blender="script_error"),
    ],
    ids=["ok", "infer-fail", "no-output", "blender-fail", "script-error"],
)
def test_the_work_directory_is_removed_on_every_exit(harness, run):
    """mkdtemp's directory (the full-res and decimated GLBs) was never removed, on any path."""
    harness.run_main(*_abs_args(harness), run=run)
    (work,) = harness.workdirs
    assert not work.exists()


def test_the_work_directory_is_removed_when_ingest_raises(harness, monkeypatch):
    def missing_task(*a, **kw):
        raise RuntimeError("subject task not found")

    monkeypatch.setattr(gp, "ingest_partcrafter", missing_task)
    with pytest.raises(RuntimeError):
        harness.run_main(*_abs_args(harness))
    (work,) = harness.workdirs
    assert not work.exists()
    assert harness.closed == [1]


def test_running_the_file_exits_with_mains_status(harness, monkeypatch):
    import runpy

    monkeypatch.setattr(sys, "path", list(sys.path))  # the script prepends the repo root
    monkeypatch.setattr(
        sys, "argv", ["generate_partcrafter.py", "--pc-python", str(harness.tmp / "absent")]
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(gp.__file__, run_name="__main__")
    assert exc.value.code == 1
