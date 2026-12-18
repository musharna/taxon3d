"""`scripts/generate_lpy.main()` with the L-Py subprocess, the DB session and the ingest stubbed.

Nothing here starts a process, opens the suite's database or reads a real OBJ: `subprocess.run`
is a stand-in that writes (or does not write) the OBJ the runner would, `SessionLocal` hands out
a recording session, and `ingest_lpy` is replaced by a recorder, so each test reads exactly what
`main()` passed on and what it left on disk. `tempfile.tempdir` points at a directory of the
test's own, so a work directory `main()` forgets is visible as a leftover entry there.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

import app.database
from app import recon_service
from scripts import generate_lpy
from scripts.lpy_glb import obj_to_glb

REPO = Path(generate_lpy.__file__).resolve().parent.parent


class _Session:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A fake `lpy` python, a private temp root, a recording session and a recording ingest."""
    lpy_python = tmp_path / "lpy-python"
    lpy_python.write_text("#!/bin/sh\n")
    tmp_root = tmp_path / "tmp"
    tmp_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_root))

    state = {
        "runs": [],
        "ingests": [],
        "sessions": [],
        "write_obj": True,
        "run_error": None,
        "ingest_error": None,
    }

    def fake_run(cmd, **kw):
        state["runs"].append((list(cmd), kw))
        if state["run_error"] is not None:
            raise state["run_error"]
        if state["write_obj"]:
            Path(cmd[3]).write_text("v 0 0 0\n")
            Path(cmd[3]).with_suffix(".mtl").write_text("newmtl leaf\n")
        return subprocess.CompletedProcess(cmd, 0)

    def fake_session():
        s = _Session()
        state["sessions"].append(s)
        return s

    def fake_ingest(db, obj_paths, **kw):
        # What the ingest sees on disk at the moment it runs: the OBJ must still be there.
        state["ingests"].append(
            {
                "db": db,
                "paths": list(obj_paths),
                "exists": [Path(p).exists() for p in obj_paths],
                **kw,
            }
        )
        if state["ingest_error"] is not None:
            raise state["ingest_error"]
        return {"hosted": 1, "skipped": 0, "errors": 0, "by_variant": {kw["variant"]: 1}}

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(app.database, "SessionLocal", fake_session)
    monkeypatch.setattr(generate_lpy, "ingest_lpy", fake_ingest)

    def run_main(*argv):
        monkeypatch.setattr("sys.argv", ["generate_lpy.py", "--lpy-python", str(lpy_python), *argv])
        return generate_lpy.main()

    state["run_main"] = run_main
    state["tmp_root"] = tmp_root
    state["lpy_python"] = lpy_python
    return state


def _leftovers(env):
    return sorted(p.name for p in env["tmp_root"].iterdir())


# --- the work directory is removed on every path (regression) -------------------------------


def test_main_removes_its_work_dir_after_a_successful_ingest(env, capsys):
    assert env["run_main"]() == 0
    # positive control: the OBJ existed while the ingest read it ...
    (ing,) = env["ingests"]
    assert ing["exists"] == [True]
    assert Path(ing["paths"][0]).parent.parent == env["tmp_root"]
    # ... and nothing of the run is left behind once main() returns
    assert _leftovers(env) == []


def test_main_removes_its_work_dir_when_the_lpy_run_fails(env, capsys):
    env["run_error"] = subprocess.CalledProcessError(2, ["lpy"])
    assert env["run_main"]() == 1
    assert "lpy run failed" in capsys.readouterr().out
    assert env["ingests"] == []
    assert _leftovers(env) == []


def test_main_removes_its_work_dir_when_the_lpy_run_times_out(env, capsys):
    env["run_error"] = subprocess.TimeoutExpired(["lpy"], 300)
    assert env["run_main"]() == 1
    assert "lpy run failed" in capsys.readouterr().out
    assert _leftovers(env) == []


def test_main_removes_its_work_dir_when_no_obj_is_produced(env, capsys):
    env["write_obj"] = False
    assert env["run_main"]() == 1
    assert "no .obj produced" in capsys.readouterr().out
    assert env["ingests"] == []
    assert _leftovers(env) == []


def test_main_removes_its_work_dir_when_the_ingest_raises(env):
    env["ingest_error"] = RuntimeError("subject task not found: 'x'")
    with pytest.raises(RuntimeError, match=r"^subject task not found: 'x'$"):
        env["run_main"]()
    assert [s.closed for s in env["sessions"]] == [1]  # the session is still closed
    assert _leftovers(env) == []


# --- an L-Py python that cannot be started is a reported failure (regression) ---------------


@pytest.mark.parametrize(
    "err",
    [
        PermissionError(13, "Permission denied"),  # a file without the exec bit, or a directory
        OSError(8, "Exec format error"),  # a file that is not a program
        FileNotFoundError(2, "No such file or directory"),  # removed after the exists() check
    ],
    ids=["permission", "exec-format", "vanished"],
)
def test_main_reports_an_lpy_python_it_cannot_start(env, capsys, err):
    env["run_error"] = err
    assert env["run_main"]() == 1
    assert capsys.readouterr().out == f"  lpy run failed: {err}\n"
    assert env["ingests"] == []
    assert env["sessions"] == []
    assert _leftovers(env) == []


# --- what main() passes on (positive controls) ---------------------------------------------


def test_main_runs_the_runner_on_the_crop_model_and_ingests_with_scoring(env, capsys):
    assert env["run_main"]("--crop", "maize") == 0
    ((cmd, kw),) = env["runs"]
    assert cmd[:3] == [
        str(env["lpy_python"]),
        str(REPO / "scripts/lpy_runner.py"),
        str(REPO / "lpy/maize.lpy"),
    ]
    assert Path(cmd[3]).name == "maize.obj"
    assert kw == {"check": True, "timeout": 300}
    (ing,) = env["ingests"]
    assert ing["paths"] == [cmd[3]]
    assert ing["to_glb"] is obj_to_glb
    assert ing["score_fn"] is recon_service.score_and_store
    assert ing["variant"] == "maize"
    assert ing["task_title"] == "Zea mays — single-image → 3D reconstruction"
    assert ing["db"] is env["sessions"][0]
    assert [s.closed for s in env["sessions"]] == [1]
    assert "{'hosted': 1, 'skipped': 0, 'errors': 0, 'by_variant': {'maize': 1}}" in (
        capsys.readouterr().out
    )


def test_main_no_score_and_model_override(env, tmp_path):
    model = tmp_path / "custom.lpy"
    model.write_text("Axiom: A\n")
    assert env["run_main"]("--crop", "pinus", "--model", str(model), "--no-score") == 0
    ((cmd, _kw),) = env["runs"]
    assert cmd[2] == str(model)
    assert Path(cmd[3]).name == "pinus.obj"
    (ing,) = env["ingests"]
    assert ing["score_fn"] is None
    assert ing["variant"] == "pinus"


def test_main_refuses_a_missing_lpy_python(env, tmp_path, monkeypatch, capsys):
    missing = tmp_path / "no-such-python"
    monkeypatch.setattr("sys.argv", ["generate_lpy.py", "--lpy-python", str(missing)])
    assert generate_lpy.main() == 1
    assert capsys.readouterr().out == (
        f"L-Py env python not found: {missing} — create the conda 'lpy' env first\n"
    )
    assert env["runs"] == []
    assert _leftovers(env) == []


def test_main_lpy_python_defaults_to_the_env_var(env, monkeypatch):
    monkeypatch.setenv("LPY_ENV_PYTHON", str(env["lpy_python"]))
    monkeypatch.setattr("sys.argv", ["generate_lpy.py"])
    assert generate_lpy.main() == 0
    assert env["runs"][0][0][0] == str(env["lpy_python"])


def test_main_refuses_a_missing_model(env, tmp_path, capsys):
    missing = tmp_path / "nope.lpy"
    assert env["run_main"]("--model", str(missing)) == 1
    assert capsys.readouterr().out == f"L-Py model not found: {missing}\n"
    assert env["runs"] == []
    assert _leftovers(env) == []


def test_main_rejects_an_unknown_crop(env, capsys):
    with pytest.raises(SystemExit) as exc:
        env["run_main"]("--crop", "rose")
    assert exc.value.code == 2
    assert "invalid choice: 'rose'" in capsys.readouterr().err
    assert env["runs"] == []


def test_running_the_module_as_a_script_exits_with_mains_code(env, monkeypatch):
    import runpy

    env["run_error"] = subprocess.CalledProcessError(1, ["lpy"])
    monkeypatch.setattr("sys.argv", ["generate_lpy.py", "--lpy-python", str(env["lpy_python"])])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(REPO / "scripts/generate_lpy.py"), run_name="__main__")
    assert exc.value.code == 1
    assert len(env["runs"]) == 1
    assert _leftovers(env) == []
