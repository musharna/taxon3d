"""`commission.run_bpy`, pinned to exact values without Blender (nightly mutation survivors, #195).

run_bpy is the sandbox both code-generation paradigms author their mesh through. The six tests
that drive it against a real Blender (test_commission.py, test_commission_protocol.py,
test_commission_scenery.py) skip where Blender is not installed, and no CI or nightly workflow
installs it. There, one test reached the function at all: it named a Blender that does not exist
and checked for status "error", which was a bug (see "the command itself cannot be started"
below). So the nightly mutation run left 112 of its 138 mutants alive: the command Blender is
started with, the environment and directory the model's script runs in, the wall-clock budget,
and every other result (a timeout, a crashed script, a dead Blender, our own export failing, the
scenery strip, the mesh check) could change with no test failing.

Here Blender is a stand-in for `subprocess.run`. It records the command it is started with and
what the throwaway directory holds at that moment, then does what the test told it to: export a
GLB to the OUT_GLB it was given, exit with a code and a stderr, not come back in time, or refuse
to start at all. The clock run_bpy reads stands still except while the stand-in runs, so a
duration is an exact number. Every test compares whole values, and each test that expects a
failure also sees a good run succeed.

No test here starts a process, and none needs Blender, a GPU or the network.
"""

from __future__ import annotations

import errno
import io
import json
import struct
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import trimesh

from app import commission, mesh_subject

# What a model returns: geometry, and nothing about saving it (the runner owns the export).
_SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add(size=2)\n"

# 1000 numbered five-character lines, so any tail of it says exactly where it starts.
_LONG_STDERR = "".join(f"{n:04d}\n" for n in range(1000))
_ITS_LAST_4000 = "".join(f"{n:04d}\n" for n in range(200, 1000))
_ITS_LAST_2000 = "".join(f"{n:04d}\n" for n in range(600, 1000))


def _organism_on_a_floor() -> bytes:
    """A model that ignored "ONE whole specimen, not a scene": a sphere standing on a big plane."""
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.icosphere(subdivisions=1), geom_name="Organism")
    floor = trimesh.Trimesh(
        vertices=[[-3, -1, -3], [3, -1, -3], [3, -1, 3], [-3, -1, 3]],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )
    scene.add_geometry(floor, geom_name="Plane")
    return scene.export(file_type="glb")


def _no_geometry() -> bytes:
    """What a scene the script emptied exports as: a well-formed GLB with no mesh in it."""
    doc = json.dumps({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}]}).encode()
    doc += b" " * (-len(doc) % 4)
    header = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(doc))
    return header + struct.pack("<I4s", len(doc), b"JSON") + doc


_BOX = trimesh.creation.box().export(file_type="glb")  # 1 mesh, 8 vertices, 12 faces
_ORGANISM_ON_A_FLOOR = _organism_on_a_floor()  # sphere 42 vertices / 80 faces + plane 4 / 2
_NO_GEOMETRY = _no_geometry()


class _Clock:
    """The clock run_bpy reads. It stands still except while the stand-in Blender is running."""

    now = 1000.0

    def monotonic(self) -> float:
        return self.now


class _Blender:
    """Stands in for `subprocess.run`, the one way run_bpy reaches Blender.

    Each call is recorded together with what its working directory held when it was made. Then
    `took` seconds pass and it does what `will` said: raise `raises`, or write `export` to the
    OUT_GLB it was given and exit `returncode` with `stderr`.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.clock = _Clock()
        self.calls: list[NS] = []
        self.will()

    def will(self, *, export=None, returncode=0, stderr="", raises=None, took=2.5) -> None:
        self.export, self.returncode, self.stderr = export, returncode, stderr
        self.raises, self.took = raises, took

    def run(self, *args, **kwargs):
        cwd, env = kwargs.get("cwd"), kwargs.get("env")
        files = {p.name: p.read_text() for p in Path(cwd).iterdir()} if cwd else None
        seen = {**kwargs, "env": dict(env)} if isinstance(env, dict) else dict(kwargs)
        self.calls.append(NS(args=args, kwargs=seen, files=files))
        self.clock.now += self.took
        if self.raises is not None:
            raise self.raises
        if self.export is not None:
            target = Path(env["OUT_GLB"])
            # A wrong OUT_GLB must fail the test, not leave a file somewhere in the checkout.
            assert target.parent == self.root, f"Blender was told to export to {target}"
            target.write_bytes(self.export)
        return subprocess.CompletedProcess(args[0], self.returncode, "Blender 4.2.0\n", self.stderr)


def _stand_in(monkeypatch, tmp_path) -> _Blender:
    """Give `commission`, and nothing else in the process, a scripted Blender and clock."""
    fake = _Blender(tmp_path)
    scripted = NS(run=fake.run, TimeoutExpired=subprocess.TimeoutExpired)
    monkeypatch.setattr(commission, "subprocess", scripted)
    monkeypatch.setattr(commission, "time", fake.clock)
    return fake


@pytest.fixture
def blender(monkeypatch, tmp_path):
    return _stand_in(monkeypatch, tmp_path)


def _then_a_good_run_is_ok(blender, tmp_path) -> None:
    """The valid run every refusal here sits beside: Blender exits 0 having exported a box."""
    out = tmp_path / "good.glb"
    blender.will(export=_BOX)

    assert commission.run_bpy(_SCRIPT, out_glb=out) == {
        "status": "ok",
        "stderr": "",
        "duration_ms": 2500,
        "glb_path": str(out),
        "mesh_stats": {"meshes": 1, "vertices": 8, "faces": 12},
    }


# --- what Blender is started with ----------------------------------------------------------------


def test_blender_is_started_headless_on_our_runner_in_a_throwaway_directory(blender, tmp_path):
    """The whole call, with every default. The model's script is not what Blender is pointed at:
    our runner is, and it execs the script and owns the export."""
    out = tmp_path / "out.glb"
    blender.will(export=_BOX)

    res = commission.run_bpy(_SCRIPT, out_glb=out)

    (call,) = blender.calls
    cwd = call.kwargs["cwd"]
    assert call.args == (["blender", "--background", "--python", f"{cwd}/runner.py"],)
    # The child publishes its pid (its process group's id) so the whole group can be killed.
    assert callable(call.kwargs.pop("preexec_fn"))
    assert call.kwargs == {
        "env": {**commission._sandbox_env(out), "GEN_SCRIPT": f"{cwd}/gen.py"},
        "cwd": cwd,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",  # whatever the locale: the script's output is not ours to trust
        "errors": "replace",
        "timeout": 120,
        "start_new_session": True,  # one process group holding everything the script starts
    }
    # The directory the script runs in was made for this run under the system temp directory. It
    # held the model's script and our runner, nothing else, and it is gone once the run is over.
    assert call.files == {"gen.py": _SCRIPT, "runner.py": commission.RUNNER_SRC}
    assert type(cwd) is str and Path(cwd).parent == Path(tempfile.gettempdir())
    assert not Path(cwd).exists()
    assert res == {
        "status": "ok",
        "stderr": "",
        "duration_ms": 2500,
        "glb_path": str(out),
        "mesh_stats": {"meshes": 1, "vertices": 8, "faces": 12},
    }
    assert type(res["duration_ms"]) is int


def test_the_script_is_told_where_it_is_and_where_to_export_and_never_gets_our_keys(
    blender, tmp_path, monkeypatch
):
    """The model's script is untrusted code. It runs with the parent's environment minus anything
    that looks like a secret, plus the two paths the runner reads."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-not-a-real-key")
    monkeypatch.setenv("BIO3D_RUN_BPY_PROBE", "kept")
    out = tmp_path / "out.glb"
    blender.will(export=_BOX)

    commission.run_bpy(_SCRIPT, out_glb=out)

    (call,) = blender.calls
    env = call.kwargs["env"]
    assert env["OUT_GLB"] == str(out)
    assert env["GEN_SCRIPT"] == f"{call.kwargs['cwd']}/gen.py"
    assert env["BIO3D_RUN_BPY_PROBE"] == "kept"
    assert "OPENROUTER_API_KEY" not in env


@pytest.mark.parametrize(
    ("prefix", "wrapped_in"),
    [
        (None, []),
        ([], []),
        (["heavy-run"], ["heavy-run"]),
        (["heavy-run", "unshare", "-rn"], ["heavy-run", "unshare", "-rn"]),
    ],
)
def test_a_sandbox_prefix_wraps_the_command_and_the_callers_blender_and_budget_are_used(
    blender, tmp_path, prefix, wrapped_in
):
    out = str(tmp_path / "out.glb")  # a str, as agentic_generate passes it
    blender.will(export=_BOX)

    res = commission.run_bpy(
        _SCRIPT,
        out_glb=out,
        timeout_s=7,
        blender_bin="/opt/blender-4.2/blender",
        sandbox_prefix=prefix,
    )

    (call,) = blender.calls
    runner = f"{call.kwargs['cwd']}/runner.py"
    assert call.args == (
        [*wrapped_in, "/opt/blender-4.2/blender", "--background", "--python", runner],
    )
    assert call.kwargs["timeout"] == 7
    assert prefix is None or prefix == wrapped_in  # the caller's list is not altered
    assert res == {
        "status": "ok",
        "stderr": "",
        "duration_ms": 2500,
        "glb_path": out,
        "mesh_stats": {"meshes": 1, "vertices": 8, "faces": 12},
    }


# --- runs that fail -------------------------------------------------------------------------------


def test_a_run_past_its_budget_is_a_timeout_reported_at_the_budget(blender, tmp_path):
    """The duration of a timeout is the budget it was given, in whole milliseconds, not the time
    it took to notice and kill the process."""
    blender.will(raises=subprocess.TimeoutExpired(cmd="blender", timeout=7), took=9.5)

    res = commission.run_bpy(_SCRIPT, out_glb=tmp_path / "late.glb", timeout_s=7)

    assert res == {
        "status": "timeout",
        "stderr": "wall-clock timeout",
        "duration_ms": 7000,
        "glb_path": None,
        "mesh_stats": {},
    }
    assert type(res["duration_ms"]) is int
    _then_a_good_run_is_ok(blender, tmp_path)


@pytest.mark.parametrize(
    ("returncode", "status"),
    [
        (3, "script_error"),  # the runner caught the model's exception
        (1, "error"),  # Blender itself gave up
        (-11, "error"),  # Blender was killed by a signal
    ],
)
def test_a_nonzero_exit_is_a_failed_run_carrying_the_end_of_stderr_and_no_mesh(
    blender, tmp_path, returncode, status
):
    """A failed run never yields a mesh, even when the script saved one itself before it died.
    Its stderr is what the repair round hands back to the model, so the END is what is kept."""
    out = tmp_path / "out.glb"
    blender.will(returncode=returncode, stderr=_LONG_STDERR, export=_BOX)

    assert commission.run_bpy(_SCRIPT, out_glb=out) == {
        "status": status,
        "stderr": _ITS_LAST_4000,
        "duration_ms": 2500,
        "glb_path": None,
        "mesh_stats": {},
    }

    # A traceback shorter than the cap comes back whole.
    traceback = "AttributeError: 'Mesh' object has no attribute 'calc_normals'\n"
    blender.will(returncode=returncode, stderr=traceback, took=4.0)

    assert commission.run_bpy(_SCRIPT, out_glb=tmp_path / "short.glb") == {
        "status": status,
        "stderr": traceback,
        "duration_ms": 4000,
        "glb_path": None,
        "mesh_stats": {},
    }
    _then_a_good_run_is_ok(blender, tmp_path)


def test_our_own_export_failing_stops_the_run_instead_of_scoring_the_model(blender, tmp_path):
    """Exit 4 is the runner saying OUR export raised after the model's script ran to completion.
    That is never a result: run_bpy lets classify_exit's HarnessError through, unchanged, with
    the process's stderr in it."""
    stderr = "RuntimeError: Error: export failed\n\n@@BIO3D_HARNESS_EXPORT_ERROR@@\n"
    with pytest.raises(commission.HarnessError) as ours:
        commission.classify_exit(4, stderr=stderr)
    blender.will(returncode=4, stderr=stderr)

    with pytest.raises(commission.HarnessError) as raised:
        commission.run_bpy(_SCRIPT, out_glb=tmp_path / "out.glb")

    assert str(raised.value) == str(ours.value)
    assert repr(stderr) in str(raised.value)
    assert not Path(blender.calls[0].kwargs["cwd"]).exists()  # the throwaway directory still goes
    _then_a_good_run_is_ok(blender, tmp_path)


# --- the command itself cannot be started --------------------------------------------------------

# How every such refusal ends, after the command and the operating system's reason.
_NEVER_RAN = (
    " The model's script never ran: this is OUR sandbox, not the model, so there is nothing to "
    "record."
)


@pytest.mark.parametrize(
    ("prefix", "refusal", "said"),
    [
        (
            [],
            FileNotFoundError(errno.ENOENT, "No such file or directory", "blender"),
            "cannot execute ['blender'] — [Errno 2] No such file or directory: 'blender'.",
        ),
        (
            ["heavy-run"],
            FileNotFoundError(errno.ENOENT, "No such file or directory", "heavy-run"),
            "cannot execute ['heavy-run', 'blender'] — [Errno 2] No such file or directory: "
            "'heavy-run'.",
        ),
        (
            ["heavy-run"],
            PermissionError(errno.EACCES, "Permission denied", "heavy-run"),
            "cannot execute ['heavy-run', 'blender'] — [Errno 13] Permission denied: 'heavy-run'.",
        ),
        (
            [],
            OSError(errno.ENOEXEC, "Exec format error", "blender"),
            "cannot execute ['blender'] — [Errno 8] Exec format error: 'blender'.",
        ),
    ],
    ids=["no-blender", "no-wrapper", "wrapper-not-executable", "blender-not-a-program"],
)
def test_a_command_that_cannot_be_started_stops_the_run_instead_of_scoring_the_model(
    blender, tmp_path, prefix, refusal, said
):
    """No Blender, no wrapper, a file that cannot be executed: the model's script never ran, so
    there is no result to return. (A missing program used to come back as status "error", which
    is what a model's failed attempt looks like, under a message that named Blender even when
    the wrapper was the program that was missing.)"""
    blender.will(raises=refusal)

    with pytest.raises(commission.HarnessError) as raised:
        commission.run_bpy(_SCRIPT, out_glb=tmp_path / "out.glb", sandbox_prefix=prefix)

    assert str(raised.value) == said + _NEVER_RAN
    (call,) = blender.calls  # asked once, not retried
    assert not Path(call.kwargs["cwd"]).exists()  # the throwaway directory still goes
    _then_a_good_run_is_ok(blender, tmp_path)


def test_a_run_that_cannot_start_is_not_handed_back_to_the_model_to_repair(blender, tmp_path):
    """run_with_repair spends a repair round on every run that is not ok. A missing wrapper used
    to be such a run: the model was sent "blender binary not found: blender" twice and asked to
    fix its script. The first run now raises, so the model is asked once and nothing comes back
    to record."""
    asked = []

    def complete_fn(model_id, prompt):
        asked.append((model_id, prompt))
        return _SCRIPT

    def attempt(out):
        return commission.run_with_repair(
            complete_fn=complete_fn,
            run_fn=lambda script, out_glb: commission.run_bpy(
                script, out_glb=out_glb, sandbox_prefix=["heavy-run"]
            ),
            model_id="some/model",
            prompt="Model a fly agaric.",
            out_glb=out,
        )

    blender.will(raises=FileNotFoundError(errno.ENOENT, "No such file or directory", "heavy-run"))

    with pytest.raises(commission.HarnessError) as raised:
        attempt(tmp_path / "out.glb")

    assert str(raised.value) == (
        "cannot execute ['heavy-run', 'blender'] — [Errno 2] No such file or directory: "
        "'heavy-run'." + _NEVER_RAN
    )
    assert asked == [("some/model", "Model a fly agaric.")]

    # With the wrapper back, the same attempt passes unaided: one more call, one round.
    good = tmp_path / "good.glb"
    blender.will(export=_BOX)

    assert attempt(good) == {
        "run": {
            "status": "ok",
            "stderr": "",
            "duration_ms": 2500,
            "glb_path": str(good),
            "mesh_stats": {"meshes": 1, "vertices": 8, "faces": 12},
        },
        "script": _SCRIPT.strip(),
        "rounds": 1,
        "status_oneshot": "ok",
    }
    assert asked == [("some/model", "Model a fly agaric.")] * 2


# --- runs that exit cleanly: the scenery strip, then the mesh check ------------------------------


def test_a_clean_run_reports_the_mesh_it_measured_and_the_end_of_stderr(blender, tmp_path):
    out = tmp_path / "out.glb"
    blender.will(export=_BOX, stderr=_LONG_STDERR, took=4.0)

    res = commission.run_bpy(_SCRIPT, out_glb=out)

    assert res == {
        "status": "ok",
        "stderr": _ITS_LAST_2000,
        "duration_ms": 4000,
        "glb_path": str(out),
        "mesh_stats": {"meshes": 1, "vertices": 8, "faces": 12},
    }
    assert out.read_bytes() == _BOX  # a mesh with no scenery in it is left exactly as exported


def test_a_stray_floor_is_stripped_before_the_mesh_is_measured(blender, tmp_path, capsys):
    """The stats and the GLB that gets ingested are the organism's, not the floor it stands on."""
    exported = trimesh.load(io.BytesIO(_ORGANISM_ON_A_FLOOR), file_type="glb", force="scene")
    assert list(exported.geometry) == ["Organism", "Plane"]
    out = tmp_path / "out.glb"
    blender.will(export=_ORGANISM_ON_A_FLOOR)

    res = commission.run_bpy(_SCRIPT, out_glb=out)

    assert res == {
        "status": "ok",
        "stderr": "",
        "duration_ms": 2500,
        "glb_path": str(out),
        "mesh_stats": {"meshes": 1, "vertices": 42, "faces": 80},
    }
    assert list(trimesh.load(str(out), force="scene").geometry) == ["Organism"]
    assert capsys.readouterr() == ("", "")


def test_a_strip_that_fails_is_logged_on_stderr_and_the_mesh_is_measured_as_exported(
    blender, tmp_path, capsys, monkeypatch
):
    """The strip is a guard, so its failure must not turn a real organism into a failed run. It is
    called on the exported file, for real (apply=True), and its failure is said out loud."""
    attempts = []

    def failing_strip(*args, **kwargs):
        attempts.append((args, kwargs))
        raise RuntimeError("kept geometry set changed")

    monkeypatch.setattr(mesh_subject, "strip_scenery_from_glb", failing_strip)
    out = tmp_path / "out.glb"
    blender.will(export=_ORGANISM_ON_A_FLOOR)

    res = commission.run_bpy(_SCRIPT, out_glb=out)

    assert attempts == [((out,), {"apply": True})]
    assert capsys.readouterr() == (
        "",
        "scenery strip failed for out.glb: RuntimeError('kept geometry set changed')\n",
    )
    assert res == {
        "status": "ok",
        "stderr": "",
        "duration_ms": 2500,
        "glb_path": str(out),
        "mesh_stats": {"meshes": 2, "vertices": 46, "faces": 82},
    }
    assert out.read_bytes() == _ORGANISM_ON_A_FLOOR


@pytest.mark.parametrize(
    ("exported", "offered_to_the_strip"),
    [
        (None, False),  # Blender exited 0 and wrote nothing
        (b"", False),  # it left an empty file
        (b"g", True),  # one byte is already something to look at
    ],
)
def test_only_an_export_with_something_in_it_is_offered_to_the_strip(
    blender, tmp_path, capsys, monkeypatch, exported, offered_to_the_strip
):
    """A clean exit that exported nothing readable is an invalid mesh with no stats, and a run
    that wrote nothing does not log a strip failure about a file that is not there."""
    attempts = []

    def failing_strip(*args, **kwargs):
        attempts.append((args, kwargs))
        raise ValueError("not a GLB")

    out = tmp_path / "out.glb"
    blender.will(export=exported)

    with monkeypatch.context() as patched:
        patched.setattr(mesh_subject, "strip_scenery_from_glb", failing_strip)
        res = commission.run_bpy(_SCRIPT, out_glb=out)

    assert res == {
        "status": "invalid_mesh",
        "stderr": "",
        "duration_ms": 2500,
        "glb_path": None,
        "mesh_stats": {},
    }
    if offered_to_the_strip:
        assert attempts == [((out,), {"apply": True})]
        logged = "scenery strip failed for out.glb: ValueError('not a GLB')\n"
        assert capsys.readouterr() == ("", logged)
    else:
        assert attempts == []
        assert capsys.readouterr() == ("", "")
    _then_a_good_run_is_ok(blender, tmp_path)


def test_a_clean_run_that_left_no_geometry_is_an_invalid_mesh_with_its_empty_counts(
    blender, tmp_path
):
    """The script ran and built nothing. The export is a readable GLB, so the counts come back
    (all zero), but there is no mesh to hand on."""
    blender.will(export=_NO_GEOMETRY)

    assert commission.run_bpy(_SCRIPT, out_glb=tmp_path / "out.glb") == {
        "status": "invalid_mesh",
        "stderr": "",
        "duration_ms": 2500,
        "glb_path": None,
        "mesh_stats": {"meshes": 0, "vertices": 0, "faces": 0},
    }
    _then_a_good_run_is_ok(blender, tmp_path)
