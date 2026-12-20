"""Cancellation and interruption audit: timeouts, Ctrl+C, killed children, and what they leave.

Each test interrupts one long-running path the way it is interrupted in practice (a subprocess
budget running out, a child the kernel or `subprocess.run` kills mid-write, a KeyboardInterrupt
from the operator) and then reads the state left behind: processes still running, files on disk,
rows in the database, what a re-run does with all of it. Each also drives the same path to its
normal end, so a test that passes is not passing because it observes nothing.

Bugs found are kept as `xfail(strict=True)` tests: they fail today, and the day one is fixed the
xfail turns into an XPASS, which strict mode reports as a failure, so its marker gets removed.

Blender, Node/gltf-transform, Chromium and every LLM call are stand-ins. One test needs real
process semantics (who is still alive after a timeout), so its "Blender" is a short Python script
started through the real `subprocess.run`; it never runs Blender and takes about three seconds.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import trimesh

from app import agentic, commission, config, judge_render, mesh_compress, mesh_lod, mesh_subject
from app.storage import LocalStorageBackend

# --------------------------------------------------------------------------- helpers


def _box_glb() -> bytes:
    return trimesh.creation.box().export(file_type="glb")


def _organism_on_a_floor() -> bytes:
    """A sphere standing on a large flat plane: the shape `scenery_plane_names` strips."""
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.icosphere(subdivisions=1), geom_name="Organism")
    floor = trimesh.Trimesh(
        vertices=[[-3, -1, -3], [3, -1, -3], [3, -1, 3], [-3, -1, 3]],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )
    scene.add_geometry(floor, geom_name="Plane")
    return scene.export(file_type="glb")


def _png(colour: tuple[int, int, int], size: int = 4) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (size, size), colour).save(buf, format="PNG")
    return buf.getvalue()


def _running(pid: int) -> bool:
    """True while `pid` is a live process. A zombie is not live: it has stopped running and only
    waits to be reaped, which in a container whose PID 1 never reaps can be forever."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    state = stat.rsplit(")", 1)[1].split()[0]
    return state not in ("Z", "X")


def _wait_until_dead(pid: int, deadline_s: float) -> bool:
    """Poll for `pid` to stop, up to `deadline_s`. A kill is asynchronous, so a correct fix that
    signals the group and returns may race the kernel by a few milliseconds."""
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        if not _running(pid):
            return True
        time.sleep(0.05)
    return not _running(pid)


# =========================================================================== commission.run_bpy

_FAKE_BLENDER = textwrap.dedent(
    """\
    # Stands in for Blender running an LLM-authored script that starts a helper process of its own
    # (a multiprocessing pool, a shell-out) and then never finishes. Both pids are published
    # (write-then-rename, so a reader never sees half a number) before the hang.
    import os, subprocess, sys, time

    d = os.environ["AUDIT_CANCEL_DIR"]

    def publish(name, pid):
        tmp = os.path.join(d, name + ".part")
        with open(tmp, "w") as f:
            f.write(str(pid))
        os.replace(tmp, os.path.join(d, name))

    publish("blender.pid", os.getpid())
    helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    publish("helper.pid", helper.pid)
    time.sleep(120)
    """
)


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads process state from /proc")
def test_a_timed_out_run_leaves_no_process_of_the_script_running(tmp_path, monkeypatch):
    """`run_bpy` is the wall-clock fence around LLM-authored code. `subprocess.run(timeout=)`
    kills only its direct child, so anything that child started (the model's own subprocesses,
    or Blender itself when `--sandbox-prefix` is a wrapper that forks instead of exec'ing) is
    reparented and keeps running, with OUT_GLB in its environment, after the run has been
    reported as a timeout. `scripts/score_semantic.py` already solves the same problem with
    `start_new_session=True` + `os.killpg`."""
    fake = tmp_path / "fake_blender.py"
    fake.write_text(_FAKE_BLENDER)
    monkeypatch.setenv("AUDIT_CANCEL_DIR", str(tmp_path))

    helper_pid = None
    try:
        res = commission.run_bpy(
            "import bpy\n",
            out_glb=tmp_path / "out.glb",
            timeout_s=3,
            blender_bin=str(fake),
            sandbox_prefix=[sys.executable],
        )
        assert res == {
            "status": "timeout",
            "stderr": "wall-clock timeout",
            "duration_ms": 3000,
            "glb_path": None,
            "mesh_stats": {},
        }
        blender_pid = int((tmp_path / "blender.pid").read_text())
        helper_pid = int((tmp_path / "helper.pid").read_text())
        # Positive control: the direct child was killed and reaped, so this test can see a death.
        assert not _running(blender_pid)
        # The bug: the script's own process survives the timeout.
        assert _wait_until_dead(helper_pid, 2.0), f"helper pid {helper_pid} still running"
    finally:
        if helper_pid is not None and _running(helper_pid):
            os.kill(helper_pid, signal.SIGKILL)


@pytest.mark.parametrize(
    ("refusal", "reported"),
    [(ProcessLookupError, False), (PermissionError, True)],
    ids=["group-already-gone", "kill-refused"],
)
def test_a_refused_group_kill_is_reported_not_taken_for_a_clean_exit(
    tmp_path, monkeypatch, capsys, refusal, reported
):
    """`killpg` fails with ESRCH when the run's group is empty, which is the normal case, and with
    EPERM when processes remain but none may be signalled (one changed its uid): those are still
    running, so the run must say so rather than read that as "everything has exited"."""
    fake = tmp_path / "fake_blender.py"
    fake.write_text("import sys\nsys.exit(3)\n")
    tried = []

    def killpg(pgid, sig):
        tried.append((pgid, sig))
        raise refusal(1, "stand-in")

    monkeypatch.setattr(commission.os, "killpg", killpg)
    res = commission.run_bpy(
        "import bpy\n", out_glb=tmp_path / "out.glb", timeout_s=30,
        blender_bin=str(fake), sandbox_prefix=[sys.executable],
    )  # fmt: skip
    # Positive control: the run's own result is unaffected, and the kill really was attempted.
    assert res["status"] == "script_error"
    assert len(tried) == 1 and tried[0][1] == signal.SIGKILL and tried[0][0] > 1
    err = capsys.readouterr().err
    assert (f"process group {tried[0][0]}" in err and "may still be running" in err) is reported


_FAKE_BLENDER_INTERRUPTIBLE = textwrap.dedent(
    """\
    # Stands in for Blender. AUDIT_MODE=fail: the model's script raised (the runner exits 3).
    # AUDIT_MODE=hang: publish this process's pid and working directory, then never finish.
    import os, sys, time

    d = os.environ["AUDIT_CANCEL_DIR"]
    if os.environ["AUDIT_MODE"] == "fail":
        sys.stderr.write("Traceback ...\\n@@BIO3D_MODEL_ERROR@@\\n")
        sys.exit(3)
    tmp = os.path.join(d, "seen.part")
    with open(tmp, "w") as f:
        f.write(f"{os.getpid()}\\n{os.getcwd()}\\n" + ",".join(sorted(os.listdir("."))))
    os.replace(tmp, os.path.join(d, "seen"))
    time.sleep(120)
    """
)


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads process state from /proc")
def test_an_interrupted_run_propagates_and_leaves_no_blender_or_directory(tmp_path, monkeypatch):
    """Ctrl+C during a Blender run is the operator stopping the sweep, not a model's result: it
    must not be turned into a status dict (which run_batch would record against the model), the
    Blender it started must not outlive it, and the throwaway directory holding the model's script
    must still be removed. The KeyboardInterrupt comes from a timer, as Ctrl+C would, while
    run_bpy is waiting on a real stand-in process."""
    fake = tmp_path / "fake_blender.py"
    fake.write_text(_FAKE_BLENDER_INTERRUPTIBLE)
    monkeypatch.setenv("AUDIT_CANCEL_DIR", str(tmp_path))

    # Positive control: a run that finishes returns the model's result.
    monkeypatch.setenv("AUDIT_MODE", "fail")
    res = commission.run_bpy(
        "raise SystemError", out_glb=tmp_path / "out.glb", timeout_s=30,
        blender_bin=str(fake), sandbox_prefix=[sys.executable],
    )  # fmt: skip
    assert (res["status"], res["glb_path"], res["mesh_stats"]) == ("script_error", None, {})

    monkeypatch.setenv("AUDIT_MODE", "hang")

    def ctrl_c(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, ctrl_c)
    blender_pid = None
    try:
        signal.setitimer(signal.ITIMER_REAL, 1.5)
        with pytest.raises(KeyboardInterrupt):
            commission.run_bpy(
                "import bpy\n", out_glb=tmp_path / "out.glb", timeout_s=30,
                blender_bin=str(fake), sandbox_prefix=[sys.executable],
            )  # fmt: skip
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if (tmp_path / "seen").exists():
            blender_pid = int((tmp_path / "seen").read_text().split("\n")[0])
            # subprocess.run sends SIGKILL on the way out and, for a KeyboardInterrupt, does
            # not wait for it to land, so allow the kernel a moment.
            if not _wait_until_dead(blender_pid, 2.0):
                os.kill(blender_pid, signal.SIGKILL)
                pytest.fail(f"Blender stand-in {blender_pid} outlived the interrupted run")

    pid, cwd, listing = (tmp_path / "seen").read_text().split("\n")
    assert listing == "gen.py,runner.py"  # the run was under way in its own directory
    assert not Path(cwd).exists()
    assert not (tmp_path / "out.glb").exists()


# =========================================================================== commission.run_batch


def test_an_interrupted_batch_keeps_finished_cells_and_leaves_the_interrupted_one_retryable():
    """A sweep is resumable because a cell's row is its "done" marker. Ctrl+C inside a cell must
    record nothing for that cell (a row would burn the pair under UNIQUE(model_id, task_id,
    protocol)), keep the cells committed before it, and clean up that cell's temp directory; a
    re-run then attempts exactly the interrupted cell."""
    from app.models import CommissionAttempt
    from tests._service_db import cat, close_db, new_db, task

    db = new_db()
    try:
        c = cat(db, "audit-cancel")
        t1, t2 = task(db, c, "t1"), task(db, c, "t2")
        db.commit()
        taxon_tasks = [("Solanum lycopersicum", t1.id), ("Zea mays", t2.id)]
        calls: list = []
        progress: list = []
        out_dirs: list[Path] = []

        def complete_fn(model_id, prompt):
            calls.append(("complete", model_id))
            return "```python\nimport bpy\n```"

        def run_fn_interrupting(script, out_glb):
            out_dirs.append(Path(out_glb).parent)
            if len(out_dirs) == 2:
                raise KeyboardInterrupt
            return {"status": "invalid_mesh", "stderr": "", "duration_ms": 5, "mesh_stats": {}}

        with pytest.raises(KeyboardInterrupt):
            commission.run_batch(
                db,
                complete_fn=complete_fn,
                run_fn=run_fn_interrupting,
                roster=["m/a"],
                taxon_tasks=taxon_tasks,
                asset_dir=tempfile.gettempdir(),
                max_repairs=0,
                on_progress=lambda *a: progress.append(a),
            )
        db.rollback()

        rows = [(a.model_id, a.task_id, a.status) for a in db.query(CommissionAttempt).all()]
        assert rows == [("m/a", t1.id, "invalid_mesh")]  # positive control: the finished cell
        assert commission.existing_pairs(db) == {("m/a", t1.id)}
        assert progress == [(1, 2, "m/a", t1.id, "invalid_mesh")]
        assert [d.exists() for d in out_dirs] == [False, False]

        def run_fn_ok(script, out_glb):
            out_dirs.append(Path(out_glb).parent)
            return {"status": "invalid_mesh", "stderr": "", "duration_ms": 5, "mesh_stats": {}}

        calls.clear()
        counts = commission.run_batch(
            db,
            complete_fn=complete_fn,
            run_fn=run_fn_ok,
            roster=["m/a"],
            taxon_tasks=taxon_tasks,
            asset_dir=tempfile.gettempdir(),
            max_repairs=0,
        )
        assert counts == {
            "ok": 0,
            "error": 0,
            "script_error": 0,
            "timeout": 0,
            "invalid_mesh": 1,
            "skipped": 1,
            "dispatch_failed": 0,
            "pass_oneshot": 0,
        }
        assert calls == [("complete", "m/a")]
        rows = sorted((a.model_id, a.task_id, a.status) for a in db.query(CommissionAttempt).all())
        assert rows == sorted([("m/a", t1.id, "invalid_mesh"), ("m/a", t2.id, "invalid_mesh")])
    finally:
        close_db(db)


# =========================================================================== LLM dispatch retries


def _ok_response(text: str):
    return NS(
        raise_for_status=lambda: None,
        json=lambda: {"choices": [{"message": {"content": text}}]},
    )


def _openrouter(post, sleep_fn):
    return commission.openrouter_complete(post, "m/a", "p", api_key="k", sleep_fn=sleep_fn)


def _vision(post, sleep_fn):
    return agentic.vision_complete(post, "m/a", "p", b"\x89PNG", api_key="k", sleep_fn=sleep_fn)


@pytest.mark.parametrize("call", [_openrouter, _vision], ids=["openrouter", "vision"])
def test_ctrl_c_during_a_dispatch_is_not_retried_as_a_transient_failure(call):
    """The bounded retry exists for 429s, 5xx and dropped connections. An operator's Ctrl+C
    arriving inside the HTTP call must stop the sweep at once, not be slept on and retried."""
    # Positive control: a transient failure IS retried, after the backoff.
    posts: list = []
    sleeps: list = []

    def flaky(url, **kw):
        posts.append(url)
        if len(posts) == 1:
            raise ConnectionError("reset by peer")
        return _ok_response("done")

    assert call(flaky, sleeps.append) == "done"
    assert (len(posts), sleeps) == (2, [1])

    posts.clear()
    sleeps.clear()

    def interrupted(url, **kw):
        posts.append(url)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        call(interrupted, sleeps.append)
    assert (len(posts), sleeps) == (1, [])


# =========================================================================== score_semantic renders


class _Proc:
    """A render subprocess whose first (budgeted) wait does what the test says."""

    def __init__(self, pid: int, first_wait):
        self.pid = pid
        self._first_wait = first_wait
        self.waits: list = []

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if len(self.waits) == 1:
            return self._first_wait(timeout)
        return -9


def test_ctrl_c_while_waiting_on_a_render_kills_its_process_group(tmp_path, monkeypatch):
    """`_sheet_provider` starts each render with `start_new_session=True` so a wedge can be
    killed as a group. The same flag takes the render out of the terminal's foreground process
    group, so the SIGINT of Ctrl+C reaches only score_semantic itself. Its KeyboardInterrupt
    surfaces in `proc.wait()`, and only `TimeoutExpired` is handled there: the render and its
    Chromium keep running, detached, after the batch has exited."""
    from scripts import score_semantic as ss

    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    popen_kwargs: list = []
    procs: list = []
    kills: list = []

    def wedge(timeout):
        raise subprocess.TimeoutExpired(cmd="render", timeout=timeout)

    def ctrl_c(timeout):
        raise KeyboardInterrupt

    plan = iter([(4101, wedge), (4102, ctrl_c)])

    def popen(argv, **kw):
        popen_kwargs.append(kw)
        pid, first = next(plan)
        procs.append(_Proc(pid, first))
        return procs[-1]

    monkeypatch.setattr(ss.subprocess, "Popen", popen)
    monkeypatch.setattr(ss.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(ss.os, "killpg", lambda pg, sig: kills.append((pg, sig)))

    sheet_for = ss._sheet_provider()

    # Positive control: a wedge past the budget kills the whole group and is reported.
    with pytest.raises(RuntimeError) as exc:
        sheet_for(1)
    assert str(exc.value) == (
        f"render wedged (> {ss._RENDER_TIMEOUT_S}s) for output 1 — killed + skipped"
    )
    assert kills == [(4101, signal.SIGKILL)]
    assert procs[0].waits == [ss._RENDER_TIMEOUT_S, None]

    with pytest.raises(KeyboardInterrupt):
        sheet_for(2)
    assert [kw["start_new_session"] for kw in popen_kwargs] == [True, True]
    assert kills == [(4101, signal.SIGKILL), (4102, signal.SIGKILL)]


# =========================================================================== judge_render cache


class _OneOutputDB:
    def __init__(self, outputs: dict[int, str]):
        self._outputs = outputs

    def get(self, model, oid):
        path = self._outputs.get(oid)
        return None if path is None else NS(id=oid, asset_path=path)


@pytest.mark.xfail(
    strict=True,
    reason="render_contact_sheets writes the sheet in place; an interrupted write leaves a "
    "truncated PNG that sheet_is_current then trusts on every later run",
)
def test_an_interrupted_sheet_write_is_re_rendered_on_the_next_run(tmp_path, monkeypatch):
    """The sheet cache trusts any non-empty file newer than its mesh. A sheet is written with
    `Path.write_bytes`, which truncates the file and then writes it; a run stopped in between
    (Ctrl+C, the SIGKILL score_semantic sends a render past its budget, a full disk) leaves a
    partial PNG that is non-empty and newer than the mesh. Every later run skips it as current,
    and the judge is handed a picture that does not decode."""
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    (tmp_path / "meshes").mkdir()
    for name in ("a.glb", "b.glb"):
        p = tmp_path / "meshes" / name
        p.write_bytes(_box_glb())
        os.utime(p, ns=(1_000_000_000, 1_000_000_000))
    db = _OneOutputDB({1: "meshes/a.glb", 2: "meshes/b.glb"})
    tiles = [_png((10 * i, 0, 0)) for i in range(8)]
    full_sheet = judge_render.tile_contact_sheet(tiles, 4, 2)
    captured: list = []

    def capture_multi(glb_abs, azimuths, elev):
        captured.append(Path(glb_abs).name)
        return tiles

    # Positive control: a sheet that was written whole is skipped by the next run.
    assert judge_render.render_contact_sheets(
        db, [2], "turntable", capture_multi=capture_multi
    ) == {
        "rendered": 1,
        "errors": 0,
        "failures": [],
    }

    real_write_bytes = Path.write_bytes
    renders_dir = tmp_path / "renders"

    def interrupted_write(self, data):
        if self.parent == renders_dir:
            with open(self, "wb") as f:
                f.write(data[: len(data) // 2])
            raise KeyboardInterrupt
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", interrupted_write)
    with pytest.raises(KeyboardInterrupt):
        judge_render.render_contact_sheets(db, [1], "turntable", capture_multi=capture_multi)
    monkeypatch.setattr(Path, "write_bytes", real_write_bytes)

    captured.clear()
    res = judge_render.render_contact_sheets(db, [1, 2], "turntable", capture_multi=capture_multi)
    assert captured == ["a.glb"]
    assert res == {"rendered": 1, "errors": 0, "failures": []}
    assert (renders_dir / "1_turntable.png").read_bytes() == full_sheet
    assert (renders_dir / "2_turntable.png").read_bytes() == full_sheet


# =========================================================================== gltf-transform children


def _gltf_transform(*, last_stage_partial: bytes | None, outcome: str):
    """A stand-in for `subprocess.run` on the gltf-transform CLI. Every stage but draco copies its
    input to its output (argv[3] -> argv[4]). Draco does what `outcome` says:
      "copy"     finishes and writes an exact copy (a run that saved nothing);
      "timeout"  writes `last_stage_partial` and runs out of budget (subprocess.run kills it and
                 raises TimeoutExpired);
      "killed"   writes `last_stage_partial` and is SIGKILLed (the OOM killer): exit -9."""
    stages: list[str] = []

    def run(cmd, **kw):
        verb, src, dst = cmd[2], Path(cmd[3]), Path(cmd[4])
        stages.append(verb)
        if verb != "draco" or outcome == "copy":
            dst.write_bytes(src.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, "", "")
        dst.write_bytes(last_stage_partial)
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        return subprocess.CompletedProcess(cmd, -9, "", "")

    return run, stages


def test_a_compression_that_saved_nothing_removes_its_output(tmp_path, monkeypatch):
    """The contract the interrupted cases below are held to: an output compress_glb does not keep
    is removed, "so a caller cannot accidentally ship it"."""
    src, dst = tmp_path / "m.glb", tmp_path / "m.tmpdraco.glb"
    src.write_bytes(_box_glb())
    run, stages = _gltf_transform(last_stage_partial=None, outcome="copy")
    monkeypatch.setattr(mesh_compress.subprocess, "run", run)
    res = mesh_compress.compress_glb(src, dst, node="node", cli_entry="cli.js")
    assert res == mesh_compress.CompressionResult(len(_box_glb()), len(_box_glb()), kept=False)
    assert stages == ["draco"]
    assert not dst.exists()


@pytest.mark.parametrize("outcome", ["timeout", "killed"])
def test_a_killed_compression_leaves_no_partial_output(tmp_path, monkeypatch, outcome):
    """export_public compresses into `<name>.tmpdraco.glb` beside the served mesh, inside the
    bundle's assets/ tree, and import_public uploads every file under that tree. When gltf-
    transform runs out of budget or is OOM-killed mid-write, compress_glb raises and the
    truncated temp file stays in the bundle; a re-run with --no-compress never revisits it."""
    src, dst = tmp_path / "m.glb", tmp_path / "m.tmpdraco.glb"
    src.write_bytes(_box_glb())
    run, stages = _gltf_transform(last_stage_partial=b"glTF\x02\x00", outcome=outcome)
    monkeypatch.setattr(mesh_compress.subprocess, "run", run)
    with pytest.raises((subprocess.TimeoutExpired, RuntimeError)) as exc:
        mesh_compress.compress_glb(src, dst, node="node", cli_entry="cli.js")
    if outcome == "killed":
        assert str(exc.value) == "gltf-transform draco failed for m.glb (exit -9): "
    assert stages == ["draco"]
    assert src.read_bytes() == _box_glb()
    assert not dst.exists()


def test_an_lod_that_saved_nothing_removes_its_companion(tmp_path, monkeypatch):
    """Positive control for the interrupted LOD below: weld -> simplify -> draco runs, the result
    is no smaller, the texture tier has nothing to give either, and the companion is removed."""
    src, dst = tmp_path / "m.glb", tmp_path / "m.lod.glb"
    src.write_bytes(_box_glb())
    run, stages = _gltf_transform(last_stage_partial=None, outcome="copy")
    monkeypatch.setattr(subprocess, "run", run)
    assert mesh_lod.write_best_lod(src, dst, node="node", cli_entry="cli.js") is None
    assert stages == ["weld", "simplify", "draco"]
    assert not dst.exists()


def test_a_timed_out_lod_leaves_no_partial_companion(tmp_path, monkeypatch):
    """write_best_lod removes "any stale companion so the export cannot ship a low-detail file"
    when neither tier works, but a TimeoutExpired (or the RuntimeError of a killed stage) from
    the draco stage escapes before that line, leaving gltf-transform's partial `.lod.glb` in the
    bundle's assets/ tree."""
    src, dst = tmp_path / "m.glb", tmp_path / "m.lod.glb"
    src.write_bytes(_box_glb())
    run, stages = _gltf_transform(last_stage_partial=b"glTF\x02\x00", outcome="timeout")
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises((subprocess.TimeoutExpired, RuntimeError)):
        mesh_lod.write_best_lod(src, dst, node="node", cli_entry="cli.js")
    assert stages == ["weld", "simplify", "draco"]
    assert src.read_bytes() == _box_glb()
    assert not dst.exists()


# =========================================================================== mesh_subject strip


def test_an_interrupted_scenery_strip_leaves_the_original_mesh_untouched(tmp_path, monkeypatch):
    """The scenery strip rewrites a served GLB in place, so it writes a temp file and swaps it
    in with os.replace. Ctrl+C during the export must leave the original byte-identical."""
    original = _organism_on_a_floor()
    done, interrupted = tmp_path / "done.glb", tmp_path / "interrupted.glb"
    done.write_bytes(original)
    interrupted.write_bytes(original)

    # Positive control: an uninterrupted strip does change the file.
    res = mesh_subject.strip_scenery_from_glb(done, apply=True)
    assert res == {"file": "done.glb", "action": "stripped", "stripped": ["Plane"], "kept": 1}
    assert done.read_bytes() != original

    real_export = trimesh.Scene.export

    def export_then_ctrl_c(self, file_obj=None, file_type=None, **kw):
        Path(file_obj).write_bytes(real_export(self, file_type=file_type)[:100])
        raise KeyboardInterrupt

    monkeypatch.setattr(trimesh.Scene, "export", export_then_ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        mesh_subject.strip_scenery_from_glb(interrupted, apply=True)
    assert interrupted.read_bytes() == original


# =========================================================================== import_public upload


def test_an_upload_interrupted_mid_object_is_sent_again_on_the_next_run(tmp_path, monkeypatch):
    """The bundle upload is resumable by comparing sizes. An object whose write was cut off by
    Ctrl+C is on the destination at a different size, so the re-run must send it again (and not
    skip it as present), while an object that landed whole is skipped. Ctrl+C itself is not one
    of the transport faults the loop retries."""
    from scripts import import_public

    bundle = tmp_path / "bundle"
    (bundle / "assets" / "m").mkdir(parents=True)
    (bundle / "gt").mkdir()
    a, b = b"A" * 1000, b"B" * 1000
    (bundle / "assets" / "m" / "a.glb").write_bytes(a)
    (bundle / "assets" / "m" / "b.glb").write_bytes(b)
    store = LocalStorageBackend(tmp_path / "store")
    sleeps: list = []
    monkeypatch.setattr(import_public.time, "sleep", sleeps.append)

    real_save = LocalStorageBackend.save
    saves: list = []

    def save_cut_off_on_b(self, rel, data):
        saves.append(rel)
        if rel == "m/b.glb":
            dest = self.root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data[:400])
            raise KeyboardInterrupt
        real_save(self, rel, data)

    monkeypatch.setattr(LocalStorageBackend, "save", save_cut_off_on_b)
    with pytest.raises(KeyboardInterrupt):
        import_public._upload_assets(bundle, store)
    assert saves == ["m/a.glb", "m/b.glb"]
    assert sleeps == []
    assert store.size("m/b.glb") == 400

    monkeypatch.setattr(LocalStorageBackend, "save", real_save)
    assert import_public._upload_assets(bundle, store) == {
        "uploaded": 1,
        "already_present": 1,
        "replaced": 1,
    }
    assert store.read("m/a.glb") == a
    assert store.read("m/b.glb") == b
