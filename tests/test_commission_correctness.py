"""`app/commission.py` edge inputs that produced a wrong result, each beside the valid path.

Every test here failed on the code before its fix. What each one pins:

- `extract_script` read a fence tagged `py`, `Python` or `python3`, or one ending in CRLF, as no
  fence at all, so the ```` ```py ```` line went into the script and it died on line 1: the model
  scored `script_error` for our parser. A fenced non-Python block before the script made the
  parser return the prose between the two blocks. A lone surrogate in the model's text (a
  split escape) reached the sandbox and the database, neither of which can encode it.
- `run_bpy` decoded the untrusted script's stdout and stderr strictly, so one non-UTF-8 byte
  raised `UnicodeDecodeError` out of the sandbox and `run_batch` filed the cell as a dispatch
  failure: no row, and the pair re-billed on every resume.
- `run_bpy` wrote the script, and the runner read it, in the locale's encoding, so under a
  non-UTF-8 locale a degree sign in a comment failed before Blender started or was blamed on
  the model as `script_error`.
- `run_bpy` validated whatever GLB was already at `out_glb`, so a run that exported nothing
  reported the previous round's mesh as its own `ok`.
- `_sandbox_env` handed the untrusted script any credentialed URL not named exactly
  `BIO3D_DATABASE_URL` (the public database URL, the Redis URL).
- `preflight_sandbox` let a `PermissionError` (a Blender that is not executable) escape as a raw
  OSError instead of the `HarnessError` `run_bpy` raises for the same condition.
- `_final_exception_line` skipped an exception whose dotted name holds an underscore and
  foregrounded an earlier, chained exception in the repair prompt instead.

No test starts Blender or reaches the network. Two start a plain Python child, because a
process's locale encoding is fixed at start-up and cannot be changed from inside it.
"""

from __future__ import annotations

import locale
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import trimesh
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import commission
from app.models import Base, CommissionAttempt

_REPO = Path(__file__).resolve().parents[1]
_BOX = trimesh.creation.box().export(file_type="glb")  # 1 mesh, 8 vertices, 12 faces
_SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add(size=2)"


# --- extract_script -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fence",
    ["```py", "```Python", "```PYTHON", "```python3", "```py3", "``` python", "```python  "],
)
def test_a_python_fence_spelled_another_way_is_still_a_fence(fence):
    text = f"Here is the script:\n{fence}\n{_SCRIPT}\n```\nIt builds a cube."
    assert commission.extract_script(text) == _SCRIPT


@pytest.mark.parametrize("fence", ["```python", "```py", "```"])
def test_a_fence_with_windows_line_endings_is_still_a_fence(fence):
    text = f"Sure.\r\n{fence}\r\n{_SCRIPT}\r\n```\r\n"
    assert commission.extract_script(text).splitlines() == _SCRIPT.splitlines()


@pytest.mark.parametrize("fence", ["```py", "```Python", "```python\r"])
def test_an_unclosed_python_fence_spelled_another_way_is_still_stripped(fence):
    text = f"{fence}\n{_SCRIPT}\n"
    assert commission.extract_script(text) == _SCRIPT


def test_a_shell_block_before_the_script_is_not_where_the_script_is_read_from():
    text = (
        "First install nothing:\n```bash\necho ready\n```\n"
        f"Then run this in Blender:\n```python\n{_SCRIPT}\n```\n"
    )
    assert commission.extract_script(text) == _SCRIPT


@pytest.mark.parametrize("tag", ["python", "py", "Python3"])
def test_a_truncated_python_block_wins_over_a_closed_shell_block_before_it(tag):
    """The review gate's repro (PR #317 round 1): a closed ```bash block, then the real script
    cut off at max_tokens before its closing fence. The closed-block fallback returned the bash
    line as the script, so Blender failed on line 1 and the model scored script_error."""
    text = (
        "Install deps first:\n```bash\npip install nothing\n```\n"
        f"Now the actual script:\n```{tag}\n{_SCRIPT}\n"
    )
    assert commission.extract_script(text) == _SCRIPT


def test_a_truncated_untagged_block_wins_over_a_closed_shell_block_before_it():
    text = f"```bash\npip install nothing\n```\nthen\n```\n{_SCRIPT}\n"
    assert commission.extract_script(text) == _SCRIPT


def test_a_lone_closed_block_of_another_tag_is_still_read():
    """Positive control: with nothing else to go on, a closed block of any tag is the script
    (a model that labels its bpy code ```bpy), not the whole reply with its fences."""
    assert commission.extract_script(f"Here:\n```bpy\n{_SCRIPT}\n```\nDone.") == _SCRIPT


def test_with_no_python_tag_the_first_untagged_block_is_the_script():
    text = f"```bash\necho ready\n```\nand\n```\n{_SCRIPT}\n```\n"
    assert commission.extract_script(text) == _SCRIPT


def test_the_existing_fence_forms_still_read_the_same():
    """Positive control: the forms the harness already read come back unchanged."""
    assert commission.extract_script(f"```python\n{_SCRIPT}\n```") == _SCRIPT
    assert commission.extract_script(f"```\n{_SCRIPT}\n```") == _SCRIPT
    assert commission.extract_script(f"```python\n{_SCRIPT}") == _SCRIPT
    assert commission.extract_script(_SCRIPT) == _SCRIPT
    assert commission.extract_script("") == ""
    assert commission.extract_script(None) == ""
    first, second = "x = 1", "y = 2"
    two = f"```python\n{first}\n```\n```python\n{second}\n```"
    assert commission.extract_script(two) == first


def test_a_lone_surrogate_in_the_reply_becomes_a_replacement_character():
    """A surrogate with no partner cannot be written as UTF-8: not to gen.py and not to the
    database. It becomes U+FFFD, so the script is still the model's (and fails as its own error
    if the character was in code), and everything around it is kept."""
    out = commission.extract_script("```python\nname = 'fin \ud83d'\n```")
    assert out == "name = 'fin �'"
    out.encode("utf-8")  # must not raise
    # a well-formed astral character (a real surrogate PAIR decoded by json) is untouched
    assert commission.extract_script("```python\nname = 'fish \U0001f41f'\n```") == (
        "name = 'fish \U0001f41f'"
    )


def test_a_script_with_a_lone_surrogate_is_recorded_and_the_batch_goes_on(tmp_path):
    """Before the fix the surrogate reached `ingest_attempt`, the database refused to encode it,
    and the exception aborted the whole batch with the next cell never attempted."""
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    replies = {"a/m": "```python\nx = '\ud800'\n```", "b/m": f"```python\n{_SCRIPT}\n```"}

    def run(script, out_glb):
        Path(out_glb).write_bytes(_BOX)
        return {"status": "ok", "stderr": "", "duration_ms": 1, "glb_path": str(out_glb)}

    with Session(engine) as db:
        counts = commission.run_batch(
            db,
            complete_fn=lambda model_id, prompt: replies[model_id],
            run_fn=run,
            roster=["a/m", "b/m"],
            taxon_tasks=[("Zea mays", 10)],
            asset_dir=tmp_path,
        )
        rows = [(a.model_id, a.script) for a in db.query(CommissionAttempt).order_by("id")]
    engine.dispose()
    assert counts["ok"] == 2 and counts["dispatch_failed"] == 0
    assert rows == [("a/m", "x = '�'"), ("b/m", _SCRIPT)]


# --- run_bpy: a stand-in Blender ------------------------------------------------------------------


class _Blender:
    """Stands in for `subprocess.run`. The child's stdout/stderr are BYTES, decoded the way
    subprocess decodes them from the keyword arguments run_bpy passes (text/encoding/errors), so
    the test sees exactly what a real child writing those bytes would produce."""

    def __init__(self):
        self.calls: list[dict] = []
        self.will()

    def will(self, *, export=None, returncode=0, stderr=b"", stdout=b""):
        self.export, self.returncode, self.stderr, self.stdout = export, returncode, stderr, stdout

    @staticmethod
    def _decode(raw: bytes, kwargs) -> str | bytes:
        if not (kwargs.get("text") or kwargs.get("encoding") or kwargs.get("errors")):
            return raw
        encoding = kwargs.get("encoding") or locale.getpreferredencoding(False)
        return raw.decode(encoding, kwargs.get("errors") or "strict")

    def run(self, cmd, **kwargs):
        cwd = Path(kwargs["cwd"])
        self.calls.append({"cmd": cmd, "gen": (cwd / "gen.py").read_bytes(), **kwargs})
        if self.export is not None:
            Path(kwargs["env"]["OUT_GLB"]).write_bytes(self.export)
        return subprocess.CompletedProcess(
            cmd,
            self.returncode,
            self._decode(self.stdout, kwargs),
            self._decode(self.stderr, kwargs),
        )


@pytest.fixture
def blender(monkeypatch):
    fake = _Blender()
    monkeypatch.setattr(
        commission, "subprocess", NS(run=fake.run, TimeoutExpired=subprocess.TimeoutExpired)
    )
    return fake


def test_non_utf8_bytes_from_the_script_are_its_result_not_a_crash(blender, tmp_path):
    """The model's script printing a stray byte (here 0xff, then its traceback) is a
    script_error carrying that traceback. Before the fix the strict decode raised
    UnicodeDecodeError out of run_bpy, which run_batch counted as a dispatch failure."""
    blender.will(
        returncode=commission.EXIT_MODEL_ERROR,
        stdout=b"progress \xff\n",
        stderr=b"bad byte \xfe\nValueError: boom\n\n@@BIO3D_MODEL_ERROR@@\n",
    )
    res = commission.run_bpy(_SCRIPT, out_glb=tmp_path / "out.glb")
    assert res["status"] == "script_error"
    assert res["stderr"] == "bad byte �\nValueError: boom\n\n@@BIO3D_MODEL_ERROR@@\n"
    assert res["glb_path"] is None


def test_a_good_run_reads_utf8_output_as_written(blender, tmp_path):
    """Positive control: valid UTF-8 output is kept verbatim and a box is ok."""
    blender.will(export=_BOX, stderr="read 12 faces · 8 vertices ✓\n".encode())
    out = tmp_path / "out.glb"
    res = commission.run_bpy(_SCRIPT, out_glb=out)
    assert res["status"] == "ok" and res["glb_path"] == str(out)
    assert res["stderr"] == "read 12 faces · 8 vertices ✓\n"
    assert res["mesh_stats"] == {"meshes": 1, "vertices": 8, "faces": 12}


def test_the_script_is_written_as_utf8(blender, tmp_path):
    script = "# 30° stalk, lion’s mane\n" + _SCRIPT
    blender.will(export=_BOX)
    commission.run_bpy(script, out_glb=tmp_path / "out.glb")
    assert blender.calls[0]["gen"] == script.encode("utf-8")


def test_a_lone_surrogate_handed_straight_to_run_bpy_is_the_scripts_error(blender, tmp_path):
    """run_bpy is called directly by dgen and agentic too. A surrogate it is handed is written
    through (invalid UTF-8 on disk) for the runner's strict read to reject as the model's error;
    before the fix the write raised UnicodeEncodeError out of the harness."""
    blender.will(returncode=commission.EXIT_MODEL_ERROR, stderr=b"UnicodeDecodeError: x\n")
    res = commission.run_bpy("x = '\ud800'\n", out_glb=tmp_path / "out.glb")
    assert res["status"] == "script_error"
    assert blender.calls[0]["gen"] == b"x = '\xed\xa0\x80'\n"


def test_a_glb_left_from_an_earlier_round_is_not_this_runs_mesh(blender, tmp_path):
    """run_with_repair hands every round the same out_glb. A run that exits 0 without our
    export having written anything (the script called os._exit(0), or a wrapper swallowed a
    crash) must not be scored on the GLB the previous round left there."""
    out = tmp_path / "out.glb"
    out.write_bytes(_BOX)  # what an earlier round left behind
    blender.will(export=None, returncode=0)
    res = commission.run_bpy(_SCRIPT, out_glb=out)
    assert res["status"] == "invalid_mesh"
    assert res["glb_path"] is None and res["mesh_stats"] == {}
    assert not out.exists()

    # positive control: a run that exports scores its own mesh
    blender.will(export=_BOX)
    assert commission.run_bpy(_SCRIPT, out_glb=out)["status"] == "ok"


# --- the locale the harness and the runner run under ---------------------------------------------

_ASCII_ENV = {
    "LC_ALL": "C",
    "LANG": "C",
    "PYTHONCOERCECLOCALE": "0",
    "PYTHONUTF8": "0",
    "PYTHONIOENCODING": "utf-8",
}


def _ascii_python(code: str, cwd: Path, extra_path: list[Path] = ()) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "PYTHON"))}
    env.update(_ASCII_ENV)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in [*extra_path, _REPO])
    return subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, timeout=60
    )


def _require_an_ascii_locale(tmp_path):
    probe = _ascii_python("import locale; print(locale.getpreferredencoding(False))", tmp_path)
    if probe.returncode != 0 or b"UTF" in probe.stdout.upper():
        pytest.skip(f"cannot start a Python under a non-UTF-8 locale here: {probe.stdout!r}")


def test_under_a_non_utf8_locale_a_non_ascii_script_still_reaches_the_sandbox(tmp_path):
    """Before the fix `write_text` used the locale's codec, so a degree sign in a comment raised
    UnicodeEncodeError out of run_bpy (counted by run_batch as a dispatch failure)."""
    _require_an_ascii_locale(tmp_path)
    code = textwrap.dedent(
        """
        import subprocess
        from pathlib import Path
        from types import SimpleNamespace as NS
        from app import commission

        seen = {}
        def run(cmd, **kw):
            seen["gen"] = (Path(kw["cwd"]) / "gen.py").read_bytes()
            return subprocess.CompletedProcess(cmd, 3, "", "ValueError: x")
        commission.subprocess = NS(run=run, TimeoutExpired=subprocess.TimeoutExpired)
        res = commission.run_bpy("# 30\\u00b0 stalk\\nx = 1\\n", out_glb=Path("o.glb"))
        assert res["status"] == "script_error", res
        assert seen["gen"] == "# 30\\u00b0 stalk\\nx = 1\\n".encode("utf-8"), seen
        print("OK")
        """
    )
    proc = _ascii_python(code, tmp_path)
    assert proc.stdout.strip() == b"OK", proc.stderr.decode("utf-8", "replace")


def _fake_bpy(root: Path) -> Path:
    """A `bpy` with the two calls the runner makes: reset the scene, export the GLB."""
    pkg = root / "fakebpy"
    pkg.mkdir()
    (pkg / "bpy.py").write_text(
        textwrap.dedent(
            """
            from types import SimpleNamespace as NS

            def _reset(use_empty=False):
                pass

            def _export(filepath, export_format):
                open(filepath, "wb").write(b"exported")

            ops = NS(wm=NS(read_factory_settings=_reset), export_scene=NS(gltf=_export))
            """
        ),
        encoding="utf-8",
    )
    return pkg


@pytest.mark.parametrize(
    "gen, exit_code",
    [("# 30° stalk\nx = 1\n", 0), ("x = 1\n", 0), ("# 30° stalk\nraise ValueError('x')\n", 3)],
)
def test_the_runner_reads_the_script_as_utf8_whatever_the_locale(tmp_path, gen, exit_code):
    """RUNNER_SRC under a stand-in bpy, in a Python whose locale codec is ASCII. Before the fix
    `open(GEN).read()` used that codec, so a non-ASCII comment raised inside the runner's try and
    the script was filed as the model's script_error (exit 3) without having run."""
    _require_an_ascii_locale(tmp_path)
    (tmp_path / "runner.py").write_text(commission.RUNNER_SRC, encoding="utf-8")
    (tmp_path / "gen.py").write_text(gen, encoding="utf-8")
    out = tmp_path / "out.glb"
    code = (
        "import os, runpy\n"
        f"os.environ['GEN_SCRIPT'] = {str(tmp_path / 'gen.py')!r}\n"
        f"os.environ['OUT_GLB'] = {str(out)!r}\n"
        f"runpy.run_path({str(tmp_path / 'runner.py')!r})\n"
    )
    proc = _ascii_python(code, tmp_path, extra_path=[_fake_bpy(tmp_path)])
    assert proc.returncode == exit_code, proc.stderr.decode("utf-8", "replace")
    assert out.exists() is (exit_code == 0)


# --- _sandbox_env ---------------------------------------------------------------------------------


def test_a_url_carrying_a_password_never_reaches_the_untrusted_script():
    base = {
        "PATH": "/usr/bin",
        "BIO3D_PUBLIC_DATABASE_URL": "postgresql://reader:hunter2@db.internal/arena",
        "BIO3D_REDIS_URL": "redis://:hunter2@cache.internal:6379/0",
        "HTTPS_PROXY": "http://proxyuser:hunter2@proxy:3128",
        "MIXED_case_url": "postgresql://u:hunter2@[::1]:5432/x",
        "MALFORMED_URL": "postgresql://u:hunter2@[db:5432/x",  # unparseable: not handed over
    }
    env = commission._sandbox_env("/tmp/out.glb", base_env=base)
    assert env == {"PATH": "/usr/bin", "OUT_GLB": "/tmp/out.glb"}


def test_urls_and_values_without_a_password_are_kept():
    """Positive control: what Blender needs, and URLs that carry no credential, pass through."""
    base = {
        "PATH": "/usr/bin",
        "HOME": "/home/u",
        "BIO3D_DATA_DIR": "/srv/data",
        "BIO3D_PUBLIC_DATABASE_URL": "sqlite:////srv/data/arena.db",
        "BIO3D_BASE_URL": "https://example.org/arena",
        "HTTPS_PROXY": "http://proxy:3128",
        "NO_AT": "user:name",
        "BAD_URL": "http://[unclosed",
    }
    env = commission._sandbox_env("/tmp/out.glb", base_env=base)
    assert env == {**base, "OUT_GLB": "/tmp/out.glb"}


# --- preflight_sandbox ----------------------------------------------------------------------------


def test_a_blender_that_is_not_executable_is_a_harness_error(tmp_path):
    not_executable = tmp_path / "blender"
    not_executable.write_text("#!/bin/sh\nexit 0\n")
    not_executable.chmod(0o644)
    if os.access(not_executable, os.X_OK):
        pytest.skip("running as a user that can execute any file")
    with pytest.raises(commission.HarnessError) as caught:
        commission.preflight_sandbox(blender_bin=str(not_executable))
    assert str(caught.value).startswith(
        f"sandbox preflight: cannot execute [{str(not_executable)!r}, '--version'] — "
    )
    assert "Permission denied" in str(caught.value)

    # positive control: the same file, executable, passes
    not_executable.chmod(0o755)
    assert commission.preflight_sandbox(blender_bin=str(not_executable)) is None


# --- _final_exception_line ------------------------------------------------------------------------


def test_the_final_exception_is_found_when_its_name_holds_an_underscore():
    error = (
        "Traceback (most recent call last):\n"
        '  File "gen.py", line 3, in <module>\n'
        "ValueError: first\n\n"
        "During handling of the above exception, another exception occurred:\n\n"
        "Traceback (most recent call last):\n"
        '  File "gen.py", line 5, in <module>\n'
        "bl_ext.my_addon.Mesh_Error: the one that killed the script\n\n"
        "@@BIO3D_MODEL_ERROR@@\n"
    )
    assert commission._final_exception_line(error) == (
        "bl_ext.my_addon.Mesh_Error: the one that killed the script"
    )
    # positive control: the plain case
    assert commission._final_exception_line("x\nValueError: boom\n") == "ValueError: boom"
