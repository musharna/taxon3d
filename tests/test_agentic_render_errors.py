"""`agentic.render_glb_png` raises RuntimeError on every failure, as its docstring says.

Found in the 2026-12-15 review of `app/agentic.py`: a hung Blender raised
`subprocess.TimeoutExpired`, a missing one `FileNotFoundError`, and a Blender that printed one byte
that is not UTF-8 raised `UnicodeDecodeError`, which also threw away a render that had finished.

No real Blender runs: `subprocess.run` is replaced by a recorder, and the two tests that need the
real output decoding run a few-line shell script standing in for Blender.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from app import agentic

PNG = b"\x89PNG\r\n\x1a\nfake"


class _Run:
    """Stand-in for subprocess.run: records each call, writes `png` to OUT_PNG when given, then
    returns a CompletedProcess or raises `exc`."""

    def __init__(self, *, rc=0, png=PNG, stderr="", exc=None):
        self.rc, self.png, self.stderr, self.exc = rc, png, stderr, exc
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append({"cmd": cmd, **kw})
        if self.exc is not None:
            raise self.exc
        if self.png is not None:
            Path(kw["env"]["OUT_PNG"]).write_bytes(self.png)
        return subprocess.CompletedProcess(cmd, self.rc, stdout="", stderr=self.stderr)


# --- 1. render_glb_png raises RuntimeError on every failure -----------------------------------


def test_a_hung_blender_is_a_runtime_error_naming_the_timeout(monkeypatch):
    run = _Run(exc=subprocess.TimeoutExpired(["blender"], 7))
    monkeypatch.setattr(agentic.subprocess, "run", run)

    with pytest.raises(RuntimeError) as caught:
        agentic.render_glb_png("in.glb", timeout_s=7)

    assert str(caught.value) == "render failed: blender did not finish within 7s"
    assert isinstance(caught.value.__cause__, subprocess.TimeoutExpired)
    assert run.calls[0]["timeout"] == 7


def test_a_blender_that_cannot_be_started_is_a_runtime_error_naming_it(tmp_path):
    missing = str(tmp_path / "no-such-blender")

    with pytest.raises(RuntimeError) as caught:
        agentic.render_glb_png("in.glb", blender_bin=missing)

    assert str(caught.value).startswith(f"render failed: cannot execute {missing!r}: ")
    assert isinstance(caught.value.__cause__, FileNotFoundError)


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell for the stand-in")
def test_output_that_is_not_utf8_does_not_lose_a_finished_render(tmp_path):
    # A stand-in Blender: one Latin-1 byte on stderr (and stdout), then the PNG. The real
    # subprocess decodes it, which is the step that used to raise.
    fake = tmp_path / "blender"
    fake.write_text(
        "#!/bin/sh\n"
        "printf 'caf\\351\\n'\n"
        "printf 'caf\\351\\n' >&2\n"
        "printf '\\211PNG\\r\\n\\032\\nok' > \"$OUT_PNG\"\n"
    )
    fake.chmod(0o755)

    assert agentic.render_glb_png("in.glb", blender_bin=str(fake)) == b"\x89PNG\r\n\x1a\nok"


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell for the stand-in")
def test_a_failed_render_with_non_utf8_stderr_still_names_the_exit_code(tmp_path):
    fake = tmp_path / "blender"
    fake.write_text("#!/bin/sh\nprintf 'bad \\351 import\\n' >&2\nexit 1\n")
    fake.chmod(0o755)

    with pytest.raises(RuntimeError) as caught:
        agentic.render_glb_png("in.glb", blender_bin=str(fake))

    assert str(caught.value) == "render failed: rc=1 bad � import\n"


def test_render_success_and_its_failure_control(monkeypatch):
    # Control: a clean exit with a PNG returns its bytes, through the exact command line.
    run = _Run()
    monkeypatch.setattr(agentic.subprocess, "run", run)
    assert agentic.render_glb_png(Path("/x/in.glb"), blender_bin="bl", timeout_s=9) == PNG
    (call,) = run.calls
    td = call["cwd"]
    assert call["cmd"] == ["bl", "--background", "--python", str(Path(td) / "render.py")]
    assert call["env"]["IN_GLB"] == "/x/in.glb"
    assert call["env"]["OUT_PNG"] == str(Path(td) / "out.png")
    assert call["timeout"] == 9 and call["capture_output"] is True and call["text"] is True
    assert not Path(td).exists()  # the temp dir is gone once the bytes are read

    # A non-zero exit is refused with the tail of stderr, even when a PNG was written.
    run = _Run(rc=2, stderr="x" * 600 + "tail")
    monkeypatch.setattr(agentic.subprocess, "run", run)
    with pytest.raises(RuntimeError) as caught:
        agentic.render_glb_png("in.glb")
    assert str(caught.value) == "render failed: rc=2 " + ("x" * 496 + "tail")


@pytest.mark.parametrize("png", [None, b""], ids=["no-file", "empty-file"])
def test_a_clean_exit_without_a_png_is_refused(monkeypatch, png):
    monkeypatch.setattr(agentic.subprocess, "run", _Run(png=png, stderr="no mesh in glb"))
    with pytest.raises(RuntimeError) as caught:
        agentic.render_glb_png("in.glb")
    assert str(caught.value) == "render failed: rc=0 no mesh in glb"
