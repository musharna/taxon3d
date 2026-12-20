"""`commission.preflight_sandbox`, the check that the sandbox can run Blender before any call.

Its tests ran `true` and `false` for real and matched a word of each message, so 21 of its 33
mutants survived mutmut (#195): the command's default Blender and its `--version`, how the process
is run (captured, as text, with a 60 s budget), and every message could change unseen. Here
`subprocess.run` is a stand-in that records each call and returns or raises what the test says,
and every message is compared whole, each beside a preflight that passes. No process is started.
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace as NS

import pytest

from app import commission


class _Run:
    def __init__(self, monkeypatch):
        self.calls: list[tuple] = []
        self.will()
        monkeypatch.setattr(
            commission,
            "subprocess",
            NS(run=self, TimeoutExpired=subprocess.TimeoutExpired),
        )

    def will(self, *, returncode=0, stderr="", raises=None):
        self.returncode, self.stderr, self.raises = returncode, stderr, raises

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.raises is not None:
            raise self.raises
        return subprocess.CompletedProcess(args[0], self.returncode, "Blender 4.2.0\n", self.stderr)


_HOW = {
    "capture_output": True,
    "text": True,
    "encoding": "utf-8",  # whatever the locale: Blender prints the names it imports
    "errors": "replace",
    "timeout": 60,
}


@pytest.fixture
def run(monkeypatch):
    return _Run(monkeypatch)


def test_a_bare_preflight_asks_blender_for_its_version_and_passes(run):
    assert commission.preflight_sandbox() is None
    assert run.calls == [((["blender", "--version"],), _HOW)]


def test_a_prefix_wraps_the_callers_blender(run):
    commission.preflight_sandbox(sandbox_prefix=["heavy-run", "--mem=8G"], blender_bin="/opt/b")
    commission.preflight_sandbox(sandbox_prefix=[], blender_bin="b2")

    assert run.calls == [
        ((["heavy-run", "--mem=8G", "/opt/b", "--version"],), _HOW),
        ((["b2", "--version"],), _HOW),
    ]


@pytest.mark.parametrize("code", [1, 2, -9])
def test_a_wrapper_that_exits_nonzero_stops_the_run_with_the_end_of_its_stderr(run, code):
    # 300 numbered five-character lines, so the kept 500 characters start exactly at line 0200.
    run.will(returncode=code, stderr="".join(f"{n:04d}\n" for n in range(300)))

    with pytest.raises(commission.HarnessError) as caught:
        commission.preflight_sandbox(sandbox_prefix=["heavy-run"])

    kept = "".join(f"{n:04d}\n" for n in range(200, 300))
    assert str(caught.value) == (
        f"sandbox preflight FAILED (exit {code}) for ['heavy-run', 'blender', '--version']. The "
        "wrapper cannot run Blender, so every attempt would be recorded as the MODEL failing. "
        f"stderr: {kept!r}. "
        "(heavy-run needs a systemd user session — it exits 1 under a detached setsid. Run "
        "via jobd, or pass --sandbox-prefix '' to drop the memory cap.)"
    )
    run.will(returncode=0)
    commission.preflight_sandbox(sandbox_prefix=["heavy-run"])


def test_a_command_that_is_not_there_stops_the_run_naming_it(run):
    run.will(raises=FileNotFoundError(2, "No such file or directory", "not-blender"))

    with pytest.raises(commission.HarnessError) as caught:
        commission.preflight_sandbox(blender_bin="not-blender")

    assert str(caught.value) == (
        "sandbox preflight: cannot execute ['not-blender', '--version'] — "
        "[Errno 2] No such file or directory: 'not-blender'"
    )
    assert caught.value.__cause__ is None and caught.value.__suppress_context__ is True
    run.will()
    commission.preflight_sandbox(blender_bin="blender")


def test_a_command_that_hangs_stops_the_run(run):
    run.will(raises=subprocess.TimeoutExpired(["blender", "--version"], 60))

    with pytest.raises(commission.HarnessError) as caught:
        commission.preflight_sandbox()

    assert str(caught.value) == "sandbox preflight: ['blender', '--version'] hung past 60s"
    assert caught.value.__suppress_context__ is True
    run.will()
    commission.preflight_sandbox()
