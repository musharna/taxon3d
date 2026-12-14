"""Exact values for `mesh_compress.detect_node_major`, the one call that runs `node --version`.

No test ran it: every caller's test replaced it, so the command, each keyword handed to
`subprocess.run`, which stream is read and which failures read as "no Node" could all change
unseen. `subprocess.run` is a recorder here; no process is started.
"""

from __future__ import annotations

import subprocess

import pytest

from app import mesh_compress


def _recorder(monkeypatch, result=None, exc=None):
    calls = []

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))
        if exc is not None:
            raise exc
        return result

    monkeypatch.setattr(mesh_compress.subprocess, "run", fake_run)
    return calls


def test_runs_the_binary_with_version_and_reads_stdout(monkeypatch):
    calls = _recorder(
        monkeypatch,
        subprocess.CompletedProcess(["n"], 0, stdout="v22.4.1\n", stderr="v18.0.0\n"),
    )
    assert mesh_compress.detect_node_major("/opt/node/bin/node") == 22
    assert calls == [
        (
            (["/opt/node/bin/node", "--version"],),
            {"capture_output": True, "text": True, "timeout": 30, "check": False},
        )
    ]


def test_unreadable_output_is_none(monkeypatch):
    _recorder(monkeypatch, subprocess.CompletedProcess(["n"], 0, stdout="garbage", stderr=""))
    assert mesh_compress.detect_node_major("node") is None


@pytest.mark.parametrize(
    "exc",
    [
        FileNotFoundError("no such file"),
        PermissionError("denied"),
        subprocess.TimeoutExpired(["node", "--version"], 30),
        subprocess.SubprocessError("other"),
    ],
)
def test_a_binary_that_cannot_run_is_none_beside_one_that_can(monkeypatch, exc):
    _recorder(monkeypatch, exc=exc)
    assert mesh_compress.detect_node_major("node") is None
    _recorder(monkeypatch, subprocess.CompletedProcess(["n"], 0, stdout="v20.0.0", stderr=""))
    assert mesh_compress.detect_node_major("node") == 20


def test_other_errors_are_not_swallowed(monkeypatch):
    _recorder(monkeypatch, exc=ValueError("not a process failure"))
    with pytest.raises(ValueError, match="^not a process failure$"):
        mesh_compress.detect_node_major("node")
