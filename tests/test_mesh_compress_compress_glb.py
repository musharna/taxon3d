"""Exact values for `mesh_compress.compress_glb`, the one function that runs Draco on a served mesh.

Its tests read `kept`, whether `dst` existed and a word of each error, so the call made to the
CLI (its keywords and the 900 s default timeout), the whole of each refusal message (which
stream it quotes, the strip and the 400-character cap), the sizes in the result and which
failures remove `dst` could change unseen. `subprocess.run` is a recorder that writes the
"compressed" file itself; no Node runs.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from app import mesh_compress
from tests.test_mesh_compress import _MINIMAL, build_glb


def _tool(monkeypatch, *, produce=None, returncode=0, stdout="", stderr=""):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if produce is not None:
            open(cmd[-1], "wb").write(produce)
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    monkeypatch.setattr(mesh_compress.subprocess, "run", fake_run)
    return calls


def _src(tmp_path, pad=4096):
    src = tmp_path / "in.glb"
    src.write_bytes(build_glb(_MINIMAL, b"\x00" * pad))
    return src


def test_kept_result_and_the_exact_call(tmp_path, monkeypatch):
    src = _src(tmp_path, 4096)
    out = build_glb(_MINIMAL, b"\x00" * 16)
    calls = _tool(monkeypatch, produce=out)
    dst = tmp_path / "out.glb"
    res = mesh_compress.compress_glb(str(src), str(dst), node="nodebin", cli_entry="cli.js")
    assert res == mesh_compress.CompressionResult(src.stat().st_size, len(out), kept=True)
    assert dst.read_bytes() == out
    assert calls == [
        (
            ["nodebin", "cli.js", "draco", str(src), str(dst)],
            {"capture_output": True, "text": True, "timeout": 900, "check": False},
        )
    ]


def test_the_timeout_is_passed_through(tmp_path, monkeypatch):
    src = _src(tmp_path)
    calls = _tool(monkeypatch, produce=build_glb(_MINIMAL))
    mesh_compress.compress_glb(src, tmp_path / "o.glb", node="n", cli_entry="c", timeout=7)
    assert calls[0][1]["timeout"] == 7


def test_not_worth_keeping_removes_dst_and_reports_both_sizes(tmp_path, monkeypatch):
    src = _src(tmp_path, 1024)
    out = build_glb(_MINIMAL, b"\x00" * 8192)
    _tool(monkeypatch, produce=out)
    dst = tmp_path / "out.glb"
    res = mesh_compress.compress_glb(src, dst, node="n", cli_entry="c")
    assert res == mesh_compress.CompressionResult(src.stat().st_size, len(out), kept=False)
    assert not dst.exists()


def test_a_failing_exit_quotes_stderr_stripped(tmp_path, monkeypatch):
    src = _src(tmp_path)
    _tool(monkeypatch, returncode=3, stdout="ignored", stderr="  draco: boom\n")
    with pytest.raises(RuntimeError) as e:
        mesh_compress.compress_glb(src, tmp_path / "o.glb", node="n", cli_entry="c")
    assert type(e.value) is RuntimeError
    assert str(e.value) == "gltf-transform draco failed for in.glb (exit 3): draco: boom"
    # Positive control: the same source compresses when the tool succeeds.
    _tool(monkeypatch, produce=build_glb(_MINIMAL))
    assert mesh_compress.compress_glb(src, tmp_path / "o.glb", node="n", cli_entry="c").kept


def test_a_failing_exit_with_no_stderr_quotes_stdout(tmp_path, monkeypatch):
    src = _src(tmp_path)
    _tool(monkeypatch, returncode=1, stdout="\tout text \n", stderr="")
    with pytest.raises(RuntimeError) as e:
        mesh_compress.compress_glb(src, tmp_path / "o.glb", node="n", cli_entry="c")
    assert str(e.value) == "gltf-transform draco failed for in.glb (exit 1): out text"


def test_a_failing_exit_with_no_output_at_all(tmp_path, monkeypatch):
    src = _src(tmp_path)
    _tool(monkeypatch, returncode=1, stdout=None, stderr=None)
    with pytest.raises(RuntimeError) as e:
        mesh_compress.compress_glb(src, tmp_path / "o.glb", node="n", cli_entry="c")
    assert str(e.value) == "gltf-transform draco failed for in.glb (exit 1): "


def test_the_quoted_output_is_capped_at_400_characters(tmp_path, monkeypatch):
    src = _src(tmp_path)
    _tool(monkeypatch, returncode=1, stderr=" " + "a" * 399 + "bc")
    with pytest.raises(RuntimeError) as e:
        mesh_compress.compress_glb(src, tmp_path / "o.glb", node="n", cli_entry="c")
    assert str(e.value) == "gltf-transform draco failed for in.glb (exit 1): " + "a" * 399 + "b"


def test_exit_zero_without_an_output_file_is_a_failure(tmp_path, monkeypatch):
    src = _src(tmp_path)
    _tool(monkeypatch, returncode=0, stdout="wrote nothing", stderr="")
    with pytest.raises(RuntimeError) as e:
        mesh_compress.compress_glb(src, tmp_path / "o.glb", node="n", cli_entry="c")
    assert str(e.value) == "gltf-transform draco failed for in.glb (exit 0): wrote nothing"


def test_exit_zero_with_a_directory_at_dst_is_a_failure(tmp_path, monkeypatch):
    src = _src(tmp_path)
    (tmp_path / "o.glb").mkdir()
    _tool(monkeypatch, returncode=0, stderr="dir")
    with pytest.raises(RuntimeError) as e:
        mesh_compress.compress_glb(src, tmp_path / "o.glb", node="n", cli_entry="c")
    assert str(e.value) == "gltf-transform draco failed for in.glb (exit 0): dir"


def test_a_changed_model_is_refused_whole_and_dst_removed(tmp_path, monkeypatch):
    src = _src(tmp_path, 4096)
    stripped = json.loads(json.dumps(_MINIMAL))
    del stripped["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
    stripped["materials"] = []
    _tool(monkeypatch, produce=build_glb(stripped))
    dst = tmp_path / "out.glb"
    with pytest.raises(mesh_compress.CompressionChangedTheModel) as e:
        mesh_compress.compress_glb(src, dst, node="n", cli_entry="c")
    assert str(e.value) == (
        "in.glb: compression altered the model — attributes: "
        "('NORMAL', 'POSITION', 'TEXCOORD_0') -> ('NORMAL', 'POSITION'); "
        "materials: 1 -> 0. Refusing to serve it."
    )
    assert not dst.exists()


def _vanish_dst_during(monkeypatch, name, dst):
    """Run the real `name`, then delete dst, as a concurrent cleaner of the bundle dir would:
    the unlink that follows must not turn the outcome into a FileNotFoundError."""
    real = getattr(mesh_compress, name)

    def wrapper(*args, **kwargs):
        out = real(*args, **kwargs)
        dst.unlink()
        return out

    monkeypatch.setattr(mesh_compress, name, wrapper)


def test_a_changed_model_whose_dst_is_already_gone_is_still_refused(tmp_path, monkeypatch):
    src = _src(tmp_path)
    stripped = json.loads(json.dumps(_MINIMAL))
    stripped["materials"] = []
    _tool(monkeypatch, produce=build_glb(stripped))
    dst = tmp_path / "out.glb"
    _vanish_dst_during(monkeypatch, "structural_diff", dst)
    with pytest.raises(mesh_compress.CompressionChangedTheModel) as e:
        mesh_compress.compress_glb(src, dst, node="n", cli_entry="c")
    assert str(e.value) == (
        "in.glb: compression altered the model — materials: 1 -> 0. Refusing to serve it."
    )


def test_an_unhelpful_output_whose_dst_is_already_gone_is_still_not_kept(tmp_path, monkeypatch):
    src = _src(tmp_path, 1024)
    out = build_glb(_MINIMAL, b"\x00" * 8192)
    _tool(monkeypatch, produce=out)
    dst = tmp_path / "out.glb"
    _vanish_dst_during(monkeypatch, "worth_keeping", dst)
    res = mesh_compress.compress_glb(src, dst, node="n", cli_entry="c")
    assert res == mesh_compress.CompressionResult(src.stat().st_size, len(out), kept=False)
    assert not dst.exists()
