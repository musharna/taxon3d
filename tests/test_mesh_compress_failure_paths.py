"""Regression tests for `mesh_compress` failure paths found in the 2026-12-15 review.

The regression tests for the bugs below were each seen failing on the unfixed module. The rest are
positive controls (the valid path still works) and guards on the fix itself (a directory at `dst`
is left alone, an unreadable source touches nothing, a failed cleanup does not mask the error):

* `glb_json` raised a bare RecursionError (not a ValueError) on a deeply nested JSON chunk, so
  every caller that reads "ValueError" as "unreadable GLB" let it escape.
* `compress_glb` removed `dst` only when the model changed or did not shrink. A tool that failed,
  timed out or wrote something that is not a GLB left its partial output at `dst`. In the export
  that file is `<asset>.tmpdraco.glb` inside the public bundle.
* `compress_glb` trusted any file already at `dst`. A stale output from an aborted earlier run
  passed as this run's result when the tool exited 0 without writing.
* `compress_glb(p, p)` handed the tool the original as its output. A refusal or an unhelpful
  ratio then deleted the original, which breaks the module's first invariant.
* `toolchain_ready` said yes to Node 18, which cannot run the CLI. Its docstring and the skip
  reason it gates both say Node >= 20.

`subprocess.run` is a recorder throughout; no Node runs.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess

import pytest

from app import gltf_shape, mesh_compress
from tests.test_mesh_compress import _MINIMAL, build_glb


def _tool(monkeypatch, *, produce=None, returncode=0, stdout="", stderr="", raise_exc=None):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if produce is not None:
            with open(cmd[-1], "wb") as fh:
                fh.write(produce)
        if raise_exc is not None:
            raise raise_exc
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    monkeypatch.setattr(mesh_compress.subprocess, "run", fake_run)
    return calls


def _src(tmp_path, pad=4096, name="in.glb"):
    src = tmp_path / name
    src.write_bytes(build_glb(_MINIMAL, b"\x00" * pad))
    return src


def _compress(src, dst):
    return mesh_compress.compress_glb(src, dst, node="n", cli_entry="c")


# --------------------------------------------------------------------------- glb_json


def _nested(depth: int) -> bytes:
    raw = b'{"a":' + b"[" * depth + b"]" * depth + b"}"
    return (
        b"glTF"
        + struct.pack("<II", 2, 20 + len(raw))
        + struct.pack("<II", len(raw), 0x4E4F534A)
        + raw
    )


def test_a_json_chunk_nested_past_the_parser_limit_is_a_malformed_glb():
    with pytest.raises(gltf_shape.MalformedGLB) as e:
        mesh_compress.glb_json(_nested(200_000))
    assert str(e.value) == "malformed GLB: glTF JSON chunk is nested too deeply to read"
    # Positive control: ordinary nesting still reads.
    assert mesh_compress.glb_json(_nested(50)) == {"a": json.loads("[" * 50 + "]" * 50)}


def test_structural_signature_refuses_deep_nesting_as_a_value_error():
    with pytest.raises(ValueError):
        mesh_compress.structural_signature(_nested(200_000))
    assert mesh_compress.structural_signature(build_glb(_MINIMAL))["meshes"] == 1


# --------------------------------------------------------------------------- dst cleanup


def test_a_failing_tool_that_wrote_partial_output_leaves_no_dst(tmp_path, monkeypatch):
    src = _src(tmp_path)
    dst = tmp_path / "out.tmpdraco.glb"
    _tool(monkeypatch, produce=b"glTF\x02\x00\x00\x00trunc", returncode=1, stderr="killed")
    with pytest.raises(RuntimeError, match="exit 1"):
        _compress(src, dst)
    assert not dst.exists()
    # Positive control: a tool that succeeds leaves a kept dst.
    _tool(monkeypatch, produce=build_glb(_MINIMAL))
    assert _compress(src, dst).kept
    assert dst.is_file()


def test_a_tool_timeout_leaves_no_dst(tmp_path, monkeypatch):
    src = _src(tmp_path)
    dst = tmp_path / "out.glb"
    _tool(
        monkeypatch,
        produce=b"glTF partial",
        raise_exc=subprocess.TimeoutExpired(["n"], 900),
    )
    with pytest.raises(subprocess.TimeoutExpired):
        _compress(src, dst)
    assert not dst.exists()


def test_an_output_that_is_not_a_glb_is_refused_and_removed(tmp_path, monkeypatch):
    """The JSON-glTF output the export's comment describes: exit 0, a file, but not binary."""
    src = _src(tmp_path)
    dst = tmp_path / "out.glb"
    _tool(monkeypatch, produce=json.dumps(_MINIMAL).encode())
    with pytest.raises(mesh_compress.NotAGlb):
        _compress(src, dst)
    assert not dst.exists()


def test_an_output_with_a_malformed_json_chunk_is_refused_and_removed(tmp_path, monkeypatch):
    src = _src(tmp_path)
    dst = tmp_path / "out.glb"
    _tool(monkeypatch, produce=build_glb({"meshes": {"not": "a list"}}))
    with pytest.raises(gltf_shape.MalformedGLB):
        _compress(src, dst)
    assert not dst.exists()


def test_a_stale_dst_is_not_taken_for_this_runs_output(tmp_path, monkeypatch):
    src = _src(tmp_path)
    dst = tmp_path / "out.glb"
    dst.write_bytes(build_glb(_MINIMAL))  # small, valid, structurally identical: would be "kept"
    _tool(monkeypatch, returncode=0, stdout="wrote nothing")
    with pytest.raises(RuntimeError) as e:
        _compress(src, dst)
    assert str(e.value) == "gltf-transform draco failed for in.glb (exit 0): wrote nothing"
    assert not dst.exists()
    # Positive control: the same stale dst is simply overwritten by a tool that does write.
    dst.write_bytes(b"stale")
    out = build_glb(_MINIMAL, b"\x01" * 8)
    _tool(monkeypatch, produce=out)
    assert _compress(src, dst).kept
    assert dst.read_bytes() == out


def test_a_directory_at_dst_is_left_alone(tmp_path, monkeypatch):
    src = _src(tmp_path)
    dst = tmp_path / "o.glb"
    dst.mkdir()
    (dst / "keep").write_text("x")
    _tool(monkeypatch, returncode=0)
    with pytest.raises(RuntimeError):
        _compress(src, dst)
    assert (dst / "keep").read_text() == "x"


def test_a_source_that_cannot_be_read_touches_nothing(tmp_path, monkeypatch):
    dst = tmp_path / "out.glb"
    dst.write_bytes(b"prior")
    calls = _tool(monkeypatch, produce=build_glb(_MINIMAL))
    with pytest.raises(FileNotFoundError):
        _compress(tmp_path / "missing.glb", dst)
    assert calls == []
    assert dst.read_bytes() == b"prior"


# --------------------------------------------------------------------------- src is dst


def _same_path_cases(tmp_path, src):
    link = tmp_path / "link.glb"
    link.symlink_to(src)
    hard = tmp_path / "hard.glb"
    os.link(src, hard)
    return [src, tmp_path / "." / src.name, link, hard]


@pytest.mark.parametrize("which", range(4))
def test_dst_that_is_the_source_is_refused_before_the_tool_runs(tmp_path, monkeypatch, which):
    src = _src(tmp_path, pad=1024)
    original = src.read_bytes()
    dst = _same_path_cases(tmp_path, src)[which]
    # A tool that would enlarge it: unfixed, compress_glb wrote over the original, judged it
    # not worth keeping and unlinked it.
    calls = _tool(monkeypatch, produce=build_glb(_MINIMAL, b"\x00" * 8192))
    with pytest.raises(ValueError) as e:
        _compress(src, dst)
    assert str(e.value) == (
        f"in.glb: the output path {str(dst)!r} is the source itself; "
        "compression writes a separate serving copy and never touches the original"
    )
    assert calls == []
    assert src.read_bytes() == original


def test_a_distinct_dst_beside_the_source_still_compresses(tmp_path, monkeypatch):
    src = _src(tmp_path)
    original = src.read_bytes()
    _tool(monkeypatch, produce=build_glb(_MINIMAL))
    assert _compress(src, src.with_name("in.tmpdraco.glb")).kept
    assert src.read_bytes() == original


# --------------------------------------------------------------------------- toolchain_ready


@pytest.mark.parametrize("major,ready", [(18, False), (19, False), (20, True), (24, True)])
def test_toolchain_ready_needs_the_minimum_node(monkeypatch, tmp_path, major, ready):
    cli = tmp_path / "cli.js"
    cli.write_text("")
    monkeypatch.setenv("BIO3D_GLTF_TRANSFORM_CLI", str(cli))
    monkeypatch.setattr(mesh_compress, "detect_node_major", lambda binary: major)
    assert mesh_compress.toolchain_ready() is ready


def test_a_dst_that_cannot_be_removed_does_not_mask_the_tools_error(tmp_path, monkeypatch):
    """Cleanup is best effort: the error the caller sees is the tool's, not the unlink's."""
    src = _src(tmp_path)
    dst = tmp_path / "out.glb"
    _tool(monkeypatch, produce=b"partial", returncode=2, stderr="draco: boom")

    def refuse(self, missing_ok=False):
        raise PermissionError("read-only bundle")

    monkeypatch.setattr(type(dst), "unlink", refuse)
    with pytest.raises(RuntimeError) as e:
        _compress(src, dst)
    assert type(e.value) is RuntimeError
    assert str(e.value) == "gltf-transform draco failed for in.glb (exit 2): draco: boom"
