"""Edge-input regressions for scripts/helios_glb.py (review 2026-12-15).

`force_mask_alpha` promises to "fail loud on a non-GLB rather than emitting garbage" with a
ValueError, and `to_textured_glb` promises `BlenderUnavailable` when no usable Blender is
available. Each test below failed on the code before the fix; each sits beside a positive control
showing the valid path still works. Nothing here runs Blender: `subprocess.run` is mocked, and
the mock writes the GLB Blender would have written.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess

import pytest

from scripts import helios_glb
from scripts.helios_glb import BlenderUnavailable, force_mask_alpha, to_textured_glb

_JSON = 0x4E4F534A
_BIN = 0x004E4942
_LEAF = {"name": "leaf", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
_FRUIT = {"name": "fruit", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.1, 0.1, 1]}}


def _chunk(kind: int, payload: bytes, pad: bytes) -> bytes:
    payload += pad * (-len(payload) % 4)
    return struct.pack("<II", len(payload), kind) + payload


def _glb(doc, blob: bytes = b"\x00\x00\x00\x00", *, version: int = 2) -> bytes:
    raw = doc if isinstance(doc, bytes) else json.dumps(doc).encode()
    chunks = _chunk(_JSON, raw, b" ") + _chunk(_BIN, blob, b"\x00")
    return struct.pack("<III", 0x46546C67, version, 12 + len(chunks)) + chunks


def _doc(*materials):
    return {"asset": {"version": "2.0"}, "materials": list(materials)}


def _json_of(glb: bytes) -> dict:
    clen, ctype = struct.unpack("<II", glb[12:20])
    assert ctype == _JSON
    return json.loads(glb[20 : 20 + clen])


# --------------------------------------------------------------------------- positive controls


def test_valid_glb_still_patches_textured_and_keeps_colored_material():
    out = force_mask_alpha(_glb(_doc(_LEAF, _FRUIT)), cutoff=0.5)
    leaf, fruit = _json_of(out)["materials"]
    assert (leaf["alphaMode"], leaf["alphaCutoff"], leaf["doubleSided"]) == ("MASK", 0.5, True)
    assert fruit == _FRUIT
    assert struct.unpack("<I", out[8:12])[0] == len(out)


@pytest.mark.parametrize("cutoff", [0, 0.0, 0.4, 1, 1.0])
def test_boundary_cutoffs_are_accepted(cutoff):
    out = force_mask_alpha(_glb(_doc(_LEAF)), cutoff=cutoff)
    assert _json_of(out)["materials"][0]["alphaCutoff"] == cutoff


def test_glb_without_materials_key_is_a_no_op_patch():
    doc = {"asset": {"version": "2.0"}}
    assert _json_of(force_mask_alpha(_glb(doc))) == doc


def test_unicode_material_names_round_trip():
    leaf = dict(_LEAF, name="葉 \U0001f33f leaf")
    out = force_mask_alpha(_glb(_doc(leaf)))
    assert _json_of(out)["materials"][0]["name"] == "葉 \U0001f33f leaf"


# --------------------------------------------------------------------------- malformed containers


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"glTF", id="magic-only"),
        pytest.param(b"glTF\x02\x00\x00\x00\x0c\x00\x00\x00", id="header-without-json-chunk"),
        pytest.param(b"glTF\x02\x00\x00\x00\x10\x00\x00\x00\x00\x00", id="short-chunk-header"),
    ],
)
def test_short_input_is_a_value_error_not_struct_error(data):
    # Before: struct.error (not a ValueError) escaped for anything under 20 bytes.
    with pytest.raises(ValueError, match="GLB"):
        force_mask_alpha(data)


def test_truncated_glb_is_refused_not_restamped_as_valid():
    # Before: the declared length was ignored and rewritten to match the truncated bytes, so a
    # cut-off BIN chunk came back inside a header that claims the file is whole.
    good = _glb(_doc(_LEAF), blob=b"\x01" * 64)
    with pytest.raises(ValueError, match="length"):
        force_mask_alpha(good[:-16])


def test_trailing_bytes_past_declared_length_are_refused():
    good = _glb(_doc(_LEAF))
    with pytest.raises(ValueError, match="length"):
        force_mask_alpha(good + b"JUNK")


def test_json_chunk_longer_than_file_is_refused():
    glb = bytearray(_glb(_doc(_LEAF)))
    glb[12:16] = struct.pack("<I", len(glb))  # chunkLength runs past the end of the file
    with pytest.raises(ValueError, match="JSON chunk"):
        force_mask_alpha(bytes(glb))


def test_first_chunk_not_json_is_refused():
    glb = bytearray(_glb(_doc(_LEAF)))
    glb[16:20] = struct.pack("<I", _BIN)
    with pytest.raises(ValueError, match="JSON"):
        force_mask_alpha(bytes(glb))


def test_glb_version_1_is_refused_not_rewritten_with_v2_layout():
    # Before: a glTF 1.0 binary was parsed with the 2.0 chunk layout and re-emitted stamped v1.
    with pytest.raises(ValueError, match="version"):
        force_mask_alpha(_glb(_doc(_LEAF), version=1))


@pytest.mark.parametrize(
    "doc",
    [
        pytest.param([], id="json-array"),
        pytest.param(None, id="json-null"),
        pytest.param({"materials": {"0": _LEAF}}, id="materials-object"),
        pytest.param({"materials": None}, id="materials-null"),
        pytest.param({"materials": ["leaf"]}, id="material-string"),
        pytest.param({"materials": [{"pbrMetallicRoughness": []}]}, id="pbr-array"),
        pytest.param({"materials": [{"pbrMetallicRoughness": None}]}, id="pbr-null"),
    ],
)
def test_malformed_gltf_json_is_a_value_error(doc):
    # Before: AttributeError / TypeError from `js.get` / `m.get` on the wrong JSON shape.
    with pytest.raises(ValueError, match="malformed GLB"):
        force_mask_alpha(_glb(doc))


def test_deeply_nested_json_is_a_value_error_not_recursion_error():
    raw = b"[" * 200_000 + b"]" * 200_000
    with pytest.raises(ValueError):
        force_mask_alpha(_glb(raw))


def test_non_utf8_json_chunk_is_a_value_error():
    with pytest.raises(ValueError):
        force_mask_alpha(_glb(b'{"a":"\xff"}'))


# --------------------------------------------------------------------------- cutoff


@pytest.mark.parametrize(
    "cutoff",
    [math.nan, math.inf, -math.inf, -0.1, -1, True, "0.4", None],
    ids=["nan", "inf", "-inf", "negative", "negative-int", "bool", "str", "none"],
)
def test_invalid_cutoff_is_refused(cutoff):
    # Before: NaN/inf became the bare tokens NaN/Infinity (not JSON, so not a GLB a viewer can
    # read), a negative cutoff broke glTF's `alphaCutoff >= 0`, and True became JSON `true`.
    with pytest.raises(ValueError, match="cutoff"):
        force_mask_alpha(_glb(_doc(_LEAF)), cutoff=cutoff)


def test_invalid_cutoff_is_refused_even_with_no_textured_material():
    with pytest.raises(ValueError, match="cutoff"):
        force_mask_alpha(_glb(_doc(_FRUIT)), cutoff=math.nan)


# --------------------------------------------------------------------------- to_textured_glb


@pytest.fixture
def tools(tmp_path):
    blender = tmp_path / "blender"
    blender.write_bytes(b"#!/bin/sh\n")
    tex = tmp_path / "leaf.png"
    tex.write_bytes(b"\x89PNG")
    return str(blender), str(tex)


def _fake_run(glb: bytes | None = None, *, returncode: int = 0, stderr: bytes = b""):
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw))
        if glb is not None:
            out = cmd[cmd.index("--") + 2]
            with open(out, "wb") as f:
                f.write(glb)
        return subprocess.CompletedProcess(cmd, returncode, stdout=b"", stderr=stderr)

    run.calls = calls
    return run


def test_to_textured_glb_happy_path_runs_blender_and_patches(monkeypatch, tools):
    blender, tex = tools
    run = _fake_run(_glb(_doc(_LEAF, _FRUIT)))
    monkeypatch.setattr(helios_glb.subprocess, "run", run)
    out = to_textured_glb("plant.obj", blender_bin=blender, leaf_tex=tex, alpha_cutoff=0.3)
    leaf, fruit = _json_of(out)["materials"]
    assert (leaf["alphaMode"], leaf["alphaCutoff"]) == ("MASK", 0.3)
    assert fruit == _FRUIT
    ((cmd, kw),) = run.calls
    assert cmd[:3] == [blender, "-b", "-P"]
    assert cmd[4:6] == ["--", "plant.obj"] and cmd[-1] == tex
    assert kw["timeout"] == 300 and kw["capture_output"] is True


def test_to_textured_glb_cleans_its_temp_dir(monkeypatch, tools):
    blender, tex = tools
    run = _fake_run(_glb(_doc(_LEAF)))
    monkeypatch.setattr(helios_glb.subprocess, "run", run)
    to_textured_glb("p.obj", blender_bin=blender, leaf_tex=tex)
    ((cmd, _kw),) = run.calls
    script = cmd[3]
    import os

    assert not os.path.exists(os.path.dirname(script))


def test_missing_blender_is_blender_unavailable(tools):
    _blender, tex = tools
    with pytest.raises(BlenderUnavailable, match="Blender binary not found"):
        to_textured_glb("p.obj", blender_bin="/nonexistent/blender", leaf_tex=tex)


def test_missing_leaf_texture_is_blender_unavailable(tools):
    blender, _tex = tools
    with pytest.raises(BlenderUnavailable, match="leaf texture not found"):
        to_textured_glb("p.obj", blender_bin=blender, leaf_tex="/nonexistent/leaf.png")


@pytest.mark.parametrize(
    "err",
    [
        PermissionError(13, "Permission denied"),  # a directory, or a file without +x
        FileNotFoundError(2, "No such file or directory"),  # removed after the exists() check
        OSError(8, "Exec format error"),  # not an executable at all
    ],
    ids=["permission", "vanished", "exec-format"],
)
def test_unrunnable_blender_is_blender_unavailable(monkeypatch, tools, err):
    # Before: the OSError from exec escaped, although BlenderUnavailable is documented as what
    # "no usable Blender binary" raises.
    blender, tex = tools

    def run(cmd, **kw):
        raise err

    monkeypatch.setattr(helios_glb.subprocess, "run", run)
    with pytest.raises(BlenderUnavailable, match="cannot run Blender") as ei:
        to_textured_glb("p.obj", blender_bin=blender, leaf_tex=tex)
    assert ei.value.__cause__ is err


def test_blender_dir_as_binary_is_blender_unavailable(monkeypatch, tmp_path, tools):
    _blender, tex = tools

    def run(cmd, **kw):
        raise PermissionError(13, "Permission denied", cmd[0])

    monkeypatch.setattr(helios_glb.subprocess, "run", run)
    with pytest.raises(BlenderUnavailable):
        to_textured_glb("p.obj", blender_bin=str(tmp_path), leaf_tex=tex)


def test_no_glb_with_non_utf8_stderr_keeps_blenders_message(monkeypatch, tools):
    # Before: `proc.stderr.decode()` raised UnicodeDecodeError on the first non-UTF-8 byte, so
    # the caller saw a codec error instead of Blender's traceback.
    blender, tex = tools
    stderr = b"Error: Python: Traceback\n caf\xe9 \xff\nStopIteration: no MESH object\n"
    monkeypatch.setattr(helios_glb.subprocess, "run", _fake_run(None, returncode=1, stderr=stderr))
    with pytest.raises(RuntimeError, match="no MESH object") as ei:
        to_textured_glb("p.obj", blender_bin=blender, leaf_tex=tex)
    assert "exit 1" in str(ei.value)


def test_no_glb_error_keeps_only_the_stderr_tail(monkeypatch, tools):
    blender, tex = tools
    stderr = b"x" * 2000 + b"TAIL-MARKER"
    monkeypatch.setattr(helios_glb.subprocess, "run", _fake_run(None, returncode=0, stderr=stderr))
    with pytest.raises(RuntimeError, match="TAIL-MARKER") as ei:
        to_textured_glb("p.obj", blender_bin=blender, leaf_tex=tex)
    assert len(str(ei.value)) < 600


def test_timeout_propagates(monkeypatch, tools):
    blender, tex = tools

    def run(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])

    monkeypatch.setattr(helios_glb.subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        to_textured_glb("p.obj", blender_bin=blender, leaf_tex=tex, timeout_s=7)


@pytest.mark.parametrize("cutoff", [math.nan, -0.5, math.inf])
def test_invalid_alpha_cutoff_is_refused_before_blender_runs(monkeypatch, tools, cutoff):
    # Before: Blender ran for up to `timeout_s` first, then NaN/inf came out as invalid JSON
    # and a negative cutoff as an out-of-spec material, with no error at all.
    blender, tex = tools
    run = _fake_run(_glb(_doc(_LEAF)))
    monkeypatch.setattr(helios_glb.subprocess, "run", run)
    with pytest.raises(ValueError, match="cutoff"):
        to_textured_glb("p.obj", blender_bin=blender, leaf_tex=tex, alpha_cutoff=cutoff)
    assert run.calls == []


def test_truncated_blender_output_is_refused(monkeypatch, tools):
    blender, tex = tools
    good = _glb(_doc(_LEAF), blob=b"\x01" * 64)
    monkeypatch.setattr(helios_glb.subprocess, "run", _fake_run(good[:-8]))
    with pytest.raises(ValueError, match="length"):
        to_textured_glb("p.obj", blender_bin=blender, leaf_tex=tex)
