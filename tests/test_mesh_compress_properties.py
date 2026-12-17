"""Property tests for `mesh_compress`'s invariants (hypothesis, derandomized like the fuzz suite).

* `glb_json` gives back exactly the JSON object a container carries, and on any other bytes it
  raises a ValueError and nothing else.
* `structural_signature` counts every list it names, takes the union of attribute names, and does
  not depend on primitive order.
* `structural_diff` is empty exactly when two signatures are equal, with one line per differing key
  in key order.
* `worth_keeping` and `CompressionResult.ratio` agree with their formulas at every size.
* `compress_glb` never changes the source, and leaves `dst` behind exactly when the result is kept,
  whatever the tool does. The tool is a stub; no Node runs.
"""

from __future__ import annotations

import json
import string
import struct
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import mesh_compress
from tests.test_mesh_compress import _MINIMAL, build_glb

PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

_scalars = (
    st.none()
    | st.booleans()
    | st.integers(-(2**53), 2**53)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=12)
)
_json = st.recursive(
    _scalars,
    lambda kids: (
        st.lists(kids, max_size=4) | st.dictionaries(st.text(max_size=8), kids, max_size=4)
    ),
    max_leaves=20,
)
_objects = st.dictionaries(st.text(max_size=8), _json, max_size=6)


# --------------------------------------------------------------------------- glb_json


@PROPS
@given(_objects, st.binary(max_size=64))
def test_glb_json_returns_exactly_the_json_object(doc, blob):
    assert mesh_compress.glb_json(build_glb(doc, blob)) == doc


@PROPS
@given(st.binary(max_size=300))
def test_glb_json_on_arbitrary_bytes_is_a_dict_or_a_value_error(data):
    try:
        out = mesh_compress.glb_json(data)
    except ValueError:
        return
    assert isinstance(out, dict)


@PROPS
@given(st.binary(max_size=300), st.integers(0, 2**32 - 1))
def test_glb_json_on_any_json_chunk_body_is_a_dict_or_a_value_error(body, length):
    data = b"glTF" + struct.pack("<II", 2, 0) + struct.pack("<II", length, 0x4E4F534A) + body
    try:
        out = mesh_compress.glb_json(data)
    except ValueError:
        return
    assert isinstance(out, dict)


@PROPS
@given(st.integers(1, 400_000))
def test_glb_json_on_any_nesting_depth_is_a_dict_or_a_value_error(depth):
    raw = b'{"a":' + b"[" * depth + b"]" * depth + b"}"
    data = b"glTF" + struct.pack("<II", 2, 0) + struct.pack("<II", len(raw), 0x4E4F534A) + raw
    try:
        out = mesh_compress.glb_json(data)
    except ValueError:
        return
    assert set(out) == {"a"}


# --------------------------------------------------------------------------- signature


_attr_names = st.sampled_from(["POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "TEXCOORD_1",
                               "COLOR_0", "JOINTS_0", "WEIGHTS_0", "_CUSTOM", "é"])  # fmt: skip
_prim = st.dictionaries(_attr_names, st.integers(0, 9), max_size=5).map(lambda a: {"attributes": a})
_mesh = st.lists(_prim, max_size=4).map(lambda ps: {"primitives": ps})


@PROPS
@given(
    st.lists(_mesh, max_size=4),
    st.integers(0, 5),
    st.integers(0, 5),
    st.integers(0, 5),
    st.randoms(use_true_random=False),
)
def test_signature_counts_lists_and_unions_attributes(meshes, n_mat, n_tex, n_img, rnd):
    doc = {
        "meshes": meshes,
        "materials": [{}] * n_mat,
        "textures": [{}] * n_tex,
        "images": [{}] * n_img,
    }
    sig = mesh_compress.structural_signature(build_glb(doc))
    names = {k for m in meshes for p in m["primitives"] for k in p["attributes"]}
    assert sig == {
        "meshes": len(meshes),
        "materials": n_mat,
        "textures": n_tex,
        "images": n_img,
        "attributes": tuple(sorted(names)),
    }
    shuffled = json.loads(json.dumps(doc))
    for m in shuffled["meshes"]:
        rnd.shuffle(m["primitives"])
    rnd.shuffle(shuffled["meshes"])
    assert mesh_compress.structural_signature(build_glb(shuffled)) == sig


_sig = st.fixed_dictionaries(
    {
        "meshes": st.integers(0, 3),
        "materials": st.integers(0, 3),
        "textures": st.integers(0, 3),
        "images": st.integers(0, 3),
        "attributes": st.lists(_attr_names, unique=True, max_size=3).map(
            lambda xs: tuple(sorted(xs))
        ),
    }
)


@PROPS
@given(_sig, _sig)
def test_diff_is_empty_exactly_when_equal_and_names_each_key_once_in_order(a, b):
    diff = mesh_compress.structural_diff(a, b)
    assert (diff == []) == (a == b)
    changed = sorted(k for k in a if a[k] != b[k])
    assert diff == [f"{k}: {a[k]!r} -> {b[k]!r}" for k in changed]
    assert len(mesh_compress.structural_diff(b, a)) == len(diff)
    assert mesh_compress.structural_diff(a, dict(a)) == []


# --------------------------------------------------------------------------- policy


@PROPS
@given(st.integers(-(10**12), 10**12), st.integers(-(10**12), 10**12))
def test_worth_keeping_is_the_ratio_floor(original, compressed):
    expected = compressed > 0 and original / compressed >= mesh_compress.MIN_USEFUL_RATIO
    assert mesh_compress.worth_keeping(original, compressed) is expected
    if expected:  # more source bytes for the same output never makes it less worth keeping
        assert mesh_compress.worth_keeping(original + 1, compressed)


@PROPS
@given(st.integers(0, 10**12), st.integers(0, 10**12), st.booleans())
def test_ratio_is_source_over_output_or_zero(source, output, kept):
    r = mesh_compress.CompressionResult(source, output, kept).ratio
    assert r == (source / output if output else 0.0)


# --------------------------------------------------------------------------- toolchain


@PROPS
@given(
    st.integers(0, 10**6),
    st.text(alphabet=string.digits + ".-+abc", max_size=10),
    st.booleans(),
    st.text(alphabet=" \t\r\n", max_size=3),
    st.text(alphabet=" \t\r\n", max_size=3),
)
def test_parse_node_major_reads_the_leading_major(major, rest, v, lead, trail):
    raw = f"{lead}{'v' if v else ''}{major}.{rest}{trail}"
    assert mesh_compress.parse_node_major(raw) == major


@PROPS
@given(st.text(alphabet=string.ascii_letters + string.punctuation + " ", max_size=20))
def test_parse_node_major_needs_digits_then_a_dot(raw):
    stripped = raw.strip()
    body = stripped[1:] if stripped.startswith("v") else stripped
    digits = len(body) - len(body.lstrip(string.digits))
    expected = int(body[:digits]) if digits and body[digits : digits + 1] == "." else None
    assert mesh_compress.parse_node_major(raw) == expected


@PROPS
@given(
    st.text(max_size=20).filter(lambda s: "\x00" not in s),
    st.sampled_from([".glb", ".GLB", ".Glb", ".gLb"]),
    st.sampled_from([".gltf", ".ply", ".glb.bak", ".obj", ".glbx", "glb_", ""]),
)
def test_is_candidate_is_a_case_insensitive_glb_suffix(stem, glb, other):
    assert mesh_compress.is_candidate(stem + glb) is True
    assert mesh_compress.is_candidate(stem + other) is (stem + other).lower().endswith(".glb")


@PROPS
@given(st.text(max_size=12), st.text(max_size=12), st.text(min_size=1, max_size=12))
def test_draco_command_passes_every_path_as_one_argument(node, entry, name):
    name = name.replace("/", "_").replace("\x00", "_")
    src, dst = Path("in") / name, Path("out") / name
    assert mesh_compress.draco_command(node, entry, src, dst) == [
        node,
        entry,
        "draco",
        str(src),
        str(dst),
    ]


# --------------------------------------------------------------------------- compress_glb


_changed = json.loads(json.dumps(_MINIMAL))
_changed["materials"] = []

_outcome = st.one_of(
    st.tuples(st.just("ok"), st.integers(0, 20_000)),
    st.tuples(st.just("changed"), st.integers(0, 20_000)),
    st.tuples(st.just("not_glb"), st.integers(0, 64)),
    st.tuples(st.just("exit1"), st.integers(0, 64)),
    st.tuples(st.just("exit0_nothing"), st.just(0)),
    st.tuples(st.just("timeout"), st.integers(0, 64)),
)


def _fake_tool(kind, size):
    def run(cmd, **kwargs):
        out = Path(cmd[-1])
        if kind == "ok":
            out.write_bytes(build_glb(_MINIMAL, b"\x00" * size))
        elif kind == "changed":
            out.write_bytes(build_glb(_changed, b"\x00" * size))
        elif kind in ("not_glb", "exit1", "timeout"):
            out.write_bytes(b"x" * size)
        if kind == "timeout":
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, 1 if kind == "exit1" else 0, "", "err")

    return run


@settings(PROPS, max_examples=120)
@given(st.integers(0, 20_000), _outcome, st.booleans())
def test_compress_glb_never_moves_the_source_and_leaves_dst_only_when_kept(pad, outcome, stale):
    kind, size = outcome
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "in.glb"
        src.write_bytes(build_glb(_MINIMAL, b"\x00" * pad))
        original = src.read_bytes()
        dst = Path(d) / "in.tmpdraco.glb"
        if stale:
            dst.write_bytes(build_glb(_MINIMAL))
        with mock.patch.object(mesh_compress.subprocess, "run", _fake_tool(kind, size)):
            try:
                res = mesh_compress.compress_glb(src, dst, node="n", cli_entry="c")
            except (ValueError, RuntimeError, subprocess.TimeoutExpired):
                res = None
        assert src.read_bytes() == original
        assert dst.exists() is bool(res and res.kept)
        if kind == "ok":
            assert res is not None
            assert res.source_bytes == len(original)
            assert res.kept is mesh_compress.worth_keeping(len(original), res.output_bytes)
        else:
            assert res is None
