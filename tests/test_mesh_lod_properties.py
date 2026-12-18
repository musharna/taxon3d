"""Hypothesis properties of `app.mesh_lod`: the invariants its docstrings promise, over inputs
nobody wrote down by hand.

* naming — `lod_path` is idempotent, leaves non-GLB paths alone, and never names a candidate;
  `is_lod_candidate` is exactly "a .glb, not already an LOD, at or over the byte floor";
* the value gate — `worth_keeping` is exactly "positive LOD size and ratio >= 1.5", and agrees
  with `LodResult.ratio`;
* `triangle_count` equals a reference count written from the glTF spec's rules for the cases it
  claims (TRIANGLES only, indices else POSITION, a reference names an accessor only as an
  in-range non-negative int), whatever order the primitives come in;
* `check_lod` refuses a collapse exactly at the documented floor, accepts any GLB as its own
  LOD, and answers an arbitrary `after` only with its own two refusals — never a bare
  ValueError or TypeError the export would not catch;
* `generate_lod` leaves a file at `dst` exactly when it returns a kept result, whatever the
  toolchain wrote and however it exited.

Derandomized, bounded and with no example database, like `tests/test_property_fuzz.py`. No
subprocess, Node or network: `subprocess.run` is an in-process stand-in.
"""

from __future__ import annotations

import json
import struct
import subprocess
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import mesh_lod


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(300)
SLOW = _settings(80)


def _container(raw: bytes) -> bytes:
    raw += b" " * (-len(raw) % 4)
    body = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def _glb(doc) -> bytes:
    return _container(json.dumps(doc).encode())


def _tri_glb(tris: int, pad: int = 0) -> bytes:
    doc = {
        "asset": {"version": "2.0"},
        "accessors": [{"count": tris * 3}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 0}]}],
        "materials": [{}],
    }
    raw = json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    body = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    if pad:
        body += struct.pack("<II", pad, 0x004E4942) + b"\0" * pad
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


# --------------------------------------------------------------------------- naming

_stem = st.text(min_size=0, max_size=30)  # any unicode, including separators and dots
_ext = st.sampled_from(
    [".glb", ".GLB", ".Glb", ".lod.glb", ".LOD.GLB", ".ply", ".nii.gz", ".gltf", ".glbx", ""]
)
_path = st.builds(lambda s, e: s + e, _stem, _ext)


@FAST
@given(_path)
def test_lod_path_is_idempotent_and_only_renames_glb(p):
    once = mesh_lod.lod_path(p)
    assert mesh_lod.lod_path(once) == once
    if not p.lower().endswith(".glb"):
        assert once == p
        assert not mesh_lod.is_lod_path(once)
    elif p.lower().endswith(".lod.glb"):
        assert once == p  # already an LOD: left exactly as written, in any case
    else:
        # Only the extension changes, so the LOD sits beside its source.
        assert once == p[:-4] + ".lod.glb"
        assert mesh_lod.is_lod_path(once)


@FAST
@given(_path, st.integers(-(2**40), 2**40))
def test_is_lod_candidate_is_exactly_its_three_conditions(p, size):
    expected = (
        p.lower().endswith(".glb")
        and not p.lower().endswith(".lod.glb")
        and size >= mesh_lod.LOD_MIN_SOURCE_BYTES
    )
    assert mesh_lod.is_lod_candidate(p, size) is expected
    # Whatever lod_path makes of a path is never a candidate for an LOD of its own.
    assert mesh_lod.is_lod_candidate(mesh_lod.lod_path(p), size) is False


@FAST
@given(_path, st.integers(0, 2**40), st.integers(0, 2**40))
def test_candidacy_is_monotone_in_size(p, a, b):
    lo, hi = sorted((a, b))
    if mesh_lod.is_lod_candidate(p, lo):
        assert mesh_lod.is_lod_candidate(p, hi)


# --------------------------------------------------------------------------- the value gate

_bytes = st.integers(-(2**40), 2**40)


@FAST
@given(_bytes, _bytes)
def test_worth_keeping_is_exactly_a_positive_lod_at_least_1_5x_smaller(src, lod):
    expected = lod > 0 and src / lod >= mesh_lod.LOD_MIN_USEFUL_RATIO
    assert mesh_lod.worth_keeping(src, lod) is expected
    res = mesh_lod.LodResult(src, lod, 0, 0, kept=expected)
    assert res.ratio == (src / lod if lod else 0.0)
    if lod > 0:
        assert expected is (res.ratio >= mesh_lod.LOD_MIN_USEFUL_RATIO)


@FAST
@given(st.integers(0, 2**40), st.integers(1, 2**40), st.integers(1, 2**40))
def test_a_smaller_lod_is_never_worth_less(src, a, b):
    small, big = sorted((a, b))
    if mesh_lod.worth_keeping(src, big):
        assert mesh_lod.worth_keeping(src, small)


# --------------------------------------------------------------------------- triangle_count

_ref = st.one_of(
    st.none(),  # absent
    st.integers(-3, 6),  # in range, past the end, negative
    st.sampled_from([True, False, 1.0, "0", [0]]),  # names nothing
)
_mode = st.one_of(st.none(), st.integers(0, 6))  # None: the key is absent


@st.composite
def _document(draw):
    counts = draw(st.lists(st.integers(0, 10_000), max_size=5))
    meshes = []
    for _ in range(draw(st.integers(0, 3))):
        prims = []
        for _ in range(draw(st.integers(0, 4))):
            prim: dict = {"attributes": {}}
            pos, idx, mode = draw(_ref), draw(_ref), draw(_mode)
            if pos is not None:
                prim["attributes"]["POSITION"] = pos
            if idx is not None:
                prim["indices"] = idx
            if mode is not None:
                prim["mode"] = mode
            prims.append(prim)
        meshes.append({"primitives": prims})
    return {"accessors": [{"count": c} for c in counts], "meshes": meshes}


def _names(ref, n: int) -> bool:
    return type(ref) is int and 0 <= ref < n


def _reference_count(doc: dict) -> int:
    n = len(doc["accessors"])
    total = 0
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            for ref in (prim.get("indices"), prim["attributes"].get("POSITION")):
                if _names(ref, n):
                    total += doc["accessors"][ref]["count"] // 3
                    break
    return total


@FAST
@given(_document())
def test_triangle_count_matches_the_spec_rules_in_any_order(doc):
    count = mesh_lod.triangle_count(_glb(doc))
    assert count == _reference_count(doc)
    assert count >= 0 and type(count) is int
    for mesh in doc["meshes"]:
        mesh["primitives"].reverse()
    doc["meshes"].reverse()
    assert mesh_lod.triangle_count(_glb(doc)) == count


# --------------------------------------------------------------------------- check_lod


@FAST
@given(st.integers(0, 5_000_000), st.integers(0, 5_000_000))
def test_check_lod_refuses_a_collapse_exactly_at_the_floor(src, lod):
    floor = int(src * mesh_lod.LOD_MIN_TRIANGLE_FRACTION)
    collapsed = src >= mesh_lod.LOD_TRIANGLE_FLOOR_EXEMPT_BELOW and lod < floor
    if collapsed:
        with pytest.raises(mesh_lod.LodCollapsed):
            mesh_lod.check_lod(_tri_glb(src), _tri_glb(lod))
    else:
        assert mesh_lod.check_lod(_tri_glb(src), _tri_glb(lod)) is None


@FAST
@given(_document())
def test_any_readable_glb_is_an_acceptable_lod_of_itself(doc):
    glb = _glb(doc)
    assert mesh_lod.check_lod(glb, glb) is None


_json = st.recursive(
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(-3, 70),
        st.floats(allow_nan=False, allow_infinity=False),
        st.text(max_size=8),
    ),
    lambda inner: st.one_of(
        st.lists(inner, max_size=4),
        st.dictionaries(
            st.sampled_from(
                [
                    "meshes",
                    "primitives",
                    "attributes",
                    "accessors",
                    "indices",
                    "POSITION",
                    "count",
                    "mode",
                    "materials",
                    "textures",
                    "images",
                    "x",
                ]
            ),
            inner,
            max_size=5,
        ),
    ),
    max_leaves=25,
)

_REFUSALS = (mesh_lod.LodChangedTheModel, mesh_lod.LodCollapsed)


@FAST
@given(_json)
def test_an_arbitrary_lod_document_is_accepted_or_refused_never_a_crash(doc):
    try:
        mesh_lod.check_lod(_tri_glb(2_000), _glb(doc))
    except _REFUSALS:
        pass


@FAST
@given(st.binary(max_size=64))
def test_arbitrary_lod_bytes_are_accepted_or_refused_never_a_crash(junk):
    for after in (junk, _container(junk)):
        try:
            mesh_lod.check_lod(_tri_glb(2_000), after)
        except _REFUSALS:
            pass


# --------------------------------------------------------------------------- generate_lod

_draco_output = st.one_of(
    st.none(),  # draco wrote nothing
    st.binary(max_size=40),
    st.builds(_tri_glb, st.integers(0, 20_000), st.integers(0, 40_000)),
)


@SLOW
@given(_draco_output, st.sampled_from([0, 1, 137]), st.booleans())
def test_dst_exists_exactly_when_a_kept_result_is_returned(final, exit_code, stale):
    src_bytes = _tri_glb(10_000, pad=8_000)

    def run(cmd, **kwargs):
        verb, src, out = cmd[2], Path(cmd[3]), Path(cmd[4])
        if verb != "draco":
            out.write_bytes(src.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if final is not None:
            out.write_bytes(final)
        return subprocess.CompletedProcess(cmd, exit_code, stdout="", stderr="")

    real = subprocess.run
    subprocess.run = run
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "m.glb", Path(tmp) / "m.lod.glb"
            src.write_bytes(src_bytes)
            if stale:
                dst.write_bytes(_tri_glb(3_000, pad=10))
            try:
                res = mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")
            except (*_REFUSALS, RuntimeError):
                assert not dst.exists()
                assert src.read_bytes() == src_bytes
                return
            assert final is not None and exit_code == 0
            assert dst.exists() is res.kept
            if res.kept:
                assert dst.read_bytes() == final
                assert res.lod_bytes == len(final)
            assert src.read_bytes() == src_bytes
    finally:
        subprocess.run = real
