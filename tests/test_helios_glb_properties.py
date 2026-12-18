"""Hypothesis properties for scripts/helios_glb.force_mask_alpha.

The invariants the module documents: the output is a well-formed glTF 2.0 GLB whose header
length is its byte length; every chunk after JSON is copied byte for byte; every material with a
base-color texture becomes MASK/doubleSided at the given cutoff and every other material, and
every other top-level key, is untouched; patching twice is patching once; and anything that is
not a whole GLB, or a cutoff glTF cannot hold, is a ValueError rather than another exception or
a file. Derandomized, no example database, no Blender (same settings as test_property_fuzz.py).
"""

from __future__ import annotations

import json
import math
import struct

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scripts.helios_glb import force_mask_alpha


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(300)
SLOW = _settings(100)

_JSON = 0x4E4F534A
_BIN = 0x004E4942

_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-(2**31), 2**31),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=12),
)
_json = st.recursive(
    _scalars,
    lambda kids: st.one_of(
        st.lists(kids, max_size=4), st.dictionaries(st.text(max_size=8), kids, max_size=4)
    ),
    max_leaves=12,
)
_extra = st.dictionaries(
    st.text(max_size=8).filter(lambda k: k not in {"pbrMetallicRoughness", "alphaMode"}),
    _json,
    max_size=3,
)


@st.composite
def _material(draw):
    m = draw(_extra)
    pbr = draw(st.dictionaries(st.sampled_from(["baseColorFactor", "metallicFactor"]), _json))
    if draw(st.booleans()):
        pbr["baseColorTexture"] = {"index": draw(st.integers(0, 8))}
    if pbr or draw(st.booleans()):
        m["pbrMetallicRoughness"] = pbr
    return m


@st.composite
def _document(draw):
    doc = {"asset": {"version": "2.0"}}
    doc.update(draw(st.dictionaries(st.sampled_from(["nodes", "extras", "scene"]), _json)))
    doc["materials"] = draw(st.lists(_material(), max_size=6))
    return doc


def _pack(doc: dict, chunks: list[bytes]) -> bytes:
    raw = json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    body = struct.pack("<II", len(raw), _JSON) + raw
    for i, payload in enumerate(chunks):
        payload += b"\x00" * (-len(payload) % 4)
        body += struct.pack("<II", len(payload), _BIN if i == 0 else 0x12345678) + payload
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def _split(glb: bytes) -> tuple[dict, bytes]:
    magic, ver, length = struct.unpack("<III", glb[:12])
    assert (magic, ver, length) == (0x46546C67, 2, len(glb))
    clen, ctype = struct.unpack("<II", glb[12:20])
    assert ctype == _JSON and clen % 4 == 0
    return json.loads(glb[20 : 20 + clen]), glb[20 + clen :]


def _textured(m: dict) -> bool:
    return m.get("pbrMetallicRoughness", {}).get("baseColorTexture") is not None


_cutoffs = st.floats(min_value=0, max_value=1e6, allow_nan=False, allow_infinity=False)
_chunks = st.lists(st.binary(max_size=64), max_size=3)


@FAST
@given(_document(), _chunks, _cutoffs)
def test_patch_preserves_container_and_untextured_content(doc, chunks, cutoff):
    glb = _pack(doc, chunks)
    out = force_mask_alpha(glb, cutoff=cutoff)
    js, rest = _split(out)
    assert rest == _split(glb)[1]  # every chunk after JSON copied verbatim
    assert {k: v for k, v in js.items() if k != "materials"} == {
        k: v for k, v in doc.items() if k != "materials"
    }
    assert len(js["materials"]) == len(doc["materials"])
    for before, after in zip(doc["materials"], js["materials"]):
        if _textured(before):
            assert after["alphaMode"] == "MASK"
            assert after["alphaCutoff"] == cutoff
            assert after["doubleSided"] is True
            assert {k: v for k, v in after.items() if k not in {"alphaCutoff", "doubleSided"}} == {
                **{k: v for k, v in before.items() if k not in {"alphaCutoff", "doubleSided"}},
                "alphaMode": "MASK",
            }
        else:
            assert after == before


@FAST
@given(_document(), _chunks, _cutoffs)
def test_patch_is_idempotent(doc, chunks, cutoff):
    once = force_mask_alpha(_pack(doc, chunks), cutoff=cutoff)
    assert force_mask_alpha(once, cutoff=cutoff) == once


@FAST
@given(st.binary(max_size=200))
def test_arbitrary_bytes_are_a_glb_or_a_value_error(data):
    try:
        force_mask_alpha(data)
    except ValueError:
        pass


@FAST
@given(_json)
def test_arbitrary_json_document_is_patched_or_a_value_error(js):
    raw = json.dumps(js).encode()
    raw += b" " * (-len(raw) % 4)
    body = struct.pack("<II", len(raw), _JSON) + raw
    glb = struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body
    try:
        out = force_mask_alpha(glb)
    except ValueError:
        return
    _split(out)


@SLOW
@given(_document(), _chunks, st.data())
def test_any_truncation_or_extension_is_a_value_error(doc, chunks, data):
    glb = _pack(doc, chunks)
    cut = data.draw(st.integers(0, len(glb) - 1))
    try:
        force_mask_alpha(glb[:cut])
    except ValueError:
        pass
    else:  # pragma: no cover - the property failing
        raise AssertionError(f"truncated to {cut}/{len(glb)} bytes and accepted")
    tail = data.draw(st.binary(min_size=1, max_size=16))
    try:
        force_mask_alpha(glb + tail)
    except ValueError:
        pass
    else:  # pragma: no cover - the property failing
        raise AssertionError("trailing bytes past the declared length accepted")


@FAST
@given(st.one_of(st.floats(), st.integers(-(10**6), 10**6), st.booleans()))
def test_cutoff_accepted_iff_finite_non_negative_number(cutoff):
    glb = _pack({"materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]}, [])
    valid = not isinstance(cutoff, bool) and math.isfinite(cutoff) and cutoff >= 0
    try:
        out = force_mask_alpha(glb, cutoff=cutoff)
    except ValueError:
        assert not valid
        return
    assert valid
    assert _split(out)[0]["materials"][0]["alphaCutoff"] == cutoff
