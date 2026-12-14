"""`texture_audit._glb_json`, pinned to exact values (nightly mutation survivors, #195).

The detector's tests build GLBs that END at the JSON chunk, so a slice that read one byte past
the chunk still parsed; real GLBs carry a BIN chunk right after it. The refusal's message and
the width of the length field were never read either.
"""

from __future__ import annotations

import json
import struct

import pytest

from app.texture_audit import _glb_json

_DOC = {"asset": {"version": "2.0"}, "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}


def _payload(doc: dict) -> bytes:
    raw = json.dumps(doc).encode("utf-8")
    return raw + b" " * ((4 - len(raw) % 4) % 4)


def _glb(doc: dict, *, bin_chunk: bytes = b"", json_len: int | None = None) -> bytes:
    payload = _payload(doc)
    body = struct.pack("<II", len(payload) if json_len is None else json_len, 0x4E4F534A)
    body += payload
    if bin_chunk:
        body += struct.pack("<II", len(bin_chunk), 0x004E4942) + bin_chunk  # "BIN\0"
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def test_the_json_chunk_is_read_up_to_its_length_and_not_into_the_bin_chunk():
    """The byte after the JSON chunk is the BIN chunk's length; reading it fails the parse."""
    data = _glb(_DOC, bin_chunk=b"\x07" * 12)
    assert _glb_json(data) == _DOC


def test_the_chunk_length_is_the_unsigned_32_bit_field_the_glb_header_defines():
    """A length with the top bit set is a large uint32, not a negative number: the slice then
    runs to the end of the data. Read signed, it would be empty and the parse would fail."""
    data = _glb(_DOC, json_len=0x8000_0000)
    assert _glb_json(data) == _DOC


def test_bytes_without_the_magic_are_refused_by_name_and_a_glb_is_not():
    with pytest.raises(ValueError, match=r"\Anot a GLB\Z"):
        _glb_json(b"GLTF" + _glb(_DOC)[4:])
    assert _glb_json(_glb(_DOC)) == _DOC
