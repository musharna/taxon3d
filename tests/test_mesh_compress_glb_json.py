"""Exact values for `mesh_compress.glb_json`, the reader every structural check starts from.

The nightly (#195) left 12 of its mutants alive: the two tests read one key of a parsed chunk and
checked that plain text is refused, so the 20-byte floor, which four bytes are the magic, the
byte order and offsets of the chunk header, the slice of the JSON chunk and both refusal messages
could all change unseen. Each test here builds the container byte by byte and compares the whole
parsed document, or the whole refusal message beside a container that parses.
"""

from __future__ import annotations

import json
import struct

import pytest

from app import mesh_compress


def _glb(json_bytes: bytes, *, chunk_type: int = 0x4E4F534A, magic: bytes = b"glTF") -> bytes:
    """Header + one chunk, with a BIN chunk after it so a slice past the JSON reads garbage."""
    header_len = 12 + 8 + len(json_bytes) + 8 + 4
    return (
        magic
        + struct.pack("<II", 2, header_len)
        + struct.pack("<II", len(json_bytes), chunk_type)
        + json_bytes
        + struct.pack("<II", 4, 0x004E4942)
        + b"\x01\x02\x03\x04"
    )


def test_returns_the_whole_json_chunk_and_nothing_after_it():
    doc = {"asset": {"version": "2.0"}, "meshes": [{"name": "m"}]}
    raw = json.dumps(doc).encode()
    assert mesh_compress.glb_json(_glb(raw)) == doc


def test_reads_the_length_little_endian_and_the_chunk_from_byte_20():
    # A 258-byte chunk: little-endian 0x0102 is not big-endian 0x02010000, and a slice
    # starting at 21 (or ending one short) leaves invalid JSON.
    doc = {"k": "x" * 249}
    raw = json.dumps(doc).encode()
    assert len(raw) == 258
    assert mesh_compress.glb_json(_glb(raw)) == doc


def test_a_twenty_byte_header_is_long_enough_to_read():
    """Exactly 20 bytes passes the size check; its empty chunk is then not JSON."""
    data = _glb(b"")[:20]
    assert len(data) == 20
    with pytest.raises(json.JSONDecodeError):
        mesh_compress.glb_json(data)
    # The same header with a two-byte JSON body reads.
    assert mesh_compress.glb_json(_glb(b"{}")) == {}


def test_nineteen_bytes_is_not_a_glb():
    data = _glb(b"{}")[:19]
    with pytest.raises(mesh_compress.NotAGlb) as e:
        mesh_compress.glb_json(data)
    assert str(e.value) == "not a binary glTF container"
    assert mesh_compress.glb_json(_glb(b"{}")) == {}


@pytest.mark.parametrize("magic", [b"gltf", b"glTX", b"XlTF", b"GLTF"])
def test_a_wrong_magic_is_not_a_glb(magic):
    with pytest.raises(mesh_compress.NotAGlb) as e:
        mesh_compress.glb_json(_glb(b"{}", magic=magic))
    assert str(e.value) == "not a binary glTF container"
    assert mesh_compress.glb_json(_glb(b"{}", magic=b"glTF")) == {}


def test_only_the_first_four_bytes_are_the_magic():
    """A fifth byte that is not 'g' or ' ' must not matter: it is the version field."""
    data = _glb(b'{"a": 1}')
    assert data[4:5] == b"\x02"
    assert mesh_compress.glb_json(data) == {"a": 1}


def test_a_first_chunk_that_is_not_json_is_refused_by_name():
    with pytest.raises(mesh_compress.NotAGlb) as e:
        mesh_compress.glb_json(_glb(b"{}", chunk_type=0x004E4942))
    assert str(e.value) == "first GLB chunk is not JSON"
    assert mesh_compress.glb_json(_glb(b"{}", chunk_type=0x4E4F534A)) == {}


def test_the_chunk_length_is_unsigned():
    """glTF's chunk length is a uint32. Read signed, 0x80000000 and up wraps negative and the
    slice `data[20:20 + length]` reads nothing; read as the spec says, it reads to the end of
    the data, which here is exactly the JSON."""
    raw = b'{"a": [1, 2]}'
    data = b"glTF" + struct.pack("<II", 2, 20 + len(raw))
    data += struct.pack("<II", 0x80000000 + len(raw), 0x4E4F534A) + raw
    assert mesh_compress.glb_json(data) == {"a": [1, 2]}
