"""Exact-value tests for `hero_points._parse_glb` (#195).

`_parse_glb` splits a GLB file into its glTF JSON and its BIN chunk: a 12-byte header
(magic, version, length), then each chunk as an 8-byte header (length, type) and its bytes.
Its only tests reached it through the public readers and asked for *some* "malformed GLB"
error, so the nightly left 24 of its 68 mutants alive: every message it gives, the two
length boundaries (a whole 20-byte header, an 8-byte BIN header with no data), the unsigned
reading of each chunk length and where the BIN chunk ends could change with no test failing.

Every file below is packed with `struct` from literal numbers, every result is compared
whole and every refusal compares its type and its whole message (`pytest.raises(match=)` is
a regex search, which a mangled message still passes), beside a file that parses.
"""

from __future__ import annotations

import json
import struct

import pytest

from app import hero_points as hp

_MAGIC = 0x46546C67  # "glTF"
_JSON = 0x4E4F534A  # "JSON"
_BIN = 0x004E4942  # "BIN\0"


def _file(js: bytes, binb: bytes, *, clen: int | None = None, blen: int | None = None) -> bytes:
    """Header, JSON chunk, BIN chunk, with either chunk's length field overridable."""
    return (
        struct.pack("<III", _MAGIC, 2, 28 + len(js) + len(binb))
        + struct.pack("<II", len(js) if clen is None else clen, _JSON)
        + js
        + struct.pack("<II", len(binb) if blen is None else blen, _BIN)
        + binb
    )


_DOC = b'{"asset": {"version": "2.0"}, "n": [1, 2]}  '  # 44 bytes: padded to a 4-byte multiple
_DATA = bytes(range(8))


def _assert_a_file_parses() -> None:
    """The positive control beside every refusal: a well-formed file splits exactly."""
    assert hp._parse_glb(_file(_DOC, _DATA)) == ({"asset": {"version": "2.0"}, "n": [1, 2]}, _DATA)


def _refusal(data: bytes) -> BaseException:
    with pytest.raises(ValueError) as refused:
        hp._parse_glb(data)
    return refused.value


# ------------------------------------------------------------------ what a parse returns


def test_the_bin_chunk_is_exactly_its_declared_length_with_anything_after_it_left_out():
    _assert_a_file_parses()
    # a third chunk after the BIN one (glTF lets a reader skip chunks it does not know)
    extra = struct.pack("<II", 4, 0x12345678) + b"\xff\xfe\xfd\xfc"
    assert hp._parse_glb(_file(_DOC, _DATA) + extra) == (
        {"asset": {"version": "2.0"}, "n": [1, 2]},
        _DATA,
    )


def test_a_bin_header_with_no_bytes_after_it_is_an_empty_bin_chunk():
    # The BIN header is the file's last eight bytes: exactly enough, and it declares nothing.
    data = _file(b"{}  ", b"")
    assert len(data) == 20 + 4 + 8
    assert hp._parse_glb(data) == ({}, b"")


@pytest.mark.parametrize("blen", [2**31, 0xFFFFFFFF])
def test_a_bin_length_is_unsigned_and_past_the_end_gives_the_bytes_that_are_there(blen):
    # Read as a signed int, these lengths are negative and the chunk would lose its tail.
    # Past the file's end, the chunk is what is there; `_accessor` checks every read
    # against that length, so a range the file lacks is still refused by name.
    assert hp._parse_glb(_file(_DOC, _DATA, blen=blen)) == (
        {"asset": {"version": "2.0"}, "n": [1, 2]},
        _DATA,
    )


# ------------------------------------------------------------------ refusals, by message


def test_a_file_shorter_than_its_20_byte_header_is_malformed_and_20_bytes_is_not():
    _assert_a_file_parses()
    header = struct.pack("<III", _MAGIC, 2, 20) + struct.pack("<II", 0, _JSON)
    assert len(header) == 20
    for short in (b"", header[:1], header[:12], header[:19]):
        refused = _refusal(short)
        assert type(refused) is hp.MalformedGLB
        assert str(refused) == "malformed GLB: shorter than a GLB header"
    # Twenty bytes are a whole header. What fails then is the JSON chunk it declares, which
    # is empty: that is an error from the JSON decoder, not a short header.
    refused = _refusal(header)
    assert type(refused) is json.JSONDecodeError
    assert refused.msg == "Expecting value"


@pytest.mark.parametrize("magic", [0, 0x46546C66, 0x676C5446, 0xFFFFFFFF])
def test_a_file_without_the_gltf_magic_is_not_a_glb(magic):
    _assert_a_file_parses()
    data = struct.pack("<I", magic) + _file(_DOC, _DATA)[4:]
    refused = _refusal(data)
    assert type(refused) is ValueError  # not a GLB at all, which is not a malformed one
    assert str(refused) == "not a GLB file"


@pytest.mark.parametrize("doc", [b"[]  ", b"7   ", b'"x" ', b"null", b"true"])
def test_a_json_chunk_that_is_not_an_object_is_malformed(doc):
    _assert_a_file_parses()
    refused = _refusal(_file(doc, _DATA))
    assert type(refused) is hp.MalformedGLB
    assert str(refused) == "malformed GLB: glTF JSON chunk is not an object"


@pytest.mark.parametrize("tail", [b"", b"\x00", b"\x00" * 4, b"\x08\x00\x00\x00BIN"])
def test_a_file_that_ends_before_its_8_byte_bin_header_is_malformed(tail):
    _assert_a_file_parses()
    data = _file(_DOC, b"")[:-8] + tail  # the JSON chunk, then 0 to 7 bytes
    assert len(data) - (20 + len(_DOC)) == len(tail) < 8
    refused = _refusal(data)
    assert type(refused) is hp.MalformedGLB
    assert str(refused) == "malformed GLB: no BIN chunk header"


def test_a_json_length_is_unsigned_so_one_past_the_end_leaves_no_bin_header():
    _assert_a_file_parses()
    # 0xFFFFFFFF as an unsigned length runs past the end, so the JSON is everything after
    # the header ({}) and nothing is left for a BIN header. Read as a signed -1 it would
    # make the JSON chunk empty instead, and that fails in the JSON decoder.
    data = struct.pack("<III", _MAGIC, 2, 0) + struct.pack("<II", 0xFFFFFFFF, _JSON) + b"{}"
    refused = _refusal(data)
    assert type(refused) is hp.MalformedGLB
    assert str(refused) == "malformed GLB: no BIN chunk header"
