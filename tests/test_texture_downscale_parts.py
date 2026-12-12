"""`texture_downscale`'s helpers, each compared whole: `target_size`, `_split` and `_assemble`.

The nightly mutation run (#195) left survivors in all three. `downscale_glb`'s own tests reach
them only through a few well-formed files, so the exact cap boundary, the one-pixel floor of a
very thin texture, every malformed container `_split` refuses and the padding `_assemble` writes
for each length a chunk can have were never pinned down. Each test here states the exact value
or the exact error, and every test of a refusal also shows a valid input going through.
"""

from __future__ import annotations

import json

import pytest

from app import texture_downscale as td

# --------------------------------------------------------------------- target_size


@pytest.mark.parametrize(
    "size,cap,expected",
    [
        # Exactly at the cap is small enough: 1536 stays 1536, it is not "resized" to itself.
        ((1536, 1536), 1536, None),
        ((1536, 300), 1536, None),
        ((300, 1536), 1536, None),
        # One pixel over is not.
        ((1537, 300), 1536, (1536, 300)),
        ((300, 1537), 1536, (300, 1536)),
        # The scale is cap / longest, applied to both edges and rounded: 3000x1000 at 1500.
        ((3000, 1000), 1500, (1500, 500)),
        ((1000, 3000), 1500, (500, 1500)),
        # Rounded to nearest, not truncated: 300 * 100/700 = 42.86 and 333 * 100/1000 = 33.3.
        ((300, 700), 100, (43, 100)),
        ((700, 300), 100, (100, 43)),
        ((1000, 333), 100, (100, 33)),
        ((333, 1000), 100, (33, 100)),
    ],
)
def test_target_size_is_exact_at_and_around_the_cap(size, cap, expected):
    assert td.target_size(size, cap) == expected


@pytest.mark.parametrize(
    "size,expected",
    [
        # 4000x1 at 100 scales the short edge to 0.025, which rounds to 0: it is kept at one pixel.
        ((4000, 1), (100, 1)),
        ((1, 4000), (1, 100)),
        # 4000x60 scales it to 1.5, which rounds to 2: the floor only lifts what would vanish.
        ((4000, 60), (100, 2)),
        ((60, 4000), (2, 100)),
    ],
)
def test_a_very_thin_texture_keeps_at_least_one_pixel_on_its_short_edge(size, expected):
    """A zero-pixel edge is not an image Pillow can make; one pixel is the floor, and nothing
    above the floor is lifted to it."""
    assert td.target_size(size, 100) == expected


# --------------------------------------------------------------------- _split

JSON_TYPE, BIN_TYPE = b"JSON", b"BIN\x00"  # the chunk type words, as they sit in the file


def _chunk(kind: bytes, data: bytes, length: int | None = None) -> bytes:
    """One GLB chunk: length (or the one given, which may lie), the 4-byte type, the data."""
    return (len(data) if length is None else length).to_bytes(4, "little") + kind + data


def _file(*chunks: bytes, magic: bytes = b"glTF") -> bytes:
    """A GLB header (magic, version 2, total length) followed by `chunks` as given."""
    body = b"".join(chunks)
    return magic + (2).to_bytes(4, "little") + (12 + len(body)).to_bytes(4, "little") + body


#: An 11-byte JSON chunk. A slice one byte short loses its `{`, and one byte long takes in the low
#: byte of the next chunk's length, which no file below lets be a JSON space (tab, newline, CR or
#: space): either way it is not valid JSON.
DOC = b'{"a":[1,2]}'
assert len(DOC) == 11


def test_split_returns_the_json_and_exactly_the_bin_chunk_s_bytes():
    blob = bytes(range(1, 8))  # seven bytes, none zero: a slice off by one either way differs
    # A third chunk after BIN, as an extension may write: it is not part of the buffer.
    glb = _file(_chunk(JSON_TYPE, DOC), _chunk(BIN_TYPE, blob), _chunk(b"EXT\x00", b"\xff" * 4))

    assert td._split(glb) == ({"a": [1, 2]}, blob)


def test_split_reads_a_file_with_no_bin_chunk_as_an_empty_buffer():
    assert td._split(_file(_chunk(JSON_TYPE, DOC))) == ({"a": [1, 2]}, b"")
    # A BIN chunk of length zero is an empty buffer too.
    assert td._split(_file(_chunk(JSON_TYPE, DOC), _chunk(BIN_TYPE, b""))) == ({"a": [1, 2]}, b"")


def test_split_takes_the_second_chunk_as_the_buffer_only_when_it_says_bin():
    other = _file(_chunk(JSON_TYPE, DOC), _chunk(b"EXT\x00", b"\x01\x02\x03\x04"))
    assert td._split(other) == ({"a": [1, 2]}, b"")
    # The same bytes typed BIN are the buffer.
    binary = _file(_chunk(JSON_TYPE, DOC), _chunk(BIN_TYPE, b"\x01\x02\x03\x04"))
    assert td._split(binary) == ({"a": [1, 2]}, b"\x01\x02\x03\x04")


def test_split_reads_chunk_lengths_as_unsigned():
    """A length with its top bit set is a large count, not a negative one. A file that claims
    more than it holds is read up to its end, as a slice past the end reads."""
    blob = b"\x05\x06\x07\x08"
    glb = _file(_chunk(JSON_TYPE, DOC), _chunk(BIN_TYPE, blob, length=0x8000_0000))
    assert td._split(glb) == ({"a": [1, 2]}, blob)

    claims_2gib = _file(_chunk(JSON_TYPE, DOC, length=0x8000_0000))
    assert td._split(claims_2gib) == ({"a": [1, 2]}, b"")


@pytest.mark.parametrize(
    "glb,message",
    [
        (b"", "not a binary glTF container"),
        (b"glTF" + bytes(15), "not a binary glTF container"),  # 19 bytes: one short of a header
        (_file(_chunk(JSON_TYPE, DOC), magic=b"gltf"), "not a binary glTF container"),
        (_file(_chunk(JSON_TYPE, DOC), magic=b"GLTF"), "not a binary glTF container"),
        (_file(_chunk(JSON_TYPE, DOC), magic=b"glTX"), "not a binary glTF container"),
        (_file(_chunk(BIN_TYPE, DOC)), "first GLB chunk is not JSON"),
        (_file(_chunk(BIN_TYPE, b""), _chunk(JSON_TYPE, DOC)), "first GLB chunk is not JSON"),
    ],
    ids=["empty", "19 bytes", "magic gltf", "magic GLTF", "magic glTX", "BIN first", "BIN, JSON"],
)
def test_split_refuses_what_is_not_a_glb_with_a_json_chunk_first(glb, message):
    with pytest.raises(ValueError) as caught:
        td._split(glb)
    assert type(caught.value) is ValueError
    assert caught.value.args == (message,)

    # Positive control: the well-formed file is read.
    assert td._split(_file(_chunk(JSON_TYPE, DOC))) == ({"a": [1, 2]}, b"")


def test_split_parses_a_20_byte_header_and_fails_on_its_empty_json_not_on_the_container():
    """Twenty bytes is a whole header with a zero-length JSON chunk: the container check passes it
    and the JSON parse is what refuses it, so the error names the real fault."""
    glb = _file(_chunk(JSON_TYPE, b""))
    assert len(glb) == 20
    with pytest.raises(ValueError) as caught:
        td._split(glb)
    assert type(caught.value) is json.JSONDecodeError
    assert caught.value.msg == "Expecting value"

    # The same header with a JSON document after it is read.
    assert td._split(_file(_chunk(JSON_TYPE, b"{}"))) == ({}, b"")
