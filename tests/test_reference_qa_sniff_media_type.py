"""`reference_qa._sniff_media_type`, pinned per format (nightly mutation survivors, #195).

The one test of this function sniffed a JPEG, a PNG and a WebP, so the nightly left 15 of its
35 mutants alive: the whole GIF branch (both signatures, its slice and its return value), a
RIFF file that is NOT WebP, and the exact default. A wrong `media_type` is a 400 from the API
on every gallery photo of that format, which is the recurring bug the function exists for.

Two mutants of it are equivalent and stay alive: `data[:4] == b"\\xff\\xd8\\xff"` and
`data[:3] == b"XX\\xff\\xd8\\xffXX"` each make the JPEG test always false, and the bytes it was
looking for then match no later signature and fall through to the default, which is the same
"image/jpeg".
"""

from __future__ import annotations

import pytest

from app.reference_qa import _sniff_media_type


@pytest.mark.parametrize(
    "data, media_type",
    [
        (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "image/png"),
        (b"\xff\xd8\xff\xe0\x00\x10JFIF\x00", "image/jpeg"),
        (b"RIFF\x24\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b"GIF87a\x01\x00\x01\x00", "image/gif"),
        (b"GIF89a\x01\x00\x01\x00", "image/gif"),
    ],
)
def test_each_signature_is_its_media_type(data, media_type):
    assert _sniff_media_type(data) == media_type


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"BM6\x00\x00\x00\x00\x00",  # a BMP: no signature this knows
        b"\x89PNG\r\n\x1a",  # a PNG signature one byte short
        b"RIFF\x24\x00\x00\x00WAVEfmt ",  # RIFF, but a WAV, not a WebP
        b"XXXX\x24\x00\x00\x00WEBPVP8 ",  # WEBP at offset 8 without the RIFF header
        b"GIF88a\x01\x00",  # no such GIF version
        b"gif89a\x01\x00",  # the signature is upper case
    ],
)
def test_anything_else_is_declared_jpeg(data):
    """The default: reference photos are overwhelmingly JPEG."""
    assert _sniff_media_type(data) == "image/jpeg"
    # positive control: the same call tells a real GIF apart
    assert _sniff_media_type(b"GIF89a" + data) == "image/gif"
