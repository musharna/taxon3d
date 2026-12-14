"""`input_grade._media_type`, pinned per format (nightly mutation survivors, #195).

`grade_with_vlm` declares the photo's format to the API from this sniff, and a declared type that
does not match the bytes is a 400 on that photo (the live BadRequestError the function was
written for). Its one test sniffed a JPEG and a PNG, so the nightly left 26 of its mutants alive:
the whole GIF and WebP branches, a RIFF file that is not a WebP, and the exact default.

The mutants of the JPEG test's own condition that make it always false (a longer or shorter
slice, a mangled signature) are equivalent and stay alive: JPEG bytes then match no later
signature and fall through to the default, which is the same "image/jpeg".
"""

from __future__ import annotations

import pytest

from app.input_grade import _media_type


@pytest.mark.parametrize(
    "data, media_type",
    [
        (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "image/png"),
        (b"\xff\xd8\xff\xe0\x00\x10JFIF\x00", "image/jpeg"),
        (b"RIFF\x24\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b"GIF87a\x04\x00\x04\x00", "image/gif"),
        (b"GIF89a\x04\x00\x04\x00", "image/gif"),
        # each signature alone, with nothing after it, is enough
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"RIFF\x00\x00\x00\x00WEBP", "image/webp"),
        (b"GIF89a", "image/gif"),
    ],
)
def test_each_signature_is_its_media_type(data, media_type):
    assert _media_type(data) == media_type


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"BM6\x00\x00\x00\x00\x00",  # a BMP: no signature this knows
        b"\x89PNG\r\n\x1a",  # a PNG signature one byte short
        b"\x89PNG\r\n\x1a\x0b",  # a PNG signature with its last byte wrong
        b"RIFF\x24\x00\x00\x00WAVEfmt ",  # RIFF, but a WAV, not a WebP
        b"XXXX\x24\x00\x00\x00WEBPVP8 ",  # WEBP at offset 8 without the RIFF header
        b"RIFF\x24\x00\x00\x00\x00WEBPVP8",  # WEBP one byte past its offset
        b"RIFF\x24\x00\x00WEBPVP8 ",  # WEBP one byte before its offset
        b"RIFF\x24\x00\x00\x00WEB",  # WebP's tag cut short
        b"GIF88a\x04\x00",  # no such GIF version
        b"gif89a\x04\x00",  # the signature is upper case
        b"GIF89",  # a GIF signature one byte short
    ],
)
def test_anything_else_is_declared_jpeg(data):
    """The default: reference photos are overwhelmingly JPEG."""
    assert _media_type(data) == "image/jpeg"
    # positive control: the same bytes behind a real GIF signature are told apart
    assert _media_type(b"GIF89a" + data) == "image/gif"
