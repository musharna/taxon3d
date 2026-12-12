"""`completeness._img_block`, pinned to exact values (nightly mutation survivors, #195).

The prompt tests compare the image block of a turn built from one fixed 8-byte PNG signature; a
second input shows the encoding is of the bytes given (and that empty bytes give an empty
payload) rather than of a constant.
"""

from __future__ import annotations

from app import completeness


def test_img_block_is_a_base64_png_source():
    assert completeness._img_block(b"\x00\xffabc") == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "AP9hYmM="},
    }
    assert completeness._img_block(b"") == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": ""},
    }
