"""Exact-value tests for app.judge (mutation sweep, #195).

Each test pins the whole value a function returns or sends, written out by hand, so a
change to any key, string, default or argument is a failure rather than a pass. The judge
client is an in-process recorder: no network, no API key.
"""

from __future__ import annotations

from app import judge


def test_swap_group_id_is_the_first_16_hex_of_sha1_of_the_sorted_key():
    # sha1("1:10:20:3:multi4") = 798419287ffe35035f38bda6406b2b8e903e1a9a, worked out apart
    # from the code. Both orders of the two outputs give the same id.
    assert judge.swap_group_id(1, 10, 20, 3, "multi4") == "798419287ffe3503"
    assert judge.swap_group_id(1, 20, 10, 3, "multi4") == "798419287ffe3503"
    # sha1("7:5:9:2:single") = 3c1cf4a4fae75db1e4e1aac18752c3e74cba4229
    assert judge.swap_group_id(7, 9, 5, 2, "single") == "3c1cf4a4fae75db1"


def test_img_is_a_base64_png_image_block():
    assert judge._img("QUFB") == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "QUFB"},
    }
