"""traits._img and traits.build_trait_messages, pinned to the exact request content (#195).

Nothing compared the message the trait judge is sent: the existing tests reached these
only through a stub client that ignored its arguments, so all 16 of `_img`'s mutants and
27 of `build_trait_messages`' 34 survived the nightly, and the image block's media type,
the instructions and the trait list could all change with no test failing."""

from __future__ import annotations

from app import traits

_SHEET = "iVBORw0KGgoAAAANSUhEUg=="  # the start of a PNG, base64-encoded


def test_img_is_a_base64_png_image_block_holding_the_data_as_given():
    assert traits._img(_SHEET) == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": _SHEET},
    }
    assert traits._img("") == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": ""},
    }
