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


_RUBRIC = [
    {"key": "spadix", "trait_class": "presence", "expected": "present", "visual": "ignored"},
    {"key": "leaf_shape", "trait_class": "organ_shape", "expected": "ovate"},
]

_TEXT = (
    "You are checking an AI-generated 3D model of: Amorphophallus titanum.\n"
    "Generation task: a corpse flower in bloom\n\n"
    "The image is a contact sheet of the model from several angles on a neutral gray "
    "background. For EACH trait below, decide from what is visible whether the model "
    "satisfies it, then call record_traits with one entry per trait (same trait_key). "
    "Use not_assessable only when the views genuinely cannot show the trait.\n\n"
    "Traits:\n"
    "- spadix (presence): expected present\n"
    "- leaf_shape (organ_shape): expected ovate"
)


def test_build_trait_messages_is_one_user_turn_of_the_exact_text_then_the_sheet():
    out = traits.build_trait_messages(
        "Amorphophallus titanum", "a corpse flower in bloom", _SHEET, _RUBRIC
    )
    assert out == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": _TEXT},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": _SHEET},
                },
            ],
        }
    ]


def test_build_trait_messages_lists_one_trait_with_no_separator_and_none_as_empty():
    one = traits.build_trait_messages("Zea mays", "maize", "QQ==", _RUBRIC[1:])
    assert one[0]["content"][0]["text"].endswith(
        "cannot show the trait.\n\nTraits:\n- leaf_shape (organ_shape): expected ovate"
    )
    assert one[0]["content"][1]["source"]["data"] == "QQ=="
    none = traits.build_trait_messages("Zea mays", "maize", "QQ==", [])
    assert none[0]["content"][0]["text"].endswith("cannot show the trait.\n\nTraits:\n")
