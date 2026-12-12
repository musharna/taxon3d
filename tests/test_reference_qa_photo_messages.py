"""`reference_qa._photo_messages`, pinned to the whole turn (nightly mutation survivors, #195).

The organ-coverage judge reads a reference photo through this one user turn. Its only test read
the image block's `media_type`, so the nightly left 30 of the function's 45 mutants alive: the
role, every block's `type`, the base64 source's `type`, the text block's key, the organ list's
line separator and the wording and case of every fixed sentence the judge reads could change
with no test failing. The test here compares the whole turn to a literal, the prompt written
out in full.

One mutant stays alive and is equivalent: `.decode("ASCII")` for `.decode("ascii")`. Codec
lookup ignores case (`codecs.lookup("ASCII") is codecs.lookup("ascii")`), so both decode with
the same codec.
"""

from __future__ import annotations

from app.organ_inventory import Organ, TaxonInventory
from app.reference_qa import _photo_messages

_JPEG = b"\xff\xd8\xff jpeg"
_JPEG_B64 = "/9j/IGpwZWc="  # base64 of _JPEG, written out rather than computed by the test

_INVENTORY = TaxonInventory(
    taxon="Solanum lycopersicum",
    organs=(
        Organ("vegetative_axis", "a branching green stem", True),
        Organ("foliage", "compound serrated leaves", True),
        Organ("reproductive_fruit", "round red fruit", False),
    ),
)


def test_the_turn_is_the_photo_then_the_exact_prompt():
    assert _photo_messages(_JPEG, _INVENTORY) == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": _JPEG_B64},
                },
                {
                    "type": "text",
                    "text": (
                        "This is a REAL PHOTOGRAPH intended as a reference for the organism "
                        "Solanum lycopersicum. For EACH expected organ below, mark whether it is "
                        "visibly present in THIS photo (present / absent / uncertain). A close-up "
                        "of a single organ (e.g. only a fruit or only a cap) should mark the "
                        "others absent.\n\n"
                        "Expected organs:\n"
                        "- vegetative_axis: a branching green stem\n"
                        "- foliage: compound serrated leaves\n"
                        "- reproductive_fruit: round red fruit\n\n"
                        "Then call record_completeness."
                    ),
                },
            ],
        }
    ]


def test_the_declared_media_type_is_sniffed_from_the_bytes():
    png = b"\x89PNG\r\n\x1a\n"
    source = _photo_messages(png, _INVENTORY)[0]["content"][0]["source"]
    assert source == {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}
    # control: JPEG bytes in the same call are declared JPEG
    source = _photo_messages(_JPEG, _INVENTORY)[0]["content"][0]["source"]
    assert source["media_type"] == "image/jpeg"
