"""`completeness._build_messages`, pinned to exact values (nightly mutation survivors, #195).

The prompt tests in test_completeness_complement_prompt.py and
test_completeness_prompt_organism.py check that a few words appear somewhere in the prompt, most
of them after `.lower()`. The nightly mutation run left 32 of this function's mutants alive under
them. The wording of every fixed sentence the completeness judge reads, the line each expected
part gets, the `(expect N)` note that only a part with more than one copy carries, the newline
between parts, and the message's role and block types could all change with no test failing.
Every test here compares a whole value, so a change to any of those fails one of them.

The inventories are built here rather than read from organ_inventory, so an edit to a taxon's
authored parts does not read as a change to the prompt.
"""

from __future__ import annotations

from app import completeness
from app.organ_inventory import Organ, TaxonInventory

_PNG = b"\x89PNG\r\n\x1a\n"  # the 8-byte PNG signature, standing in for a contact sheet
_PNG_B64 = "iVBORw0KGgo="  # base64 of _PNG, written out rather than computed by the test

# The prompt, cut where the taxon and the parts list go in. Written out in full: a completeness
# category is only as good as this question, so an edit to it should arrive as a change here.
_OPENING = "This is a contact sheet of a generated 3D model of "
_INSTRUCTIONS = (
    ", rendered from several angles. For EACH expected part below, mark whether it is visibly "
    "present in the model (present / absent / uncertain). For any part with an expected count "
    "(e.g. 'expect 4'), ALSO set `complement`: `full` if the whole set is present, "
    "`missing_some` if one or more are clearly missing, `extra` if there are clearly more than "
    "expected, or `uncertain`. Do NOT count exactly — judge whether the full set is there. "
    "Judge only what you can see; a rendering of a single detached part should mark the others "
    "absent.\n\nExpected parts:\n"
)
_CLOSING = "\n\nThen call record_completeness."


def _turn(prompt: str) -> list[dict]:
    """The one user turn the judge receives: the prompt, then the contact sheet."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": _PNG_B64},
                },
            ],
        }
    ]


def test_each_part_gets_its_own_line_and_only_a_counted_part_says_how_many():
    """A beetle-like inventory: a singular part (complement 1), a pair (2) and a set of six. The
    pair is the smallest count that gets the note and the singular part the largest that does
    not, so the note's threshold is pinned from both sides."""
    inv = TaxonInventory(
        taxon="Testus animalis",
        organs=(
            Organ("head", "a distinct head", True),
            Organ("wing", "a flat wing", True, 2),
            Organ("leg", "a jointed leg", False, 6),
        ),
    )
    assert completeness._build_messages(_PNG, inv) == _turn(
        _OPENING
        + "Testus animalis"
        + _INSTRUCTIONS
        + "- head: a distinct head\n"
        + "- wing: a flat wing (expect 2)\n"
        + "- leg: a jointed leg (expect 6)"
        + _CLOSING
    )


def test_a_plant_lists_its_parts_with_no_count_note():
    """No part of a plant has more than one copy in its inventory, so none carries a note; the
    taxon is named in the opening sentence and nowhere else."""
    inv = TaxonInventory(
        taxon="Plantus exemplaris",
        organs=(
            Organ("vegetative_axis", "an upright stem", True),
            Organ("foliage", "green leaves", True),
        ),
    )
    assert completeness._build_messages(_PNG, inv) == _turn(
        _OPENING
        + "Plantus exemplaris"
        + _INSTRUCTIONS
        + "- vegetative_axis: an upright stem\n"
        + "- foliage: green leaves"
        + _CLOSING
    )
