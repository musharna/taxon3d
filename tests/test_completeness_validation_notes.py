"""Human-note keyword matching in app.completeness_validation, at its edges.

Two ways a note was read wrong:
  * a keyword that runs on into "-less" ("just leaf" inside "just leafless sticks") names
    the organ's ABSENCE, but was matched as if the organ were the only thing present;
  * the same words with a doubled space, a newline or a non-breaking space (common in a
    spreadsheet-exported CSV) matched nothing, so the output was silently dropped.
Each case sits beside the plain spelling that must still map, so the fix cannot pass by
mapping nothing.
"""

from __future__ import annotations

import pytest

from app.completeness_validation import gt_by_output, map_note_to_category


@pytest.mark.parametrize(
    ("note", "expected"),
    [
        # "-less" negates the organ: leafless sticks are a partial organism, not a lone leaf
        ("just leafless sticks", "partial-organism"),
        ("only a leafless stem, stub", "partial-organism"),
        ("only a flowerless stub", "partial-organism"),
        ("just fruitless branches -- not a full plant", "partial-organism"),
        # a negated organ leaves the generic junk bucket to decide
        ("not a plant / junk / fruitless", "fragment"),
        ("junk --fruitless", "fragment"),
        # and with no other keyword the note is dropped, not called a lone organ
        ("only a fruitless", None),
        ("only a flowerless", None),
    ],
)
def test_an_organ_keyword_followed_by_less_is_not_that_organ(note, expected):
    assert map_note_to_category("absent", note) == expected


@pytest.mark.parametrize(
    ("note", "expected"),
    [
        # positive controls: the organ itself still maps, singular, plural or with punctuation
        ("just leaf", "isolated-organ"),
        ("just leaves? only a leaf", "isolated-organ"),
        ("only a fruit, no plant", "isolated-organ"),
        ("just fruits", "isolated-organ"),
        ("not a plant / junk --fruit", "isolated-organ"),
        ("only a flower.", "isolated-organ"),
        ("leafless/fruitless/just sticks", "partial-organism"),
    ],
)
def test_the_organ_keyword_itself_still_maps(note, expected):
    assert map_note_to_category("absent", note) == expected


@pytest.mark.parametrize(
    "note",
    [
        "only a  fruit",  # doubled space
        "only a fruit",  # non-breaking space from a spreadsheet export
        "only a\tfruit",
        "only\na fruit",  # a line break inside a quoted CSV cell
        "  ONLY   A\r\n FRUIT  ",
    ],
)
def test_whitespace_inside_a_note_does_not_hide_its_keyword(note):
    assert map_note_to_category("absent", note) == "isolated-organ"
    # the single-spaced spelling is the control
    assert map_note_to_category("absent", "only a fruit") == "isolated-organ"


def test_a_note_of_only_whitespace_is_dropped():
    assert map_note_to_category("", "  \t\n") is None
    assert map_note_to_category("", "") is None


def test_gt_by_output_keeps_a_leafless_output_beside_a_lone_leaf_one():
    rows = [
        {"output_id": 1, "human_verdict": "absent", "note": "just leafless sticks"},
        {"output_id": 2, "human_verdict": "absent", "note": "just leaf"},
        {"output_id": 3, "human_verdict": "absent", "note": "only a fruit"},
        {"output_id": 4, "human_verdict": "present_correct", "note": "nice"},
    ]
    assert gt_by_output(rows) == {
        1: "partial-organism",
        2: "isolated-organ",
        3: "isolated-organ",
        4: "complete",
    }
