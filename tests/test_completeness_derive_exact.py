"""`completeness.derive`, pinned to exact values (nightly mutation survivors, #195).

test_completeness_derive.py walks the four categories over two authored inventories, but it
never sends a malformed checklist (so the wording and the index in each refusal were free to
change), never uses an inventory with no required part (so the score for one was free to
change), and never sends an entry with no `status` or a key the inventory lacks. Every test
here compares the whole return value, or the whole refusal message.

The inventories are built here rather than read from organ_inventory, so an edit to a taxon's
authored parts does not read as a change to derive().
"""

from __future__ import annotations

import pytest

from app.completeness import derive
from app.organ_inventory import Organ, TaxonInventory

# Two required parts and one optional one, so the required-only score (halves) and the
# whole-inventory present count can disagree.
INV = TaxonInventory(
    taxon="Testus plantus",
    organs=(
        Organ("axis", "an upright stem", True),
        Organ("leaf", "green leaves", True),
        Organ("fruit", "a round fruit", False),
    ),
)

# Nothing required: score has no denominator.
NOTHING_REQUIRED = TaxonInventory(
    taxon="Testus optionalis",
    organs=(
        Organ("cap", "a cap", False),
        Organ("stalk", "a stalk", False),
    ),
)

_VALID = [{"key": "axis", "status": "present"}, {"key": "leaf", "status": "present"}]


def test_a_checklist_that_is_not_a_list_is_refused_by_type_name():
    assert derive(INV, _VALID) == ("complete", 1.0)
    with pytest.raises(ValueError) as e:
        derive(INV, {"organs_present": _VALID})
    assert str(e.value) == "organs_present is dict, not a list"
    with pytest.raises(ValueError) as e:
        derive(INV, None)
    assert str(e.value) == "organs_present is NoneType, not a list"


@pytest.mark.parametrize(
    "bad, shown",
    [
        ("axis", "'axis'"),  # an entry that is not an object
        ({"status": "present"}, "{'status': 'present'}"),  # no key at all
        ({"key": 3, "status": "present"}, "{'key': 3, 'status': 'present'}"),  # key not a str
        ({"key": None, "status": "present"}, "{'key': None, 'status': 'present'}"),
    ],
)
def test_an_entry_without_a_string_key_is_refused_by_index_and_repr(bad, shown):
    """The bad entry sits at index 1, behind a valid one, so the index is pinned and the
    check is seen to run past the first entry."""
    assert derive(INV, [_VALID[0], _VALID[1]]) == ("complete", 1.0)
    with pytest.raises(ValueError) as e:
        derive(INV, [_VALID[0], bad])
    assert str(e.value) == f"organs_present[1] has no string 'key': {shown}"


def test_the_first_entry_is_checked_too():
    with pytest.raises(ValueError) as e:
        derive(INV, [{"key": 1}, _VALID[0]])
    assert str(e.value) == "organs_present[0] has no string 'key': {'key': 1}"
    assert derive(INV, [_VALID[0]]) == ("isolated-organ", 0.5)


def test_an_inventory_with_nothing_required_scores_zero_whatever_is_present():
    """With no required part, every required part is (vacuously) present, so any present part
    makes it complete; but the score has no denominator and is 0.0, not 1.0."""
    assert derive(NOTHING_REQUIRED, []) == ("fragment", 0.0)
    assert derive(NOTHING_REQUIRED, [{"key": "cap", "status": "present"}]) == ("complete", 0.0)
    both = [{"key": "cap", "status": "present"}, {"key": "stalk", "status": "present"}]
    assert derive(NOTHING_REQUIRED, both) == ("complete", 0.0)


def test_only_status_present_counts_and_a_missing_status_or_part_is_absent():
    # leaf has no status, fruit is not listed at all: neither counts.
    assert derive(INV, [{"key": "axis", "status": "present"}, {"key": "leaf"}]) == (
        "isolated-organ",
        0.5,
    )
    # an empty checklist marks every part absent
    assert derive(INV, []) == ("fragment", 0.0)
    # 'Present' in another case, 'uncertain' and 'absent' are not present
    odd = [
        {"key": "axis", "status": "Present"},
        {"key": "leaf", "status": "uncertain"},
        {"key": "fruit", "status": "absent"},
    ]
    assert derive(INV, odd) == ("fragment", 0.0)


def test_an_optional_part_counts_toward_the_category_but_not_the_score():
    # fruit alone: one present part, none of the required ones
    assert derive(INV, [{"key": "fruit", "status": "present"}]) == ("isolated-organ", 0.0)
    # fruit + axis: two present parts, one required missing
    two = [{"key": "fruit", "status": "present"}, {"key": "axis", "status": "present"}]
    assert derive(INV, two) == ("partial-organism", 0.5)
    # all three
    three = two + [{"key": "leaf", "status": "present"}]
    assert derive(INV, three) == ("complete", 1.0)


def test_a_repeated_key_is_read_from_its_last_entry():
    later_absent = [{"key": "axis", "status": "present"}, {"key": "axis", "status": "absent"}]
    assert derive(INV, later_absent) == ("fragment", 0.0)
    later_present = [{"key": "axis", "status": "absent"}, {"key": "axis", "status": "present"}]
    assert derive(INV, later_present) == ("isolated-organ", 0.5)


def test_extra_fields_on_an_entry_do_not_matter():
    entries = [
        {"key": "axis", "status": "present", "complement": "missing_some"},
        {"key": "leaf", "status": "present", "complement": "extra", "note": "x"},
    ]
    assert derive(INV, entries) == ("complete", 1.0)
