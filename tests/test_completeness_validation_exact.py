"""app.completeness_validation, compared whole (#195 mutation sweep).

The older tests read one key of a result at a time, or only bounded a kappa to [-1, 1],
so a ground-truth label read from the wrong field, a kappa over every output relabelled
"incomplete" and a renamed result key all passed. Each test here compares the whole value.
"""

from __future__ import annotations

from app.completeness_validation import _binary, gt_by_output


def test_gt_by_output_reads_a_keyword_from_the_verdict_and_tolerates_missing_fields():
    # The verdict is searched with the note: a keyword only the verdict holds still maps.
    rows = [
        {"output_id": 1, "human_verdict": "junk", "note": ""},
        # present_correct is matched trimmed and case-folded
        {"output_id": 2, "human_verdict": " Present_Correct ", "note": "nice model"},
        # a row with no verdict key, and one with no note key
        {"output_id": 3, "note": "stub"},
        {"output_id": 4, "human_verdict": "present_correct"},
        # nulls in both fields map to nothing and drop the output
        {"output_id": 5, "human_verdict": None, "note": None},
        # a trait quibble with no present_correct is dropped
        {"output_id": 6, "human_verdict": "absent", "note": "bad trait"},
    ]
    assert gt_by_output(rows) == {
        1: "fragment",
        2: "complete",
        3: "partial-organism",
        4: "complete",
    }


def test_gt_by_output_keeps_the_worst_category_in_any_row_order():
    notes = {
        "fragment": "not a plant / junk",
        "isolated-organ": "only a leaf",
        "partial-organism": "seedling",
    }
    orders = [
        ("partial-organism", "isolated-organ", "fragment"),
        ("fragment", "isolated-organ", "partial-organism"),
        ("isolated-organ", "partial-organism"),
        ("partial-organism", "isolated-organ"),
        ("partial-organism", "partial-organism"),
    ]
    rows = [
        {"output_id": oid, "human_verdict": "present_correct", "note": notes[cat]}
        for oid, order in enumerate(orders)
        for cat in order
    ]
    assert gt_by_output(rows) == {
        0: "fragment",
        1: "fragment",
        2: "isolated-organ",
        3: "isolated-organ",
        4: "partial-organism",
    }
    assert gt_by_output([]) == {}


def test_binary_splits_complete_from_every_incompleteness_category():
    # scripts/validate_completeness.py prints its confusion matrix from these exact labels.
    assert {
        cat: _binary(cat)
        for cat in ("complete", "fragment", "isolated-organ", "partial-organism", "malformed")
    } == {
        "complete": "complete",
        "fragment": "incomplete",
        "isolated-organ": "incomplete",
        "partial-organism": "incomplete",
        "malformed": "incomplete",
    }
