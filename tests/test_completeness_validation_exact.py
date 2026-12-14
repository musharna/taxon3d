"""app.completeness_validation, compared whole (#195 mutation sweep).

The older tests read one key of a result at a time, or only bounded a kappa to [-1, 1],
so a ground-truth label read from the wrong field, a kappa over every output relabelled
"incomplete" and a renamed result key all passed. Each test here compares the whole value.
"""

from __future__ import annotations

import pytest

from app.completeness_validation import _binary, agreement, gt_by_output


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


def test_agreement_scores_only_the_shared_outputs_and_counts_the_dropped():
    gt = {
        1: "isolated-organ",
        2: "complete",
        3: "complete",
        4: "isolated-organ",
        5: "fragment",
        6: "isolated-organ",
        9: "complete",  # no prediction: dropped
    }
    pred = {
        1: "isolated-organ",
        2: "complete",
        3: "fragment",
        4: "complete",
        5: "fragment",
        6: "isolated-organ",
        7: "complete",  # no ground truth: ignored, not counted as dropped
    }
    # Binary over 1..6: gt I C C I I I, pred I C I C I I. Observed 4/6, expected
    # (2*2 + 4*4)/36 = 5/9, so kappa = (2/3 - 5/9) / (4/9) = 1/4.
    # Four-way: observed 4/6; gt complete 2, fragment 1, isolated 3 and pred 2, 2, 2
    # give expected 12/36 = 1/3, so kappa = (2/3 - 1/3) / (2/3) = 1/2.
    # Isolated recall: 1 and 6 caught, 4 missed.
    assert agreement(pred, gt) == {
        "n": 6,
        "binary_kappa": pytest.approx(1 / 4),
        "fourway_kappa": pytest.approx(1 / 2),
        "isolated_recall": pytest.approx(2 / 3),
        "dropped": 1,
    }


def test_agreement_without_isolated_outputs_or_overlap_reports_none():
    # No isolated-organ ground truth: recall is None, not a division by zero.
    assert agreement({1: "complete", 2: "complete"}, {1: "complete", 2: "fragment"}) == {
        "n": 2,
        "binary_kappa": pytest.approx(0.0),
        "fourway_kappa": pytest.approx(0.0),
        "isolated_recall": None,
        "dropped": 0,
    }
    # Nothing shared: no kappa at all, and every ground-truth output is dropped.
    assert agreement({5: "complete"}, {1: "complete", 2: "isolated-organ"}) == {
        "n": 0,
        "binary_kappa": None,
        "fourway_kappa": None,
        "isolated_recall": None,
        "dropped": 2,
    }
