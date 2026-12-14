"""Exact values for `service.finalize_rows`, the rank and CI-whisker geometry every board shares.

Its callers' tests read a rank or checked that the `ci_*` keys existed, so the sort direction,
the rank's grouping, each percentage's numerator and denominator, the 1-decimal rounding, the
axis labels and the zero-span fallback could change unseen. The rows here are worked out by hand
(span = 1140.06 - 900.04 = 240.02) and compared whole, in order.
"""

from __future__ import annotations

from app import service


def test_sorted_ranked_and_placed_on_the_shared_axis():
    rows = [
        {"g": "A", "bt_score": 1000.0, "bt_lower": 990.0, "bt_upper": 1010.0},
        {"g": "B", "bt_score": 1100.0, "bt_lower": 1060.0, "bt_upper": 1140.06},
        {"g": "C", "bt_score": 950.0, "bt_lower": 900.04, "bt_upper": 995.0},
    ]
    result = service.finalize_rows(rows)
    assert result is rows  # sorted and annotated in place
    axis = {"ci_lo": 900.0, "ci_hi": 1140.1}
    assert result == [
        {
            "g": "B",
            "bt_score": 1100.0,
            "bt_lower": 1060.0,
            "bt_upper": 1140.06,
            "rank": 1,
            "ci_left": 66.6,
            "ci_width": 33.4,
            "ci_point": 83.3,
            **axis,
        },
        {
            "g": "A",
            "bt_score": 1000.0,
            "bt_lower": 990.0,
            "bt_upper": 1010.0,
            "rank": 2,  # B's lower bound clears A's upper
            "ci_left": 37.5,
            "ci_width": 8.3,
            "ci_point": 41.6,
            **axis,
        },
        {
            "g": "C",
            "bt_score": 950.0,
            "bt_lower": 900.04,
            "bt_upper": 995.0,
            "rank": 2,  # only B clears C; A's 990 overlaps C's 995
            "ci_left": 0.0,
            "ci_width": 39.6,
            "ci_point": 20.8,
            **axis,
        },
    ]


def test_a_zero_width_span_divides_by_one():
    rows = [{"bt_score": 1001.0, "bt_lower": 1000.0, "bt_upper": 1000.0}]
    assert service.finalize_rows(rows) == [
        {
            "bt_score": 1001.0,
            "bt_lower": 1000.0,
            "bt_upper": 1000.0,
            "rank": 1,
            "ci_left": 0.0,
            "ci_width": 0.0,
            "ci_point": 100.0,
            "ci_lo": 1000.0,
            "ci_hi": 1000.0,
        }
    ]


def test_no_rows_is_an_empty_list():
    assert service.finalize_rows([]) == []


def test_the_axis_labels_keep_one_decimal():
    """span = 30 - 12.34 = 17.66; point = 100 * 7.66 / 17.66 = 43.37..."""
    rows = [{"bt_score": 20.0, "bt_lower": 12.34, "bt_upper": 30.0}]
    assert service.finalize_rows(rows) == [
        {
            "bt_score": 20.0,
            "bt_lower": 12.34,
            "bt_upper": 30.0,
            "rank": 1,
            "ci_left": 0.0,
            "ci_width": 100.0,
            "ci_point": 43.4,
            "ci_lo": 12.3,
            "ci_hi": 30.0,
        }
    ]
