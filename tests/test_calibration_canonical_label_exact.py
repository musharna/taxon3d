"""`calibration.canonical_label`, pinned to exact values (nightly mutation survivors, #195).

test_calibration_report.py checks two "first" cases and a tie, so the "bad" branch and every
"second" answer were never read: a label that always said "first" passed.
"""

from __future__ import annotations

import pytest

from app.calibration import canonical_label


@pytest.mark.parametrize(
    ("winner", "a", "b", "expected"),
    [
        ("a", 10, 20, "first"),  # slot a holds the lower id
        ("b", 10, 20, "second"),
        ("a", 20, 10, "second"),  # slot a holds the higher id
        ("b", 20, 10, "first"),
        ("tie", 10, 20, "tie"),
        ("tie", 20, 10, "tie"),
        ("bad", 10, 20, "bad"),
        ("bad", 20, 10, "bad"),
    ],
)
def test_every_winner_in_both_slot_orders(winner, a, b, expected):
    assert canonical_label(winner, a, b) == expected
