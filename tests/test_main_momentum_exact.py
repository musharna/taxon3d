"""`app.main._momentum`: the exact up/down/flat arrow from a trend series (#195 sweep).

The arrow compares the LAST usable period with the FIRST, ignoring None periods, and needs a move
of more than 0.03 either way; exactly 0.03 is still flat.
"""

from __future__ import annotations

import pytest

from app.main import _momentum


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        # Fewer than two usable periods: nothing to compare.
        ([], "flat"),
        ([0.9], "flat"),
        ([None, 0.9, None], "flat"),
        # Exactly two usable periods are enough, in either direction.
        ([0.1, 0.9], "up"),
        ([0.9, 0.1], "down"),
        # None periods are skipped, not read as 0.
        ([None, 0.1, None, 0.9], "up"),
        ([0.9, None, 0.1, None], "down"),
        # Last minus FIRST: the middle period does not count (0.52 - 0.5 is flat, while
        # 0.0 - 0.5 or 0.52 - 0.0 would not be).
        ([0.5, 0.0, 0.52], "flat"),
        ([0.5, 1.0, 0.45], "down"),
        # The 0.03 dead band: exactly 0.03 either way is flat, just past it is not.
        ([0.0, 0.03], "flat"),
        ([0.03, 0.0], "flat"),
        ([0.0, 0.031], "up"),
        ([0.031, 0.0], "down"),
        ([0.4, 0.4], "flat"),
    ],
)
def test_momentum_exact(values, expected):
    assert _momentum(values) == expected
