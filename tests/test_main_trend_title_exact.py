"""`app.main._trend_title`: the exact hover title of a sparkline (#195 sweep)."""

from __future__ import annotations

import pytest

from app.main import _trend_title


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], "No vote history yet"),
        ([None, None], "No vote history yet"),
        ([1.0], "Win-rate by period: 100%"),
        # None periods are skipped; values are whole percentages joined by an arrow.
        ([0.4, 0.55, None, 0.62], "Win-rate by period: 40% → 55% → 62%"),
        ([None, 0.004, 0.996], "Win-rate by period: 0% → 100%"),
    ],
)
def test_trend_title_exact(values, expected):
    assert _trend_title(values) == expected
