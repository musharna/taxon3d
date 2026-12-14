"""`app.main._trend_polyline`: the exact SVG `points` string of a leaderboard sparkline (#195).

The expected strings are worked by hand from the formula: x = round(i * width / max(n - 1, 1), 1)
and y = pad + (1 - v) * (height - 2 * pad) with pad = 2, a None period carrying the previous y
(the first one sitting on the mid line), and no usable value at all drawing a flat mid line.
"""

from __future__ import annotations

import pytest

from app.main import _trend_polyline


@pytest.mark.parametrize(
    ("values", "kwargs", "expected"),
    [
        # No usable value: a flat baseline at height / 2, never a fabricated shape.
        ([], {}, "0,10.0 64,10.0"),
        ([None, None], {}, "0,10.0 64,10.0"),
        ([], {"width": 10, "height": 8}, "0,4.0 10,4.0"),
        # Two periods span the full width; 1.0 sits at the top pad, 0.0 at the bottom pad.
        ([1.0, 0.0], {}, "0.0,2.0 64.0,18.0"),
        # One period: the step is width / 1, but only x = 0 is drawn.
        ([0.5], {}, "0.0,10.0"),
        # A leading None sits on the mid line; a trailing None carries the last real y.
        ([None, 0.25, None], {}, "0.0,10.0 32.0,14.0 64.0,14.0"),
        ([None, None, 0.0], {"width": 30, "height": 12}, "0.0,6.0 15.0,6.0 30.0,10.0"),
        # y is rounded to one decimal: 2 + (2 / 3) * 16 = 12.666...
        ([1 / 3], {}, "0.0,12.7"),
        # and so is x: 10 / 3 = 3.333..., 20 / 3 = 6.666...
        ([0.1, 0.2, 0.3, 0.4], {"width": 10, "height": 10}, "0.0,7.4 3.3,6.8 6.7,6.2 10.0,5.6"),
    ],
)
def test_trend_polyline_exact(values, kwargs, expected):
    assert _trend_polyline(values, **kwargs) == expected
