"""Exact values for `service.firm_status`, the "N more votes → firm" label on every board row.

The nightly (#195) sweep ran it with no test that read its label at the threshold's edge, so the
`>=` against 30, the singular "vote" at one remaining and the wording of the countdown could
change unseen. Each case compares the whole returned dict.
"""

from __future__ import annotations

import pytest

from app import service


@pytest.mark.parametrize(
    "n_games,expected",
    [
        (30, {"firm": True, "label": "firm"}),
        (31, {"firm": True, "label": "firm"}),
        (29, {"firm": False, "label": "1 more vote → firm"}),
        (28, {"firm": False, "label": "2 more votes → firm"}),
        (0, {"firm": False, "label": "30 more votes → firm"}),
    ],
)
def test_the_whole_status(n_games, expected):
    assert service.firm_status(n_games) == expected
