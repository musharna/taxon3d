"""Exact values for `service.next_firm_gap`, the "votes to firm the nearest entrant" number.

Nothing compared its result at the edges, so whether an unrated (0 games) or already-firm (30)
entrant counts, the default for a row with no `n_games`, and `min` over the gaps could change
unseen. Each case compares the returned number (or None) with a literal.
"""

from __future__ import annotations

import pytest

from app import service


@pytest.mark.parametrize(
    "rows,expected",
    [
        ([], None),
        ([{"n_games": 0}, {"n_games": 30}, {"n_games": 31}, {}], None),
        ([{"n_games": 29}], 1),
        ([{"n_games": 1}], 29),
        ([{"n_games": 10}, {"n_games": 25}, {"n_games": 3}], 5),
        ([{}, {"n_games": 0}, {"n_games": 12}, {"n_games": 30}], 18),
    ],
)
def test_gap_of_the_closest_unfirm_rated_entrant(rows, expected):
    assert service.next_firm_gap(rows) == expected
