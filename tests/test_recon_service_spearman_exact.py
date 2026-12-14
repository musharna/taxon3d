"""Exact values for `recon_service._spearman`, the rank correlation on the agreement panel.

Fewer than two pairs, or a side with no spread, is None; otherwise it is the Pearson correlation
of the given ranks rounded to three places, as a plain float (it goes into JSON and templates).
"""

from __future__ import annotations

from app import recon_service


def test_too_few_pairs_or_no_spread_is_none():
    assert recon_service._spearman([], []) is None
    assert recon_service._spearman([1], [1]) is None
    assert recon_service._spearman([1, 1], [1, 2]) is None
    assert recon_service._spearman([1, 2], [3, 3]) is None
    assert recon_service._spearman([2, 2, 2], [1, 2, 3]) is None
    # Positive control: two pairs with spread on both sides correlate.
    assert recon_service._spearman([1, 2], [1, 2]) == 1.0


def test_correlation_values_rounded_to_three_places_as_plain_floats():
    for a, b, expected in [
        ([1, 2], [1, 2], 1.0),
        ([1, 2], [2, 1], -1.0),
        ([1, 2, 3], [1, 2, 5], 0.961),  # 0.96077
        ([1, 2, 3], [5, 2, 1], -0.961),
        ([1, 2, 3, 4, 5], [3, 1, 2, 5, 4], 0.6),
    ]:
        r = recon_service._spearman(a, b)
        assert r == expected, (a, b, r)
        assert type(r) is float
