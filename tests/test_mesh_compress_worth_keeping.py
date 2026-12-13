"""Exact values for `mesh_compress.worth_keeping` at the edges of its two rules.

Its test used 40, 99 and 120 bytes against 100, far from the 1.05 floor and from a zero or
negative size, so `>=` for `>`, `<= 0` for `< 0` or `<= 1`, and a multiplied ratio could pass.
"""

from __future__ import annotations

import pytest

from app import mesh_compress


@pytest.mark.parametrize(
    "original,compressed,expected",
    [
        (105, 100, True),  # exactly the 1.05 floor
        (104, 100, False),  # just under it
        (2, 1, True),  # a one-byte output is a real size
        (100, 0, False),
        (100, -1, False),
        (0, 100, False),
    ],
)
def test_keeps_only_at_or_above_the_floor(original, compressed, expected):
    assert mesh_compress.worth_keeping(original, compressed) is expected
