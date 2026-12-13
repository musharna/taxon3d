"""Exact value for `service._comparison_output_ids`, the id set the batched output lookups read.

It was reached only through boards built on a shared database, so reading one side of each
comparison twice, or dropping a side, could pass. This compares the whole set.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

from app import service


def test_both_sides_of_every_comparison():
    pairs = [
        (NS(), NS(output_a_id=1, output_b_id=2)),
        (NS(), NS(output_a_id=2, output_b_id=7)),
        (NS(), NS(output_a_id=9, output_b_id=1)),
    ]
    assert service._comparison_output_ids(pairs) == {1, 2, 7, 9}
    assert service._comparison_output_ids([]) == set()
