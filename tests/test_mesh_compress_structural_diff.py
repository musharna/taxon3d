"""Exact values for `mesh_compress.structural_diff`, the human-readable list a refused
compression reports.

The tests beside it asked whether a diff mentioned a key, so the order of the lines, the value
read for a key one side lacks, and the wording of each line could change unseen. These compare
the whole list with a literal.
"""

from __future__ import annotations

from app import mesh_compress


def test_diff_lists_every_changed_key_in_order_with_both_values():
    before = {"meshes": 2, "materials": 1, "attributes": ("NORMAL", "POSITION"), "images": 0}
    after = {"meshes": 2, "materials": 0, "attributes": ("POSITION",), "textures": 1}
    assert mesh_compress.structural_diff(before, after) == [
        "attributes: ('NORMAL', 'POSITION') -> ('POSITION',)",
        "images: 0 -> None",
        "materials: 1 -> 0",
        "textures: None -> 1",
    ]


def test_diff_of_equal_signatures_is_empty_beside_one_that_differs():
    a = {"meshes": 1, "attributes": ("POSITION",)}
    assert mesh_compress.structural_diff(a, dict(a)) == []
    assert mesh_compress.structural_diff(a, {"meshes": 1, "attributes": ("POSITION", "X")}) == [
        "attributes: ('POSITION',) -> ('POSITION', 'X')"
    ]


def test_diff_quotes_string_values():
    assert mesh_compress.structural_diff({"k": "a"}, {"k": "b"}) == ["k: 'a' -> 'b'"]
