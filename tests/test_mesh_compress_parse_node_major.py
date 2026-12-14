"""Exact values for `mesh_compress.parse_node_major`, the reading of `node --version`.

Its test gave clean version strings only, so the surrounding-whitespace strip (`node --version`
prints a trailing newline), the optional `v`, the dot the pattern requires after the major and
the `None` a missing output maps to could change unseen.
"""

from __future__ import annotations

import pytest

from app import mesh_compress


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("v24.18.0\n", 24),
        ("  v20.1.0  ", 20),
        ("22.3.1", 22),
        ("v123.0.0", 123),
        ("v7.", 7),
        ("v22", None),
        ("vv22.1.0", None),
        ("x22.1.0", None),
        (".22.1", None),
        ("", None),
        (None, None),
    ],
)
def test_the_major_version_or_none(raw, expected):
    assert mesh_compress.parse_node_major(raw) == expected
