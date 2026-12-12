"""Exact values for `service._gallery_slug`, the gallery directory a task title maps to.

Nothing called it with a title that has no em dash, surrounding spaces or several words, so the
split, the strip, the case folding and the space-to-underscore could change unseen.
"""

from __future__ import annotations

import pytest

from app import service


@pytest.mark.parametrize(
    "title,expected",
    [
        ("Lycoperdon perlatum — single-image → mesh", "lycoperdon_perlatum"),
        ("  Rosa  Rugosa  — x — y", "rosa__rugosa"),
        ("Hordeum vulgare", "hordeum_vulgare"),
        ("Zea Mays Var Saccharata—text", "zea_mays_var_saccharata"),
        ("— nothing before", ""),
    ],
)
def test_slug(title, expected):
    assert service._gallery_slug(title) == expected
