"""Exact values for `mesh_compress.is_candidate`, which decides which bundle files Draco touches.

Its test passed strings only, so the `str()` that lets a `Path` through and the case folding of
a mixed-case extension could change unseen. Each case here names its expected boolean.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app import mesh_compress


@pytest.mark.parametrize(
    "asset_path,expected",
    [
        ("uploads/x.glb", True),
        ("uploads/x.GLB", True),
        ("uploads/x.Glb", True),
        (Path("uploads/x.gLb"), True),
        (Path("uploads/x.ply"), False),
        ("uploads/x.gltf", False),
        ("uploads/x.glb.draco", False),
        ("uploads/glb", False),
        ("uploads/x.jpg", False),
    ],
)
def test_only_a_glb_extension_in_any_case_is_a_candidate(asset_path, expected):
    assert mesh_compress.is_candidate(asset_path) is expected
