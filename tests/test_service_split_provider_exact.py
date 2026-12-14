"""Exact values for `service._split_provider`, which takes "(fal)" off "TRELLIS (fal)".

Its only cover was the display-name tests, which never gave it a name whose paren is not the
last one, a paren at the start, an empty paren or a source outside `api:`/`recon:`, so the
`rfind`, the `i > 0` bound, the slice offsets and the source test could change unseen. Each case
names the whole (name, provider) pair.
"""

from __future__ import annotations

import pytest

from app import service


@pytest.mark.parametrize(
    "name,source,expected",
    [
        ("TRELLIS (fal)", "api:fal", ("TRELLIS", "fal")),
        ("Rodin Gen-1 (Replicate)", "recon:replicate", ("Rodin Gen-1", "Replicate")),
        ("A (b) (c)", "api:x", ("A (b)", "c")),
        ("Plant3D (Salk)", "plant3d", ("Plant3D (Salk)", None)),
        ("TRELLIS (fal)", "API:fal", ("TRELLIS (fal)", None)),
        ("TRELLIS (fal)", "xapi:fal", ("TRELLIS (fal)", None)),
        ("TRELLIS (fal)", None, ("TRELLIS (fal)", None)),
        ("TRELLIS (fal)", "", ("TRELLIS (fal)", None)),
        ("TRELLIS", "api:fal", ("TRELLIS", None)),
        ("TRELLIS (fal) v2", "api:fal", ("TRELLIS (fal) v2", None)),
        (" (fal)", "api:fal", (" (fal)", None)),
        ("(fal)", "api:fal", ("(fal)", None)),
        ("X ()", "api:fal", ("X ()", None)),
        ("X (f)", "api:fal", ("X", "f")),
        ("X(fal)", "api:fal", ("X(fal)", None)),
    ],
)
def test_split(name, source, expected):
    assert service._split_provider(name, source) == expected
