"""`app.main._provenance_chips`: the exact chip list for a leaderboard row (#195 sweep)."""

from __future__ import annotations

import pytest

from app.main import _provenance_chips


@pytest.mark.parametrize(
    ("paradigm", "kind", "expected"),
    [
        # A baseline row carries no chips, whatever its paradigm.
        ("image_recon", "baseline", []),
        (None, "baseline", []),
        # A known paradigm gets its own list.
        ("capture_scan", "model", ["data"]),
        ("image_recon", "model", ["paper", "code"]),
        ("agentic", "decoy", ["code"]),
        # No paradigm, an empty one or an unknown one falls back to ["code"].
        (None, "model", ["code"]),
        ("", "model", ["code"]),
        ("not-a-paradigm", "model", ["code"]),
    ],
)
def test_provenance_chips_exact(paradigm, kind, expected):
    assert _provenance_chips(paradigm, kind) == expected
