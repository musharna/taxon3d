"""`app.main._avatar_hue`: the exact, process-stable hue of an avatar tile (#195 sweep).

The literals are int(md5(key)[:8], 16) % 360, worked out once; they must not change between
processes or releases, or every tile on the board changes colour.
"""

from __future__ import annotations

import pytest

from app.main import _avatar_hue


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("gen-alpha", 219),
        ("trellis", 140),
        ("", 193),
        # Non-ASCII keys hash their UTF-8 bytes.
        ("é-model", 61),
    ],
)
def test_avatar_hue_exact(key, expected):
    assert _avatar_hue(key) == expected


def test_md5_is_called_as_a_non_security_hash(monkeypatch):
    """`usedforsecurity=False` is what keeps this md5 legal on a FIPS build and out of bandit's
    B324 (a High that once reached master in a sibling repo). It does not change the digest, so
    only the call itself can show it."""
    import hashlib

    real_md5 = hashlib.md5
    calls = []

    def md5(data, **kwargs):
        calls.append((data, kwargs))
        return real_md5(data, **kwargs)

    monkeypatch.setattr(hashlib, "md5", md5)
    assert _avatar_hue("gen-alpha") == 219
    assert calls == [(b"gen-alpha", {"usedforsecurity": False})]
