"""Exact-value tests for every function in app.auth (#195 mutation sweep).

No test here reaches the network: the two HTTP helpers run against a stand-in for
`urllib.request.urlopen` that records the `Request` it was handed, and the two exchange
functions take an injected `_post` / `_get`.
"""

import pytest

from app import auth, config


# --- _login_enabled -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("client_id", "client_secret", "expected"),
    [
        ("cid", "sec", True),
        ("cid", "", False),
        ("", "sec", False),
        ("", "", False),
    ],
)
def test_login_enabled_needs_both_the_id_and_the_secret(
    monkeypatch, client_id, client_secret, expected
):
    monkeypatch.setattr(config, "HF_CLIENT_ID", client_id)
    monkeypatch.setattr(config, "HF_CLIENT_SECRET", client_secret)
    assert auth._login_enabled() is expected
