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


# --- new_state ----------------------------------------------------------------------------


def test_new_state_is_24_random_bytes_in_urlsafe_base64(monkeypatch):
    seen = []

    def fake_token_urlsafe(nbytes):
        seen.append(nbytes)
        return "fixed-state"

    monkeypatch.setattr(auth.secrets, "token_urlsafe", fake_token_urlsafe)
    assert auth.new_state() == "fixed-state"
    assert seen == [24]


def test_new_state_is_32_urlsafe_characters_and_fresh_each_call():
    a, b = auth.new_state(), auth.new_state()
    # 24 bytes of base64 is exactly 32 characters with no padding to strip.
    assert len(a) == 32 and len(b) == 32
    assert set(a + b) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
    assert a != b


# --- authorize_url ------------------------------------------------------------------------


def test_authorize_url_is_the_whole_expected_url(monkeypatch):
    monkeypatch.setattr(config, "HF_CLIENT_ID", "cid-1")
    assert auth.authorize_url("st8", "https://arena.example/auth/callback?x=1") == (
        "https://huggingface.co/oauth/authorize"
        "?client_id=cid-1"
        "&redirect_uri=https%3A%2F%2Farena.example%2Fauth%2Fcallback%3Fx%3D1"
        "&scope=openid+profile"
        "&response_type=code"
        "&state=st8"
    )
