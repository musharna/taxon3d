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


# --- _post_form / _get_json ---------------------------------------------------------------


class _FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _record_urlopen(monkeypatch, body: bytes) -> list:
    """Replace urlopen with a recorder; every call appends (request, kwargs)."""
    calls = []

    def fake_urlopen(*args, **kwargs):
        calls.append((args, kwargs))
        return _FakeResponse(body)

    monkeypatch.setattr(auth._req, "urlopen", fake_urlopen)
    return calls


def test_post_form_posts_the_urlencoded_form_and_parses_the_json(monkeypatch):
    calls = _record_urlopen(monkeypatch, b'{"access_token": "tok", "n": [1, 2]}')
    got = auth._post_form("https://h.example/token", {"a": "1 2", "b": "x&y"})
    assert got == {"access_token": "tok", "n": [1, 2]}

    assert len(calls) == 1
    (req,), kwargs = calls[0]
    assert kwargs == {"timeout": 10}
    assert req.full_url == "https://h.example/token"
    assert req.get_method() == "POST"
    assert req.data == b"a=1+2&b=x%26y"
    assert req.header_items() == [("Content-type", "application/x-www-form-urlencoded")]


def test_get_json_sends_the_bearer_token_and_parses_the_json(monkeypatch):
    calls = _record_urlopen(monkeypatch, b'{"sub": "hf-1"}')
    assert auth._get_json("https://h.example/userinfo", "tok-9") == {"sub": "hf-1"}

    assert len(calls) == 1
    (req,), kwargs = calls[0]
    assert kwargs == {"timeout": 10}
    assert req.full_url == "https://h.example/userinfo"
    assert req.get_method() == "GET"
    assert req.data is None
    assert req.header_items() == [("Authorization", "Bearer tok-9")]


# --- exchange_code ------------------------------------------------------------------------


def test_exchange_code_posts_the_whole_grant_and_returns_the_token(monkeypatch):
    monkeypatch.setattr(config, "HF_CLIENT_ID", "cid")
    monkeypatch.setattr(config, "HF_CLIENT_SECRET", "sec")
    calls = []

    def fake_post(*args, **kwargs):
        calls.append((args, kwargs))
        return {"access_token": "tok-abc", "token_type": "bearer"}

    assert auth.exchange_code("code123", "https://x/cb", _post=fake_post) == "tok-abc"
    assert calls == [
        (
            (
                "https://huggingface.co/oauth/token",
                {
                    "client_id": "cid",
                    "client_secret": "sec",
                    "grant_type": "authorization_code",
                    "code": "code123",
                    "redirect_uri": "https://x/cb",
                },
            ),
            {},
        )
    ]


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ({"error": "bad"}, "token endpoint returned no access_token: {'error': 'bad'}"),
        (["access_token"], "token endpoint returned no access_token: ['access_token']"),
        ("access_token", "token endpoint returned no access_token: 'access_token'"),
        (None, "token endpoint returned no access_token: None"),
    ],
)
def test_exchange_code_refuses_a_response_without_an_access_token(monkeypatch, response, message):
    monkeypatch.setattr(config, "HF_CLIENT_ID", "cid")
    monkeypatch.setattr(config, "HF_CLIENT_SECRET", "sec")
    with pytest.raises(auth.AuthError) as exc:
        auth.exchange_code("c", "https://x/cb", _post=lambda u, d: response)
    assert str(exc.value) == message
    # positive control: the same call with a token in the response succeeds
    assert auth.exchange_code("c", "https://x/cb", _post=lambda u, d: {"access_token": "t"}) == "t"


def test_exchange_code_wraps_a_transport_failure(monkeypatch):
    monkeypatch.setattr(config, "HF_CLIENT_ID", "cid")
    monkeypatch.setattr(config, "HF_CLIENT_SECRET", "sec")
    boom = OSError("connection reset")

    def failing_post(url, data):
        raise boom

    with pytest.raises(auth.AuthError) as exc:
        auth.exchange_code("c", "https://x/cb", _post=failing_post)
    assert str(exc.value) == "token exchange failed: connection reset"
    assert exc.value.__cause__ is boom
    # positive control
    assert auth.exchange_code("c", "https://x/cb", _post=lambda u, d: {"access_token": "t"}) == "t"
