"""What `app.auth` does with a provider response that is JSON but not the shape OAuth promises.

The token and userinfo bodies come from the network, so `exchange_code` and `fetch_userinfo` are
the only place their shape is checked before `/auth/callback` stores them in `user.hf_id` and
`user.username`. Each refusal below is beside the valid response that must still pass. No test
reaches the network: both functions take an injected `_post` / `_get`, and the callback tests
stub `urlopen`.
"""

from __future__ import annotations

import io
import json

import pytest
from fastapi.testclient import TestClient

from app import auth, config, main
from app.database import SessionLocal
from app.models import User
from sqlalchemy import select


@pytest.fixture
def login_on(monkeypatch):
    monkeypatch.setattr(config, "HF_CLIENT_ID", "cid")
    monkeypatch.setattr(config, "HF_CLIENT_SECRET", "sec")


# --- exchange_code: the access token must be a non-empty string ---------------------------


@pytest.mark.parametrize("token", [None, "", 0, 123, True, ["t"], {"t": 1}])
def test_exchange_code_refuses_an_access_token_that_is_not_a_non_empty_string(login_on, token):
    response = {"access_token": token, "token_type": "bearer"}
    with pytest.raises(auth.AuthError) as exc:
        auth.exchange_code("c", "https://x/cb", _post=lambda u, d: response)
    assert str(exc.value) == f"token endpoint returned no access_token: {response!r}"


def test_exchange_code_returns_a_string_token_unchanged(login_on):
    # positive control: the shape every real token response has
    got = auth.exchange_code("c", "https://x/cb", _post=lambda u, d: {"access_token": "hf_oauth_x"})
    assert got == "hf_oauth_x"


# --- fetch_userinfo: the subject is a string or an integer, never another JSON value ------


@pytest.mark.parametrize("sub", [True, 1.5, -2.0, ["hf-1"], {"id": "hf-1"}])
def test_fetch_userinfo_refuses_a_subject_that_is_not_a_string_or_integer(sub):
    response = {"sub": sub, "preferred_username": "bob"}
    with pytest.raises(auth.AuthError) as exc:
        auth.fetch_userinfo("tok", _get=lambda url, tok: response)
    assert str(exc.value) == f"userinfo missing sub: {response!r}"


@pytest.mark.parametrize(("sub", "hf_id"), [("hf-1", "hf-1"), (12345, "12345"), (-7, "-7")])
def test_fetch_userinfo_keeps_a_string_or_integer_subject(sub, hf_id):
    got = auth.fetch_userinfo("tok", _get=lambda url, tok: {"sub": sub, "name": "N"})
    assert got == {"hf_id": hf_id, "username": "N"}


def test_two_users_with_a_boolean_subject_are_not_one_account():
    # The defect this guards: str(True) == "True", so every such response was the same hf_id.
    for claims in ({"sub": True, "name": "a"}, {"sub": True, "name": "b"}):
        with pytest.raises(auth.AuthError):
            auth.fetch_userinfo("tok", _get=lambda url, tok, c=claims: c)


# --- fetch_userinfo: the subject must fit the column it is stored in ----------------------


def _width(column) -> int:
    return User.__table__.c[column].type.length


def test_widths_match_the_user_columns():
    assert auth.HF_ID_MAX_LEN == _width("hf_id")
    assert auth.USERNAME_MAX_LEN == _width("username")


def test_fetch_userinfo_refuses_a_subject_longer_than_the_hf_id_column():
    long_sub = "s" * (_width("hf_id") + 1)
    with pytest.raises(auth.AuthError) as exc:
        auth.fetch_userinfo("tok", _get=lambda url, tok: {"sub": long_sub})
    assert str(exc.value) == (
        f"userinfo sub is {len(long_sub)} characters, longer than the {_width('hf_id')} "
        "an account id can hold"
    )


def test_fetch_userinfo_keeps_a_subject_exactly_as_wide_as_the_column():
    sub = "s" * _width("hf_id")
    assert auth.fetch_userinfo("tok", _get=lambda url, tok: {"sub": sub})["hf_id"] == sub


# --- fetch_userinfo: the username is a string that fits its column ------------------------


@pytest.mark.parametrize("bad", [123, True, ["bob"], {"name": "bob"}, 1.5])
def test_a_non_string_preferred_username_falls_back_to_name(bad):
    got = auth.fetch_userinfo(
        "tok", _get=lambda url, tok: {"sub": "s", "preferred_username": bad, "name": "Bob B"}
    )
    assert got == {"hf_id": "s", "username": "Bob B"}


@pytest.mark.parametrize("bad", [123, ["bob"], {"x": 1}])
def test_a_non_string_name_falls_back_to_empty(bad):
    got = auth.fetch_userinfo("tok", _get=lambda url, tok: {"sub": "s", "name": bad})
    assert got == {"hf_id": "s", "username": ""}


def test_a_username_longer_than_its_column_is_cut_to_the_column():
    width = _width("username")
    name = "é" * (width + 40)
    got = auth.fetch_userinfo("tok", _get=lambda url, tok: {"sub": "s", "name": name})
    assert got == {"hf_id": "s", "username": "é" * width}


def test_a_username_exactly_as_wide_as_its_column_is_kept_whole():
    name = "b" * _width("username")
    got = auth.fetch_userinfo("tok", _get=lambda url, tok: {"sub": "s", "preferred_username": name})
    assert got["username"] == name


# --- the callback route, end to end with the real exchange functions ----------------------


def _callback(monkeypatch, token_response, userinfo):
    """Run login + callback through TestClient with only `urlopen` stubbed.

    The stub sits below `_post` / `_get` because mutmut wraps the two exchange functions, and a
    default swapped on the wrapper never reaches the function that runs."""
    sent_tokens = []

    def fake_urlopen(req, timeout):
        if req.full_url == auth.TOKEN_URL:
            body = token_response
        else:
            assert req.full_url == auth.USERINFO_URL
            sent_tokens.append(req.get_header("Authorization").removeprefix("Bearer "))
            body = userinfo
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(auth._req, "urlopen", fake_urlopen)
    c = TestClient(main.app, raise_server_exceptions=False)
    c.get("/auth/login", follow_redirects=False)
    state = c.cookies.get(main.OAUTH_STATE_COOKIE)
    r = c.get(f"/auth/callback?code=abc&state={state}", follow_redirects=False)
    return r, sent_tokens


def _stored(hf_id):
    with SessionLocal() as db:
        return db.execute(select(User).where(User.hf_id == hf_id)).scalars().first()


def test_callback_with_a_null_access_token_never_asks_for_userinfo(monkeypatch, login_on):
    r, sent = _callback(monkeypatch, {"access_token": None}, {"sub": "hf-shape-null"})
    assert (r.status_code, r.headers["location"]) == (302, "/?login=error")
    assert sent == []
    assert _stored("hf-shape-null") is None


def test_callback_with_a_non_string_username_logs_in_with_the_fallback(monkeypatch, login_on):
    r, sent = _callback(
        monkeypatch,
        {"access_token": "tok-shape"},
        {"sub": "hf-shape-dict", "preferred_username": {"a": 1}, "name": "Carol C"},
    )
    assert (r.status_code, r.headers["location"]) == (302, "/?login=ok")
    assert sent == ["tok-shape"]
    assert _stored("hf-shape-dict").username == "Carol C"


def test_callback_with_a_well_formed_response_logs_in(monkeypatch, login_on):
    # positive control for the two above
    r, sent = _callback(
        monkeypatch, {"access_token": "tok-ok"}, {"sub": "hf-shape-ok", "preferred_username": "dee"}
    )
    assert (r.status_code, r.headers["location"]) == (302, "/?login=ok")
    assert sent == ["tok-ok"]
    assert _stored("hf-shape-ok").username == "dee"
