"""Hypothesis properties of `app.auth`, the Hugging Face OAuth helpers.

Each property is what `/auth/callback` relies on: an exchange either yields a usable token or
an `AuthError` (the one exception the route catches), userinfo either yields a storable
identity or an `AuthError`, and the URLs and forms carry their values through encoding
unchanged. Nothing here reaches the network; the HTTP helpers get a stand-in `urlopen`. Every
test is derandomized and writes no example database, as in tests/test_property_fuzz.py.
"""

from __future__ import annotations

import json
import urllib.parse as up

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import auth, config
from app.models import User

SETTINGS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=80),
    lambda kids: (
        st.lists(kids, max_size=4) | st.dictionaries(st.text(max_size=8), kids, max_size=4)
    ),
    max_leaves=12,
)
# Values that are worth putting under the keys the code reads, so the interesting branches run
# far more often than with arbitrary dictionaries alone.
CLAIM = JSON | st.text(min_size=1, max_size=200) | st.integers()
TOKEN_RESPONSE = JSON | st.fixed_dictionaries({"access_token": CLAIM}, optional={"x": JSON})
USERINFO = JSON | st.fixed_dictionaries(
    {"sub": CLAIM}, optional={"preferred_username": CLAIM, "name": CLAIM}
)
# urlencode cannot encode a lone surrogate; a real state or URL never holds one.
TEXT = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=60)


@pytest.fixture
def login_on(monkeypatch):
    monkeypatch.setattr(config, "HF_CLIENT_ID", "cid")
    monkeypatch.setattr(config, "HF_CLIENT_SECRET", "sec")


@SETTINGS
@given(response=TOKEN_RESPONSE)
def test_exchange_code_yields_the_non_empty_string_token_or_an_auth_error(login_on, response):
    try:
        token = auth.exchange_code("c", "https://x/cb", _post=lambda u, d: response)
    except auth.AuthError:
        token_in = response.get("access_token") if isinstance(response, dict) else None
        assert not (isinstance(token_in, str) and token_in)
        return
    assert isinstance(token, str) and token
    assert token == response["access_token"]


@SETTINGS
@given(response=USERINFO)
def test_fetch_userinfo_yields_a_storable_identity_or_an_auth_error(response):
    try:
        got = auth.fetch_userinfo("tok", _get=lambda u, t: response)
    except auth.AuthError:
        return
    assert set(got) == {"hf_id", "username"}
    hf_id, username = got["hf_id"], got["username"]
    assert isinstance(hf_id, str) and 0 < len(hf_id) <= User.__table__.c.hf_id.type.length
    assert isinstance(username, str) and len(username) <= User.__table__.c.username.type.length
    sub = response["sub"]
    assert type(sub) in (str, int) and hf_id == str(sub)  # never a stringified bool/list/dict
    claims = [response.get(k) for k in ("preferred_username", "name")]
    first = next((c for c in claims if isinstance(c, str) and c), "")
    assert username == first[: auth.USERNAME_MAX_LEN]


def _hf_id(sub):
    try:
        return auth.fetch_userinfo("t", _get=lambda u, t: {"sub": sub})["hf_id"]
    except auth.AuthError:
        return None


@SETTINGS
@given(a=CLAIM, b=CLAIM)
def test_two_different_subjects_are_never_one_account(a, b):
    """Nothing is truncated or folded into an id: two accepted subjects share an hf_id only
    when they are the same id, an integer and its decimal string included."""
    id_a, id_b = _hf_id(a), _hf_id(b)
    if id_a is not None and id_a == id_b:
        assert str(a) == str(b) and {type(a), type(b)} <= {str, int}


@SETTINGS
@given(state=TEXT, redirect_uri=TEXT, client_id=TEXT)
def test_authorize_url_round_trips_every_parameter(monkeypatch, state, redirect_uri, client_id):
    monkeypatch.setattr(config, "HF_CLIENT_ID", client_id)
    url = auth.authorize_url(state, redirect_uri)
    base, _, query = url.partition("?")
    assert base == auth.AUTHORIZE_URL
    assert up.parse_qs(query, keep_blank_values=True) == {
        "client_id": [client_id],
        "redirect_uri": [redirect_uri],
        "scope": [auth.SCOPE],
        "response_type": ["code"],
        "state": [state],
    }


class _Resp:
    def __init__(self, body: bytes):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@SETTINGS
@given(form=st.dictionaries(TEXT, TEXT, max_size=6), payload=JSON)
def test_post_form_sends_the_form_losslessly_and_returns_the_parsed_body(
    monkeypatch, form, payload
):
    seen = []

    def fake_urlopen(req, timeout):
        seen.append(req)
        return _Resp(json.dumps(payload).encode())

    monkeypatch.setattr(auth._req, "urlopen", fake_urlopen)
    assert auth._post_form("https://h.example/token", form) == payload
    (req,) = seen
    decoded = up.parse_qs(req.data.decode(), keep_blank_values=True)
    assert decoded == {k: [v] for k, v in form.items()}


@SETTINGS
@given(payload=JSON)
def test_get_json_returns_the_parsed_body(monkeypatch, payload):
    monkeypatch.setattr(
        auth._req, "urlopen", lambda req, timeout: _Resp(json.dumps(payload).encode())
    )
    assert auth._get_json("https://h.example/userinfo", "tok") == payload
