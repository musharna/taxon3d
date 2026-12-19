"""Hugging Face OAuth2/OIDC helpers. Pure + injectable HTTP so tests never hit the network."""

from __future__ import annotations

import json as _json
import secrets
import urllib.parse as _url
import urllib.request as _req

from . import config

AUTHORIZE_URL = "https://huggingface.co/oauth/authorize"
TOKEN_URL = "https://huggingface.co/oauth/token"
USERINFO_URL = "https://huggingface.co/oauth/userinfo"
SCOPE = "openid profile"

#: Widths of `user.hf_id` and `user.username` (app/models.py). SQLite ignores a VARCHAR width and
#: Postgres refuses a longer value, so the provider's claims are held to them here.
HF_ID_MAX_LEN = 64
USERNAME_MAX_LEN = 128


class AuthError(RuntimeError):
    """OAuth exchange/userinfo failure (network, provider error, or malformed response).

    `summary` is the text that is safe to log, and it is what /auth/callback logs. It is the message
    itself unless the message quotes a provider response: that body can hold another token
    (`refresh_token`, `id_token`) or the user's personal data, so its summary names only the
    body's shape (see `_shape`)."""

    def __init__(self, message: str, *, summary: str | None = None):
        super().__init__(message)
        self.summary = message if summary is None else summary


def _shape(res) -> str:
    """A provider response described without any of its values: its JSON type, and for an object
    its key names (which say what came back instead, e.g. `error`)."""
    if isinstance(res, dict):
        return f"an object with keys {sorted(map(str, res))}"
    return f"a JSON {type(res).__name__}" if res is not None else "null"


def _login_enabled() -> bool:
    return bool(config.HF_CLIENT_ID and config.HF_CLIENT_SECRET)


# Import-time snapshot, kept for compatibility; nothing in app/ reads it. Routes call
# _login_enabled() on each request, so a config change made after import is seen there.
LOGIN_ENABLED = _login_enabled()


def new_state() -> str:
    return secrets.token_urlsafe(24)


def authorize_url(state: str, redirect_uri: str) -> str:
    q = _url.urlencode(
        {
            "client_id": config.HF_CLIENT_ID,
            "redirect_uri": redirect_uri,
            "scope": SCOPE,
            "response_type": "code",
            "state": state,
        }
    )
    return f"{AUTHORIZE_URL}?{q}"


def _post_form(url: str, data: dict) -> dict:
    body = _url.urlencode(data).encode()
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    with _req.urlopen(_req.Request(url, data=body, headers=headers), timeout=10) as r:  # nosec B310 - url is one of the https huggingface.co OAuth constants above
        return _json.loads(r.read().decode())


def _get_json(url: str, access_token: str) -> dict:
    headers = {"Authorization": f"Bearer {access_token}"}
    with _req.urlopen(_req.Request(url, headers=headers), timeout=10) as r:  # nosec B310 - url is one of the https huggingface.co OAuth constants above
        return _json.loads(r.read().decode())


def exchange_code(code: str, redirect_uri: str, *, _post=_post_form) -> str:
    try:
        res = _post(
            TOKEN_URL,
            {
                "client_id": config.HF_CLIENT_ID,
                "client_secret": config.HF_CLIENT_SECRET,
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
            },
        )
    except Exception as e:  # noqa: BLE001
        raise AuthError(f"token exchange failed: {e}") from e
    token = res.get("access_token") if isinstance(res, dict) else None
    if not isinstance(token, str) or not token:
        raise AuthError(
            f"token endpoint returned no access_token: {res!r}",
            summary=f"token endpoint returned no access_token: got {_shape(res)}",
        )
    return token


def _is_subject(sub) -> bool:
    """An OIDC `sub` is a string; an integer is accepted too. Any other JSON value (a bool, a
    float, a list, an object) would be stringified into an account id, and `str(True)` is the
    same id for every user it is returned for."""
    if isinstance(sub, bool) or not isinstance(sub, (str, int)):
        return False
    return bool(sub)


def fetch_userinfo(access_token: str, *, _get=_get_json) -> dict:
    try:
        res = _get(USERINFO_URL, access_token)
    except Exception as e:  # noqa: BLE001
        raise AuthError(f"userinfo failed: {e}") from e
    if not isinstance(res, dict) or not _is_subject(res.get("sub")):
        raise AuthError(
            f"userinfo missing sub: {res!r}",
            summary=f"userinfo missing sub: got {_shape(res)}",
        )
    hf_id = str(res["sub"])
    if len(hf_id) > HF_ID_MAX_LEN:
        # never cut an identity: two long subjects sharing a prefix would become one account
        raise AuthError(
            f"userinfo sub is {len(hf_id)} characters, longer than the {HF_ID_MAX_LEN} "
            "an account id can hold"
        )
    # The username is a display label: a claim that is not a string is skipped, not fatal, and
    # a long one is cut to the column rather than refusing the login.
    username = next(
        (v for v in (res.get("preferred_username"), res.get("name")) if isinstance(v, str) and v),
        "",
    )
    return {"hf_id": hf_id, "username": username[:USERNAME_MAX_LEN]}
