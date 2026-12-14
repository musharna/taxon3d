"""A non-ASCII admin token is a wrong token, not a server error.

`hmac.compare_digest` compares two `str` only when both are ASCII; anything else raises
`TypeError: comparing strings with non-ASCII characters is not supported`. Every admin check
handed it the presented token as a `str`, so one non-ASCII character in the `POST /admin/login`
form, the `X-Admin-Token` header or the `bio3d_admin` cookie turned a 401 (or the 404 a hidden
asset answers with) into a 500. Anyone can reach `/admin/login`. Found by the Hypothesis pass in
tests/test_property_fuzz.py.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app import config
from app.database import SessionLocal
from app.main import ADMIN_COOKIE, app
from app.models import ModelOutput
from app.seed import seed_all

NON_ASCII = ["\x80", "é", "tökén", "☃", config.ADMIN_TOKEN + "é"]


def setup_module(_module):
    seed_all(force=True)


@pytest.mark.parametrize("token", NON_ASCII)
def test_a_non_ascii_login_token_is_refused_not_a_server_error(token):
    c = TestClient(app)
    r = c.post("/admin/login", data={"token": token, "next": "/admin"}, follow_redirects=False)
    assert r.status_code == 401
    assert ADMIN_COOKIE not in r.cookies


def test_the_real_token_still_logs_in():
    c = TestClient(app)
    r = c.post(
        "/admin/login", data={"token": config.ADMIN_TOKEN, "next": "/admin"}, follow_redirects=False
    )
    assert r.status_code == 303 and ADMIN_COOKIE in r.cookies


@pytest.mark.parametrize("token", ["é", "\x80"])
def test_a_non_ascii_admin_header_is_refused_not_a_server_error(token):
    # A header arrives as bytes and Starlette decodes it as latin-1, so these bytes reach the
    # check as the same non-ASCII str a form field would.
    r = TestClient(app).post(
        "/api/categories",
        json={"slug": "never-created", "name": "x"},
        headers={"X-Admin-Token": token.encode("latin-1")},
    )
    assert r.status_code == 401


def test_the_real_admin_header_still_passes_the_check():
    r = TestClient(app).post(
        "/api/categories",
        json={"slug": "non-ascii-token-control", "name": "x"},
        headers={"X-Admin-Token": config.ADMIN_TOKEN},
    )
    assert r.status_code != 401


@pytest.fixture()
def hidden_output():
    with SessionLocal() as db:
        o = (
            db.query(ModelOutput)
            .filter(ModelOutput.asset_path.isnot(None), ModelOutput.asset_format == "glb")
            .first()
        )
        assert o is not None, "seed produced no GLB output"
        oid = o.id
        db.query(ModelOutput).filter(ModelOutput.id == oid).update(
            {"hidden_at": datetime(2026, 12, 14)}
        )
        db.commit()
        yield oid
        db.query(ModelOutput).filter(ModelOutput.id == oid).update({"hidden_at": None})
        db.commit()


def test_a_non_ascii_admin_cookie_on_a_hidden_asset_is_a_404(hidden_output):
    c = TestClient(app)
    cookie = f"{ADMIN_COOKIE}=\xe9".encode("latin-1")
    r = c.get(f"/media/o/{hidden_output}.glb", headers={"cookie": cookie})
    assert r.status_code == 404
    # positive control: the real cookie still opens the withheld asset
    c.cookies.set(ADMIN_COOKIE, config.ADMIN_TOKEN)
    assert c.get(f"/media/o/{hidden_output}.glb").status_code == 200
