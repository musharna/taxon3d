"""Hypothesis properties of `app/routes/admin.py`.

Each test states an invariant the module documents and lets Hypothesis search for an input that
breaks it: the token check is total and agrees with plain equality, `next` never leaves the admin
allowlist, a create form never answers 500 for any slug and refuses its own duplicate, an upload
either registers a renderable format under `uploads/` or stores nothing, and an id no row can
have is refused rather than crashing the driver. Derandomized, bounded and with no example
database, so every run is the same run. Nothing touches a GPU, Blender or the network.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app import config, integrity
from app.database import SessionLocal
from app.ingest import ALLOWED_FORMATS
from app.main import ADMIN_COOKIE, app
from app.models import Category, Generator, ModelOutput, Task
from app.routes import admin as admin_routes

T = config.ADMIN_TOKEN
PDB = b"ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N\nEND\n"


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


# Text a form body can carry: every code point but a lone surrogate, which no UTF-8 body encodes.
_slug_text = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=30)

# Every code point, lone surrogates included: a `str` from a form, header or cookie can hold one.
_any_text = st.text(alphabet=st.characters(blacklist_categories=()), max_size=40)


def _client() -> TestClient:
    integrity.reset_rate_limits()
    return TestClient(app, raise_server_exceptions=False)


def _uploads() -> set[Path]:
    d = Path(config.ASSET_DIR) / "uploads"
    return set(d.iterdir()) if d.is_dir() else set()


# ------------------------------------------------------------------- the token check


@_settings(300)
@given(
    st.one_of(
        _any_text,
        st.just(T),
        st.builds(lambda a, b: a + T + b, _any_text, _any_text),
        st.integers(0, len(T)).map(lambda i: T[:i]),
        st.none(),
    )
)
def test_is_admin_token_is_total_and_agrees_with_equality(token):
    assert admin_routes.is_admin_token(token) is (token == T)


@_settings(100)
@given(_any_text)
def test_require_admin_refuses_exactly_the_wrong_tokens(token):
    try:
        admin_routes._require_admin(token)
        ok = True
    except admin_routes.HTTPException as exc:
        assert exc.status_code == 401
        ok = False
    assert ok is (token == T)


# ------------------------------------------------------------------- the login redirect


@_settings(60)
@given(st.one_of(st.sampled_from(["/admin", "/admin/moderation", "/admin/", "//evil"]), _slug_text))
def test_login_next_never_leaves_the_admin_allowlist(nxt):
    r = _client().post("/admin/login", data={"token": T, "next": nxt}, follow_redirects=False)
    if r.status_code == 422:  # a value the form layer itself cannot carry (e.g. empty)
        return
    assert r.status_code == 303
    loc = r.headers["location"]
    assert loc in admin_routes._ADMIN_NEXT_ALLOWED
    assert loc == (nxt if nxt in admin_routes._ADMIN_NEXT_ALLOWED else "/admin")
    assert ADMIN_COOKIE in r.cookies


# ------------------------------------------------------------------- the create forms


@_settings(40)
@given(_slug_text, st.sampled_from(["/admin/category", "/admin/criterion", "/admin/generator"]))
def test_a_create_form_never_500s_and_refuses_its_own_duplicate(text, path):
    slug = f"{uuid.uuid4().hex[:8]}{text}"  # unique per example: the suite shares one DB
    c = _client()
    first = c.post(path, data={"token": T, "slug": slug, "name": "n"}, follow_redirects=False)
    assert first.status_code == 303, (slug, first.status_code, first.text)
    again = c.post(path, data={"token": T, "slug": slug, "name": "m"}, follow_redirects=False)
    assert again.status_code == 409 and repr(slug) in again.json()["detail"]


# ------------------------------------------------------------------- the upload


def _task_and_generator() -> tuple[int, int]:
    with SessionLocal() as db:
        cat = Category(slug=f"prop-cat-{uuid.uuid4().hex}", name="c")
        db.add(cat)
        db.flush()
        task = Task(category_id=cat.id, title="prop task", prompt="p")
        gen = Generator(slug=f"prop-gen-{uuid.uuid4().hex}", name="g")
        db.add_all([task, gen])
        db.commit()
        return task.id, gen.id


_TASK_GEN: list[tuple[int, int]] = []


def _ids() -> tuple[int, int]:
    if not _TASK_GEN:
        _TASK_GEN.append(_task_and_generator())
    return _TASK_GEN[0]


@_settings(60)
@given(
    st.one_of(
        st.builds(lambda a, b: f"{a}.{b}", _slug_text, st.sampled_from(sorted(ALLOWED_FORMATS))),
        st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=30),
    )
)
def test_an_upload_registers_a_renderable_format_or_stores_nothing(filename):
    task_id, gen_id = _ids()
    title = uuid.uuid4().hex
    before = _uploads()
    r = _client().post(
        "/admin/output",
        data={"token": T, "task_id": task_id, "generator_id": gen_id, "title": title},
        files={"file": (filename, PDB)},
        follow_redirects=False,
    )
    # An empty filename sends the part as a plain field, which FastAPI refuses as not a file.
    assert r.status_code in ((303, 400) if filename else (422,)), (filename, r.status_code, r.text)
    new = _uploads() - before
    with SessionLocal() as db:
        rows = db.execute(select(ModelOutput).where(ModelOutput.title == title)).scalars().all()
    if r.status_code != 303:
        assert new == set() and rows == []
        return
    (blob,) = new
    (row,) = rows
    assert row.asset_format in ALLOWED_FORMATS
    assert re.fullmatch(r"uploads/[0-9a-f]{32}\.[a-z]+", row.asset_path)
    assert row.asset_path == f"uploads/{blob.name}" and blob.read_bytes() == PDB


# ------------------------------------------------------------------- ids


@_settings(60)
@given(st.integers(min_value=-(2**80), max_value=2**80))
def test_hide_takes_any_integer_id_without_a_server_error(oid):
    c = _client()
    r = c.post(f"/admin/outputs/{oid}/hide", data={"token": T}, follow_redirects=False)
    if not admin_routes._DB_ID_MIN <= oid <= admin_routes._DB_ID_MAX:
        assert r.status_code == 422
    else:
        assert r.status_code in (303, 404)


@_settings(60)
@given(st.integers(min_value=-(2**80), max_value=2**80))
def test_a_task_form_takes_any_category_id_without_a_server_error(cat_id):
    r = _client().post(
        "/admin/task",
        data={"token": T, "category_id": cat_id, "title": "t", "prompt": "p"},
        follow_redirects=False,
    )
    with SessionLocal() as db:
        exists = 0 < cat_id <= admin_routes._DB_ID_MAX and db.get(Category, cat_id) is not None
    if not admin_routes._DB_ID_MIN <= cat_id <= admin_routes._DB_ID_MAX:
        assert r.status_code == 422
    else:
        assert r.status_code == (303 if exists else 400)
