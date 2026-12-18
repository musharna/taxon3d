"""Correctness of the admin form routes in `app/routes/admin.py`.

The create forms inserted their row and committed with nothing between the form and the
database's own constraints, so a slug that already existed, or a `category_id` / `task_id` /
`generator_id` naming no row, surfaced as an unhandled IntegrityError: a 500 with no word on
which field was wrong. `POST /admin/output` also wrote the upload to storage BEFORE the insert
that failed, so every such 500 left an orphan blob under `uploads/` that no row points at.

Each refusal below sits beside the request that must still succeed. The suite shares one
SQLite file, so every slug here is unique to the test that makes it.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import config
from app.database import SessionLocal
from app.main import ADMIN_COOKIE, app
from app.models import Category, Criterion, Generator, ModelOutput, OutputFlag, Task
from app.routes import admin as admin_routes

T = config.ADMIN_TOKEN

# A minimal PDB the ingest gate accepts (one ATOM record), so uploads need no trimesh fixture.
PDB = b"ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N\nEND\n"


def _client() -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


def _slug(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _uploads() -> set[Path]:
    d = Path(config.ASSET_DIR) / "uploads"
    return set(d.iterdir()) if d.is_dir() else set()


@pytest.fixture
def task_and_generator():
    """A real category, task and generator to point uploads at."""
    with SessionLocal() as db:
        cat = Category(slug=_slug("adm-cat"), name="Admin cat")
        db.add(cat)
        db.flush()
        task = Task(category_id=cat.id, title="Admin task", prompt="p")
        gen = Generator(slug=_slug("adm-gen"), name="Admin gen")
        db.add_all([task, gen])
        db.commit()
        return task.id, gen.id


# ------------------------------------------------------------------- duplicate slugs


@pytest.mark.parametrize(
    ("path", "model"),
    [
        ("/admin/category", Category),
        ("/admin/criterion", Criterion),
        ("/admin/generator", Generator),
    ],
)
def test_a_duplicate_slug_is_a_409_naming_it_not_a_500(path, model):
    c = _client()
    slug = _slug("dup")
    first = c.post(path, data={"token": T, "slug": slug, "name": "First"}, follow_redirects=False)
    # positive control: a fresh slug is created and redirects back to the admin page
    assert first.status_code == 303 and first.headers["location"] == "/admin"

    second = c.post(path, data={"token": T, "slug": slug, "name": "Second"}, follow_redirects=False)
    assert second.status_code == 409, second.text
    assert slug in second.json()["detail"]

    with SessionLocal() as db:
        rows = db.execute(select(model).where(model.slug == slug)).scalars().all()
        assert [r.name for r in rows] == ["First"]  # the original row is untouched


def test_an_integrity_error_that_is_not_the_slug_is_not_reported_as_one(monkeypatch):
    """The 409 is for a slug that exists. Any other constraint failure must not be relabelled
    as a duplicate: it propagates as the server error it is."""
    from sqlalchemy.exc import IntegrityError

    c = _client()

    def boom(self):  # noqa: ANN001
        raise IntegrityError("INSERT", {}, Exception("NOT NULL constraint failed: category.name"))

    monkeypatch.setattr("sqlalchemy.orm.Session.commit", boom)
    r = c.post(
        "/admin/category",
        data={"token": T, "slug": _slug("other"), "name": "X"},
        follow_redirects=False,
    )
    assert r.status_code == 500


# ------------------------------------------------------------------- unknown foreign keys


def test_a_task_with_an_unknown_category_is_a_400_not_a_500():
    c = _client()
    r = c.post(
        "/admin/task",
        data={"token": T, "category_id": 987654321, "title": "t", "prompt": "p"},
        follow_redirects=False,
    )
    assert r.status_code == 400, r.text
    assert "987654321" in r.json()["detail"]


def test_a_task_with_a_real_category_is_created():
    c = _client()
    with SessionLocal() as db:
        cat = Category(slug=_slug("task-cat"), name="c")
        db.add(cat)
        db.commit()
        cat_id = cat.id
    title = _slug("task-title")
    r = c.post(
        "/admin/task",
        data={"token": T, "category_id": cat_id, "title": title, "prompt": "p"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    with SessionLocal() as db:
        task = db.execute(select(Task).where(Task.title == title)).scalars().one()
        assert task.category_id == cat_id


@pytest.mark.parametrize("bad", ["task_id", "generator_id"])
def test_an_upload_naming_an_unknown_row_is_a_400_and_stores_nothing(bad, task_and_generator):
    task_id, gen_id = task_and_generator
    data = {"token": T, "task_id": task_id, "generator_id": gen_id}
    data[bad] = 987654321
    before = _uploads()
    r = _client().post(
        "/admin/output", data=data, files={"file": ("x.pdb", PDB)}, follow_redirects=False
    )
    assert r.status_code == 400, r.text
    assert "987654321" in r.json()["detail"] and bad in r.json()["detail"]
    assert _uploads() == before  # no orphan blob


def test_a_valid_upload_is_stored_and_registered(task_and_generator):
    task_id, gen_id = task_and_generator
    title = _slug("upload")
    before = _uploads()
    r = _client().post(
        "/admin/output",
        data={"token": T, "task_id": task_id, "generator_id": gen_id, "title": title},
        files={"file": ("Some Model.PDB", PDB)},
        follow_redirects=False,
    )
    assert r.status_code == 303 and r.headers["location"] == "/admin"
    new = _uploads() - before
    assert len(new) == 1
    (blob,) = new
    assert blob.suffix == ".pdb" and blob.read_bytes() == PDB
    with SessionLocal() as db:
        out = db.execute(select(ModelOutput).where(ModelOutput.title == title)).scalars().one()
        assert out.asset_path == f"uploads/{blob.name}"
        assert out.asset_format == "pdb"
        assert (out.task_id, out.generator_id) == (task_id, gen_id)


def test_an_upload_whose_insert_fails_stores_nothing(monkeypatch, task_and_generator):
    """The row is flushed before the blob is written, so a database refusal leaves no file."""
    from sqlalchemy.exc import IntegrityError

    task_id, gen_id = task_and_generator

    def boom(self, *a, **k):  # noqa: ANN001
        raise IntegrityError("INSERT", {}, Exception("refused"))

    monkeypatch.setattr("sqlalchemy.orm.Session.flush", boom)
    before = _uploads()
    r = _client().post(
        "/admin/output",
        data={"token": T, "task_id": task_id, "generator_id": gen_id},
        files={"file": ("x.pdb", PDB)},
        follow_redirects=False,
    )
    assert r.status_code == 500
    assert _uploads() == before


@pytest.mark.parametrize(
    "filename", ["x.exe", "noextension", "x.", "x.pdb\x00", "a.b/c", "x.pdb/../y"]
)
def test_an_upload_with_an_unsupported_extension_is_a_400(filename, task_and_generator):
    task_id, gen_id = task_and_generator
    before = _uploads()
    r = _client().post(
        "/admin/output",
        data={"token": T, "task_id": task_id, "generator_id": gen_id},
        files={"file": (filename, PDB)},
        follow_redirects=False,
    )
    assert r.status_code == 400, (filename, r.status_code, r.text)
    assert _uploads() == before


# ------------------------------------------------------------------- token gates


@pytest.mark.parametrize(
    ("path", "data"),
    [
        ("/admin/category", {"slug": "s", "name": "n"}),
        ("/admin/criterion", {"slug": "s", "name": "n"}),
        ("/admin/generator", {"slug": "s", "name": "n"}),
        ("/admin/task", {"category_id": 1, "title": "t", "prompt": "p"}),
        ("/admin/recompute", {}),
        ("/admin/recompute_judge", {}),
        ("/admin/rescore", {}),
    ],
)
def test_every_form_route_refuses_a_wrong_token(path, data):
    r = _client().post(path, data={"token": "wrong", **data}, follow_redirects=False)
    assert r.status_code == 401


def test_the_upload_route_refuses_a_wrong_token_before_storing(task_and_generator):
    task_id, gen_id = task_and_generator
    before = _uploads()
    r = _client().post(
        "/admin/output",
        data={"token": "wrong", "task_id": task_id, "generator_id": gen_id},
        files={"file": ("x.pdb", PDB)},
        follow_redirects=False,
    )
    assert r.status_code == 401 and _uploads() == before


def test_recompute_routes_return_the_service_detail(monkeypatch):
    from app import recon_service, service, structure_service

    monkeypatch.setattr(service, "recompute_all", lambda db: {"n": 1})
    seen = {}

    def judge(db, view_condition):  # noqa: ANN001
        seen["vc"] = view_condition
        return {"vc": view_condition}

    monkeypatch.setattr(service, "recompute_judge_all", judge)
    monkeypatch.setattr(recon_service, "rescore_all", lambda db: {"recon": 2})
    monkeypatch.setattr(structure_service, "rescore_all", lambda db: {"organ": 3})
    c = _client()
    assert c.post("/admin/recompute", data={"token": T}).json() == {
        "status": "recomputed",
        "detail": {"n": 1},
    }
    assert c.post("/admin/recompute_judge", data={"token": T}).json()["detail"] == {"vc": "multi4"}
    r = c.post("/admin/recompute_judge", data={"token": T, "view_condition": "single"})
    assert r.json()["detail"] == {"vc": "single"} and seen["vc"] == "single"
    assert c.post("/admin/rescore", data={"token": T}).json() == {
        "status": "rescored",
        "detail": {"recon": 2},
        "organ": {"organ": 3},
    }


def test_admin_token_of_prefers_the_explicit_token_then_the_cookie():
    from starlette.requests import Request

    def req(cookie: str | None) -> Request:
        headers = [(b"cookie", f"{ADMIN_COOKIE}={cookie}".encode())] if cookie else []
        return Request({"type": "http", "headers": headers})

    assert admin_routes._admin_token_of(req("from-cookie"), "explicit") == "explicit"
    assert admin_routes._admin_token_of(req("from-cookie"), "") == "from-cookie"
    assert admin_routes._admin_token_of(req("from-cookie"), None) == "from-cookie"
    assert admin_routes._admin_token_of(req(None), "") is None


def test_login_cookie_is_httponly_strict_and_secure_only_over_https():
    c = TestClient(app)
    r = c.post("/admin/login", data={"token": T}, follow_redirects=False)
    sc = r.headers["set-cookie"].lower()
    assert "httponly" in sc and "samesite=strict" in sc and "max-age=28800" in sc
    assert "secure" not in sc
    s = TestClient(app, base_url="https://testserver")
    sc = s.post("/admin/login", data={"token": T}, follow_redirects=False).headers["set-cookie"]
    assert "secure" in sc.lower()


def test_login_honours_each_allowed_next():
    for nxt in ("/admin", "/admin/moderation"):
        r = TestClient(app).post(
            "/admin/login", data={"token": T, "next": nxt}, follow_redirects=False
        )
        assert r.status_code == 303 and r.headers["location"] == nxt


# ------------------------------------------------------------------- moderation


def _logged_in() -> TestClient:
    c = TestClient(app, raise_server_exceptions=False)
    assert c.post("/admin/login", data={"token": T}, follow_redirects=False).status_code == 303
    return c


def _flagged_output(task_id: int, gen_id: int) -> int:
    with SessionLocal() as db:
        out = ModelOutput(task_id=task_id, generator_id=gen_id, asset_path="x/flagged.glb")
        db.add(out)
        db.flush()
        db.add_all(
            [
                OutputFlag(output_id=out.id, session_id="s1"),
                OutputFlag(output_id=out.id, session_id="s1"),
                OutputFlag(output_id=out.id, session_id="s2"),
            ]
        )
        db.commit()
        return out.id


def test_moderation_lists_a_flagged_output_once_with_its_distinct_count(task_and_generator):
    oid = _flagged_output(*task_and_generator)
    r = _logged_in().get("/admin/moderation")
    assert r.status_code == 200
    assert r.text.count(f"/admin/outputs/{oid}/hide") == 1


def test_hide_is_idempotent_and_restore_clears_it(task_and_generator):
    oid = _flagged_output(*task_and_generator)
    c = _logged_in()
    assert c.post(f"/admin/outputs/{oid}/hide", follow_redirects=False).status_code == 303
    with SessionLocal() as db:
        first = db.get(ModelOutput, oid).hidden_at
    assert first is not None
    assert c.post(f"/admin/outputs/{oid}/hide", follow_redirects=False).status_code == 303
    with SessionLocal() as db:
        assert db.get(ModelOutput, oid).hidden_at == first  # the first hide time is kept
    assert c.post(f"/admin/outputs/{oid}/restore", follow_redirects=False).status_code == 303
    with SessionLocal() as db:
        assert db.get(ModelOutput, oid).hidden_at is None


@pytest.mark.parametrize("action", ["hide", "restore"])
def test_hide_and_restore_of_an_unknown_output_are_404(action):
    c = _logged_in()
    assert c.post(f"/admin/outputs/987654321/{action}", follow_redirects=False).status_code == 404
    # and a wrong token is refused before the lookup
    r = TestClient(app).post(
        f"/admin/outputs/987654321/{action}", data={"token": "wrong"}, follow_redirects=False
    )
    assert r.status_code == 401


# ------------------------------------------------------------------- ids no row can have

# Beyond 64 bits the sqlite3 driver raises OverflowError binding the parameter, so an id from a
# path or form reached the database and came back as a 500 on every route that looks one up.
_TOO_BIG = [2**63, 2**70, -(2**63) - 1]


@pytest.mark.parametrize("big", _TOO_BIG)
@pytest.mark.parametrize(
    "path",
    [
        "/admin/outputs/{}/hide",
        "/admin/outputs/{}/restore",
        "/admin/submissions/{}/approve",
        "/admin/submissions/{}/reject",
    ],
)
def test_an_id_past_the_database_range_is_refused_not_a_500(path, big):
    r = _logged_in().post(path.format(big), follow_redirects=False)
    assert r.status_code == 422, r.text
    # positive control: an in-range id that names nothing is still the route's own refusal
    r = _logged_in().post(path.format(987654321), follow_redirects=False)
    assert r.status_code in (400, 404)


@pytest.mark.parametrize("big", _TOO_BIG)
def test_a_task_form_id_past_the_database_range_is_refused_not_a_500(big):
    r = _client().post(
        "/admin/task",
        data={"token": T, "category_id": big, "title": "t", "prompt": "p"},
        follow_redirects=False,
    )
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("big", _TOO_BIG)
@pytest.mark.parametrize("field", ["task_id", "generator_id"])
def test_an_upload_id_past_the_database_range_is_refused_not_a_500(field, big, task_and_generator):
    task_id, gen_id = task_and_generator
    data = {"token": T, "task_id": task_id, "generator_id": gen_id, field: big}
    before = _uploads()
    r = _client().post(
        "/admin/output", data=data, files={"file": ("x.pdb", PDB)}, follow_redirects=False
    )
    assert r.status_code == 422, r.text
    assert _uploads() == before
