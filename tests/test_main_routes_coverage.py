"""`app/main.py` paths no other test reached: the auth callback's error and returning-user
branches, logout, the middleware's documented fallbacks, the kingdom gate on every gated page,
the kingdom-with-category board read, the 503 JSON answer, the task catalog's "Multiple" label,
the trait page without a rubric, and stray entries in the releases directory.

Every external call is replaced: OAuth exchange/userinfo are stubbed, nothing reaches a network.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app import auth, config, main, service
from app.database import SessionLocal
from app.main import SESSION_COOKIE, app
from app.models import (
    Category,
    Criterion,
    Generator,
    ModelOutput,
    Task,
    User,
    VoterSession,
)

client = TestClient(app)


def _tag() -> str:
    return uuid.uuid4().hex[:8]


@pytest.fixture()
def captured(monkeypatch):
    """Record the (template, context) each route renders, so assertions read the values the
    route computed rather than scraping HTML."""
    seen: list[tuple[str, dict]] = []
    real = main.templates.TemplateResponse

    def wrapper(request, name, context=None, *a, **k):
        seen.append((name, dict(context or {})))
        return real(request, name, context, *a, **k)

    monkeypatch.setattr(main.templates, "TemplateResponse", wrapper)
    return seen


def _ctx(seen, template: str) -> dict:
    return [ctx for name, ctx in seen if name == template][-1]


# ------------------------------------------------------------------ OAuth callback + logout


@pytest.fixture()
def oauth(monkeypatch):
    monkeypatch.setattr(config, "HF_CLIENT_ID", "cid")
    monkeypatch.setattr(config, "HF_CLIENT_SECRET", "sec")
    monkeypatch.setattr(auth, "exchange_code", lambda code, ru, **k: "tok")


def _callback(sid: str):
    c = TestClient(app, cookies={SESSION_COOKIE: sid, "bio3d_oauth_state": "st"})
    return c.get("/auth/callback?code=abc&state=st", follow_redirects=False)


def test_callback_auth_error_redirects_and_links_nothing(oauth, monkeypatch):
    def refuse(tok, **k):
        raise auth.AuthError("userinfo refused")

    monkeypatch.setattr(auth, "fetch_userinfo", refuse)
    sid = uuid.uuid4().hex
    r = _callback(sid)
    assert r.status_code == 302 and r.headers["location"] == "/?login=error"
    assert 'bio3d_oauth_state=""' in r.headers["set-cookie"]  # the state cookie is cleared
    with SessionLocal() as db:
        assert db.get(VoterSession, sid) is None


def test_callback_for_a_returning_user_renames_and_links_the_existing_row(oauth, monkeypatch):
    hf_id = f"hf-cov-{_tag()}"
    with SessionLocal() as db:
        db.add(User(hf_id=hf_id, username="old-name"))
        db.commit()
    monkeypatch.setattr(
        auth, "fetch_userinfo", lambda tok, **k: {"hf_id": hf_id, "username": "new-name"}
    )
    sid = uuid.uuid4().hex
    r = _callback(sid)
    assert r.headers["location"] == "/?login=ok"
    with SessionLocal() as db:
        users = db.execute(select(User).where(User.hf_id == hf_id)).scalars().all()
        assert [u.username for u in users] == ["new-name"]
        assert db.get(VoterSession, sid).user_id == users[0].id


def test_logout_unlinks_the_session_and_is_harmless_without_one():
    sid = uuid.uuid4().hex
    with SessionLocal() as db:
        u = User(hf_id=f"hf-cov-{_tag()}", username="u")
        db.add(u)
        db.flush()
        db.add(VoterSession(session_id=sid, user_id=u.id))
        db.commit()
    c = TestClient(app, cookies={SESSION_COOKIE: sid})
    r = c.post("/auth/logout", follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"] == "/"
    with SessionLocal() as db:
        assert db.get(VoterSession, sid).user_id is None
    # A session the database has never seen: still a plain redirect, and nothing is created.
    other = uuid.uuid4().hex
    r = TestClient(app, cookies={SESSION_COOKIE: other}).post(
        "/auth/logout", follow_redirects=False
    )
    assert r.status_code == 302
    with SessionLocal() as db:
        assert db.get(VoterSession, other) is None


# ------------------------------------------------------------------ middleware fallbacks


def test_a_page_renders_when_the_middleware_lookups_fail(monkeypatch, captured):
    """The user lookup and the kingdom stats strip are documented as never breaking a page. A
    page that needs no database must still render with both left at None."""
    import app.database as database

    def down():
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(database, "SessionLocal", down)
    r = client.get("/terms")
    assert r.status_code == 200
    assert [name for name, _ in captured] == ["terms.html"]


# ------------------------------------------------------------------ the kingdom gate

_GATED = [
    "/models",
    "/organisms",
    "/dataset",
    "/coverage",
    "/significance",
    "/difficulty",
    "/tasks",
]


@pytest.mark.parametrize("path", _GATED)
def test_every_gated_page_answers_with_the_roadmap(monkeypatch, path):
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    monkeypatch.setattr(main, "_roadmap_or_none", lambda request, db: HTMLResponse("ROADMAP-X"))
    r = client.get(path)
    assert (r.status_code, r.text) == (200, "ROADMAP-X")


def test_model_and_organism_pages_answer_with_the_roadmap(monkeypatch):
    monkeypatch.setattr(main, "_roadmap_or_none", lambda request, db: HTMLResponse("ROADMAP-X"))
    # Checked before the slug is looked up: an unknown slug under a gated kingdom is the roadmap.
    assert client.get("/models/no-such-model").text == "ROADMAP-X"
    assert client.get("/organisms/no-such-organism").text == "ROADMAP-X"


def test_significance_under_a_kingdom_scopes_by_its_categories(monkeypatch):
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    monkeypatch.setattr(main, "_roadmap_or_none", lambda request, db: None)
    calls = []
    real = service.compute_significance

    def spy(db, criterion, category_id=None, **kw):
        calls.append((category_id, kw))
        return real(db, criterion, category_id, **kw)

    monkeypatch.setattr(service, "compute_significance", spy)
    # Its own client: `?kingdom=` sets a preference cookie that would scope later tests.
    r = TestClient(app).get("/significance?kingdom=plants")
    assert r.status_code == 200
    (category_id, kw) = calls[-1]
    assert category_id is None and isinstance(kw["category_ids"], set)
    assert kw["rated_only"] is True


# ------------------------------------------------------------------ kingdom board with a category


def test_kingdom_board_with_a_category_skips_the_whole_kingdom_cache(monkeypatch):
    tag = _tag()
    with SessionLocal() as db:
        if db.execute(select(Criterion).where(Criterion.slug == "overall")).first() is None:
            db.add(Criterion(slug="overall", name="Overall"))
        db.add(Category(slug=f"cov-{tag}", name="C"))
        db.commit()
    cached, live = [], []
    monkeypatch.setattr(
        service, "cached_kingdom_leaderboard_rows", lambda *a: cached.append(a) or []
    )
    monkeypatch.setattr(service, "kingdom_leaderboard_rows", lambda *a: live.append(a) or [])
    with SessionLocal() as db:
        assert main._leaderboard_rows(db, "overall", f"cov-{tag}", None, "plants") == []
        assert cached == [] and len(live) == 1
        # Positive control: without a category the cache is read first.
        main._leaderboard_rows(db, "overall", "all", None, "plants")
        assert len(cached) == 1


# ------------------------------------------------------------------ 503 answers


def test_a_database_outage_on_an_api_path_is_a_json_503(monkeypatch):
    def down(*a, **k):
        raise OperationalError("SELECT", {}, Exception("connection refused"))

    monkeypatch.setattr(main, "_leaderboard_rows", down)
    r = TestClient(app, raise_server_exceptions=False).get("/api/leaderboard")
    assert r.status_code == 503
    assert r.json() == {"error": "database-unavailable", "detail": "Temporarily unavailable."}


def test_a_database_outage_on_a_page_asking_for_json_is_a_json_503(monkeypatch):
    def down(*a, **k):
        raise OperationalError("SELECT", {}, Exception("connection refused"))

    monkeypatch.setattr(main, "_leaderboard_rows", down)
    c = TestClient(app, raise_server_exceptions=False)
    r = c.get("/leaderboard", headers={"Accept": "application/json"})
    assert r.status_code == 503 and r.json()["error"] == "database-unavailable"
    page = c.get("/leaderboard")
    assert page.status_code == 503 and "temporarily unavailable" in page.text.lower()


# ------------------------------------------------------------------ task catalog labels


def test_a_task_attempted_by_two_methods_is_labelled_multiple(captured):
    tag = _tag()
    with SessionLocal() as db:
        cat = Category(slug=f"cov-{tag}", name="C")
        db.add(cat)
        db.flush()
        task = Task(category_id=cat.id, title=f"Covtask {tag}", prompt="p")
        one = Task(category_id=cat.id, title=f"Covsolo {tag}", prompt="p")
        g1 = Generator(slug=f"cov-a-{tag}", name="A", paradigm="image_recon")
        g2 = Generator(slug=f"cov-b-{tag}", name="B", paradigm="text_native")
        db.add_all([task, one, g1, g2])
        db.flush()
        db.add_all(
            [
                ModelOutput(task_id=task.id, generator_id=g1.id, asset_path="a.glb"),
                ModelOutput(task_id=task.id, generator_id=g2.id, asset_path="b.glb"),
                ModelOutput(task_id=one.id, generator_id=g1.id, asset_path="c.glb"),
            ]
        )
        db.commit()
    assert client.get("/tasks").status_code == 200
    rows = {r["title"]: r for r in _ctx(captured, "tasks.html")["tasks"]}
    assert rows[f"Covtask {tag}"]["paradigm"] == "Multiple"
    assert rows[f"Covtask {tag}"]["n_outputs"] == 2
    assert rows[f"Covsolo {tag}"]["paradigm"] != "Multiple"  # positive control


# ------------------------------------------------------------------ trait page without a rubric


def test_trait_page_without_a_rubric_renders_unmatched_verdicts(monkeypatch, captured):
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    tag = _tag()
    with SessionLocal() as db:
        cat = Category(slug=f"cov-{tag}", name="C")
        db.add(cat)
        db.flush()
        task = Task(category_id=cat.id, title=f"cov-{tag}", prompt="p")
        gen = Generator(slug=f"cov-{tag}", name="G")
        db.add_all([task, gen])
        db.flush()
        out = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path="x.glb")
        db.add(out)
        db.commit()
        oid = out.id
    r = client.get(f"/trait/{oid}")
    assert r.status_code == 200
    ctx = _ctx(captured, "trait_scorecard.html")
    assert (ctx["taxon"], ctx["rows"], ctx["score"]) == (None, [], None)


# ------------------------------------------------------------------ releases directory


def test_dataset_ignores_files_and_directories_without_a_version(tmp_path, monkeypatch, captured):
    root = tmp_path / "releases"
    (root / "2026.10-v1").mkdir(parents=True)
    (root / "2026.10-v1" / "VERSION").write_text("2026.10-v1\n")
    (root / "2026.11-v1").mkdir()  # a cut that never finished: no VERSION
    (root / "2026.12-v1.tar.gz").write_text("not a directory")
    monkeypatch.setattr(config, "RELEASES_DIR", root)
    assert client.get("/dataset").status_code == 200
    assert _ctx(captured, "dataset.html")["releases"] == [
        {"version": "2026.10-v1", "version_text": "2026.10-v1\n"}
    ]
