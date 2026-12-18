"""Regression tests for app/routes/research.py, one per defect the 2026-12-15 module review found.

Each defect test sits beside a positive control that the valid path still works. Nothing here
touches a GPU, Blender, a subprocess or the network: the routes run in-process through
TestClient, captcha is off (config default), and storage is the suite's temp directory.
"""

from __future__ import annotations

import json
import re
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app import config, integrity
from app.assets_gen import build_asset
from app.database import SessionLocal, get_db
from app.main import app
from app.models import (
    Base,
    Category,
    Generator,
    Metric,
    ModelOutput,
    ReconTask,
    Submission,
    Task,
    TraitRubric,
)
from app.routes import research
from app.seed import seed_all

client = TestClient(app)
AUTH = {"X-Admin-Token": "test-token"}


def setup_module(_module):
    seed_all(force=True)


def _glb(seed: int) -> bytes:
    p = Path(tempfile.mkdtemp(prefix="bio3d_research_")) / "x.glb"
    build_asset("flower", seed, p)
    return p.read_bytes()


def _n_outputs_for(slug: str) -> int:
    with SessionLocal() as db:
        return db.execute(
            select(func.count(ModelOutput.id))
            .join(Generator, Generator.id == ModelOutput.generator_id)
            .where(Generator.slug == slug)
        ).scalar_one()


def _n_submissions_for(slug: str) -> int:
    with SessionLocal() as db:
        return db.execute(
            select(func.count(Submission.id)).where(Submission.generator_slug == slug)
        ).scalar_one()


# --------------------------------------------------------------------------- meta the app can't
# serve back. json.loads accepts NaN, Infinity, 1e999 (an inf float), a lone-surrogate escape and,
# above 4300 digits, raises a plain ValueError (not JSONDecodeError). Starlette renders every JSON
# response with allow_nan=False and encodes it as UTF-8, so the first three were stored and then
# could not be served: /api/outputs committed the output and answered 500, and so did every retry
# (the dedup hit serves the same meta). The fourth was an uncaught 500 on both routes.

UNSERVABLE_META = {
    "nan": '{"loss": NaN}',
    "infinity": '{"loss": -Infinity}',
    "overflow": '{"loss": 1e999}',
    "lone_surrogate": '{"note": "\\ud800"}',
    "huge_int": '{"seed": ' + "1" * 5000 + "}",
    # Parses and dumps in C, but FastAPI's jsonable_encoder recurses in Python and overflows.
    "deep": '{"tree": ' + "[" * 5000 + "]" * 5000 + "}",
}


@pytest.mark.parametrize("meta", list(UNSERVABLE_META.values()), ids=list(UNSERVABLE_META))
def test_register_output_refuses_meta_it_cannot_serve_and_stores_nothing(meta):
    slug = f"rr-out-{uuid.uuid4().hex[:8]}"
    r = TestClient(app, raise_server_exceptions=False).post(
        "/api/outputs",
        headers=AUTH,
        data={"task_id": "1", "generator_slug": slug, "meta": meta},
        files={"file": ("x.glb", _glb(901), "model/gltf-binary")},
    )
    assert r.status_code == 400, r.text
    assert r.json()["detail"].startswith("meta must be valid JSON")
    assert _n_outputs_for(slug) == 0


def test_register_output_serves_back_finite_unicode_meta():
    """Positive control: non-ASCII text, a large-but-legal int and a float all round-trip."""
    slug = f"rr-out-{uuid.uuid4().hex[:8]}"
    meta = '{"note": "Rosa × damascena 🌹", "seed": ' + "9" * 300 + ', "loss": 0.25}'
    r = client.post(
        "/api/outputs",
        headers=AUTH,
        data={"task_id": "1", "generator_slug": slug, "meta": meta},
        files={"file": ("x.glb", _glb(902), "model/gltf-binary")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["created"] is True
    assert body["meta"]["note"] == "Rosa × damascena 🌹"
    assert body["meta"]["seed"] == int("9" * 300)
    assert body["meta"]["loss"] == 0.25
    assert _n_outputs_for(slug) == 1


def test_register_output_serves_back_meta_nested_to_the_documented_limit():
    """Positive control for the depth cap: an object `MAX_JSON_DEPTH` deep is stored and served."""
    slug = f"rr-out-{uuid.uuid4().hex[:8]}"
    inner = research.MAX_JSON_DEPTH - 1  # the object itself is one level
    meta = '{"tree": ' + "[" * inner + "]" * inner + "}"
    r = client.post(
        "/api/outputs",
        headers=AUTH,
        data={"task_id": "1", "generator_slug": slug, "meta": meta},
        files={"file": ("x.glb", _glb(905), "model/gltf-binary")},
    )
    assert r.status_code == 200, r.text[:200]
    assert r.json()["meta"]["tree"] == json.loads(meta)["tree"]
    too_deep = '{"tree": ' + "[" * (inner + 1) + "]" * (inner + 1) + "}"
    r = client.post(
        "/api/outputs",
        headers=AUTH,
        data={"task_id": "1", "generator_slug": slug, "meta": too_deep},
        files={"file": ("x.glb", _glb(906), "model/gltf-binary")},
    )
    assert r.status_code == 400
    assert r.json()["detail"] == (
        f"meta must be valid JSON: nested deeper than {research.MAX_JSON_DEPTH} levels"
    )


@pytest.mark.parametrize("meta", list(UNSERVABLE_META.values()), ids=list(UNSERVABLE_META))
def test_submit_refuses_meta_it_cannot_serve_and_queues_nothing(meta):
    integrity.reset_rate_limits()
    slug = f"rr-sub-{uuid.uuid4().hex[:8]}"
    r = TestClient(app, raise_server_exceptions=False).post(
        "/api/submit",
        data={"task_id": "1", "generator_slug": slug, "meta": meta},
        files={"file": ("x.glb", _glb(903), "model/gltf-binary")},
    )
    assert r.status_code == 400, r.text
    assert r.json()["detail"].startswith("meta must be valid JSON")
    assert _n_submissions_for(slug) == 0


def test_submit_queues_finite_unicode_meta():
    integrity.reset_rate_limits()
    slug = f"rr-sub-{uuid.uuid4().hex[:8]}"
    r = TestClient(app).post(
        "/api/submit",
        data={"task_id": "1", "generator_slug": slug, "meta": '{"note": "Ñandú"}'},
        files={"file": ("x.glb", _glb(904), "model/gltf-binary")},
    )
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "pending"
    assert _n_submissions_for(slug) == 1


# ---------------------------------------------------------------- /api/traits.json, one bad rubric
# The 2026-12-14 fix scoped a JSONDecodeError to its rubric, but a rubric that parses to NaN or a
# lone surrogate, nests past the recursion limit, or holds a >4300-digit int still took the whole
# listing down with a 500.


@contextmanager
def _rubrics(*traits_jsons: str):
    tag = uuid.uuid4().hex[:8]
    with SessionLocal() as db:
        cat = Category(slug=f"rr-{tag}", name="RR")
        db.add(cat)
        db.flush()
        task = Task(category_id=cat.id, title=f"rr-{tag}", prompt="p")
        db.add(task)
        db.flush()
        rubrics = [
            TraitRubric(task_id=task.id, taxon=f"Taxon {tag} {i}", traits_json=tj)
            for i, tj in enumerate(traits_jsons)
        ]
        db.add_all(rubrics)
        db.commit()
        ids = [r.id for r in rubrics]
    try:
        yield ids
    finally:
        with SessionLocal() as db:
            for rid in ids:
                db.delete(db.get(TraitRubric, rid))
            db.commit()


UNSERVABLE_TRAITS = {
    "nan": '[{"key": "a", "weight": NaN}]',
    "overflow": "[1e999]",
    "lone_surrogate": '["\\udfff"]',
    "too_deep": "[" * 100_000,
    "huge_int": "[" + "7" * 5000 + "]",
    "deep_but_closed": "[" * 5000 + "]" * 5000,
}


@pytest.mark.parametrize("bad", list(UNSERVABLE_TRAITS.values()), ids=list(UNSERVABLE_TRAITS))
def test_traits_json_scopes_an_unservable_rubric_to_its_entry(bad, caplog):
    good = '[{"key": "b", "expected": "grün"}]'
    with _rubrics(good, bad) as (good_id, bad_id):
        with caplog.at_level("ERROR", logger="app.routes.research"):
            r = TestClient(app, raise_server_exceptions=False).get("/api/traits.json")
        assert r.status_code == 200, r.text[:200]
        by_id = {}
        for entry in r.json()["rubrics"]:
            m = re.match(r"trait rubric (\d+) ", entry.get("error", ""))
            if m:
                by_id[int(m.group(1))] = entry
            elif entry["traits"] == [{"key": "b", "expected": "grün"}]:
                by_id[good_id] = entry
        assert by_id[bad_id]["traits"] is None
        assert "not valid JSON" in by_id[bad_id]["error"]
        assert by_id[good_id]["traits"] == [{"key": "b", "expected": "grün"}]
        assert "error" not in by_id[good_id]
    assert any(
        rec.levelname == "ERROR" and f"trait rubric {bad_id}" in rec.getMessage()
        for rec in caplog.records
    )


# ----------------------------------------------------------- /api/submissions and reserved slots
# reserve_slot inserts a `reserved` row before the upload is read; it becomes `pending` once the
# asset is stored. The unfiltered admin listing served those in-flight (or orphaned, if the worker
# died mid-upload) rows as submissions with an empty slug and an asset_url of the bare prefix.


@contextmanager
def _submission(status: str):
    with SessionLocal() as db:
        sub = Submission(
            task_id=1,
            generator_slug="" if status == "reserved" else f"rr-list-{uuid.uuid4().hex[:6]}",
            asset_path="" if status == "reserved" else "submissions/x.glb",
            asset_format="" if status == "reserved" else "glb",
            session_id=f"rr-{uuid.uuid4().hex}",
            status=status,
        )
        db.add(sub)
        db.commit()
        sid = sub.id
    try:
        yield sid
    finally:
        with SessionLocal() as db:
            db.delete(db.get(Submission, sid))
            db.commit()


def test_submissions_listing_hides_reserved_slots_but_lists_pending():
    with _submission("reserved") as reserved_id, _submission("pending") as pending_id:
        listed = client.get("/api/submissions", headers=AUTH)
        assert listed.status_code == 200
        ids = {s["id"] for s in listed.json()["submissions"]}
        assert pending_id in ids
        assert reserved_id not in ids
        # Asked for by name, they are still listed, so a stuck reservation can be found.
        named = client.get("/api/submissions?status=reserved", headers=AUTH).json()
        assert [s["id"] for s in named["submissions"] if s["id"] == reserved_id] == [reserved_id]


# ------------------------------------------------------------------------- task order (Postgres)
# `select(Task)` had no ORDER BY. SQLite returns an unordered scan by rowid, so tests saw id order;
# Postgres need not, and then /benchmark's default ("the first scored task", else tasks[0]) and
# every task picker could change between requests. SQLite's reverse_unordered_selects pragma
# returns unordered queries backwards, which shows the dependence.


@pytest.fixture
def private_db(monkeypatch):
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    session = Session(engine)
    session.execute(text("PRAGMA reverse_unordered_selects = ON"))

    def _override():
        yield session

    app.dependency_overrides[get_db] = _override
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    try:
        yield session
    finally:
        app.dependency_overrides.pop(get_db, None)
        session.close()
        engine.dispose()


def _seed_tasks(db: Session, n: int, *, scored: set[int] = frozenset()) -> list[Task]:
    cat = Category(slug="plants", name="Plants")
    gen = Generator(slug="g", name="G", kind="model")
    db.add_all([cat, gen])
    db.flush()
    tasks = []
    for i in range(n):
        t = Task(category_id=cat.id, title=f"Task {i}", prompt="p")
        db.add(t)
        db.flush()
        tasks.append(t)
        if i in scored:
            out = ModelOutput(task_id=t.id, generator_id=gen.id, asset_path=f"{i}.glb")
            db.add_all([out, ReconTask(task_id=t.id, species_slug=f"s{i}")])
            db.flush()
            db.add(Metric(output_id=out.id, status="ok"))
    db.commit()
    # Control: the pragma really does reverse an unordered scan on this connection.
    assert list(db.execute(select(Task.id)).scalars()) == [t.id for t in reversed(tasks)]
    return tasks


def test_default_benchmark_task_is_the_lowest_id_scored_task_whatever_the_scan_order(private_db):
    tasks = _seed_tasks(private_db, 4, scored={1, 3})
    assert research._default_benchmark_task_id(private_db) == tasks[1].id


def test_default_benchmark_task_falls_back_to_the_lowest_id_task(private_db):
    tasks = _seed_tasks(private_db, 3)
    assert research._default_benchmark_task_id(private_db) == tasks[0].id


def test_task_listing_and_pickers_are_in_id_order(private_db):
    tasks = _seed_tasks(private_db, 3)
    titles = [t.title for t in tasks]
    api = TestClient(app).get("/api/tasks").json()["tasks"]
    assert [t["title"] for t in api] == titles
    page = TestClient(app).get("/benchmark?kingdom=all").text
    assert re.findall(r"<option value=\"\d+\"[^>]*>(Task \d)</option>", page) == titles
    submit = TestClient(app).get("/submit").text
    assert [m for m in re.findall(r"Task \d", submit)][: len(titles)] == titles
