"""Property and branch tests for app/routes/research.py.

The properties are the module's own contracts: `meta` is a JSON object or a 400 (never a 500, and
never a value the app cannot serve back), `/api/traits.json` serves one entry per rubric whatever a
rubric holds, `/api/submissions` never lists a slot reservation unless asked by name, and the
/benchmark default is the lowest-id scored task, else the lowest-id task. Hypothesis runs
derandomized with no example database, as tests/test_property_fuzz.py does. Nothing here touches
a GPU, Blender, a subprocess or the network.
"""

from __future__ import annotations

import json
import re

import pytest
from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app import config, integrity
from app.database import get_db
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

AUTH = {"X-Admin-Token": "test-token"}


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[
            HealthCheck.too_slow,
            HealthCheck.data_too_large,
            HealthCheck.function_scoped_fixture,
        ],
    )


def _render(value) -> bytes:
    """What FastAPI does to a route's returned value (jsonable_encoder, then Starlette's render);
    raises where the reply would be a 500."""
    return JSONResponse(jsonable_encoder(value)).body


def _private_session(*, reverse: bool = True) -> Session:
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    db = Session(engine)
    if reverse:
        # Unordered scans come back backwards, so an order the code relies on but never asks
        # for shows up (SQLite otherwise happens to give id order; Postgres need not).
        db.execute(text("PRAGMA reverse_unordered_selects = ON"))
    return db


# ------------------------------------------------------------------------------ _parse_meta

# JSON a pipeline can legitimately send: finite numbers, any encodable text, nesting.
_text = st.text(st.characters(exclude_categories=("Cs",)), max_size=20)
_json_value = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(min_value=-(10**30), max_value=10**30)
    | st.floats(allow_nan=False, allow_infinity=False)
    | _text,
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(_text, inner, max_size=4),
    max_leaves=20,
)
_json_object = st.dictionaries(_text, _json_value, max_size=5)


@_settings(300)
@given(_json_object)
def test_parse_meta_round_trips_every_json_object(obj):
    assert research._parse_meta(json.dumps(obj)) == obj
    assert research._parse_meta(json.dumps(obj, ensure_ascii=False)) == obj


# Arbitrary text plus fragments that stress json.loads' looser corners.
_hostile = st.one_of(
    st.text(max_size=60),
    st.sampled_from(["NaN", "Infinity", "-Infinity", "1e999", "-1e999", '"\\ud800"', "null"]).map(
        lambda v: '{"k": ' + v + "}"
    ),
    st.integers(min_value=1, max_value=6000).map(lambda n: '{"k": ' + "9" * n + "}"),
    st.integers(min_value=1, max_value=50_000).map(lambda n: "[" * n),
    st.integers(min_value=1, max_value=12_000).map(lambda n: '{"k": ' + "[" * n + "]" * n + "}"),
    _json_value.map(json.dumps),
)


@_settings(400)
@given(_hostile)
def test_parse_meta_is_a_servable_object_or_a_400(raw):
    try:
        parsed = research._parse_meta(raw)
    except HTTPException as exc:
        assert exc.status_code == 400
        assert exc.detail.startswith("meta must be")
        return
    assert isinstance(parsed, dict)
    _render(parsed)  # never a reply the route cannot send


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", {}),  # an empty field is no meta
        ("null", {}),  # JSON null is no meta
        ("{}", {}),
        ('{"seed": 7}', {"seed": 7}),
    ],
)
def test_parse_meta_empty_forms(raw, expected):
    assert research._parse_meta(raw) == expected


@pytest.mark.parametrize("raw", ["[]", "1", '"s"', "true", "[{}]"])
def test_parse_meta_refuses_a_non_object(raw):
    with pytest.raises(HTTPException) as exc:
        research._parse_meta(raw)
    assert (exc.value.status_code, exc.value.detail) == (400, "meta must be a JSON object")


def _depth_reference(value) -> int:
    if isinstance(value, dict):
        return 1 + max(map(_depth_reference, value.values()), default=0)
    if isinstance(value, list):
        return 1 + max(map(_depth_reference, value), default=0)
    return 0


@_settings(300)
@given(_json_value)
def test_depth_matches_a_recursive_reference(value):
    assert research._depth(value) == _depth_reference(value)


@pytest.mark.parametrize("depth", [1, 2, research.MAX_JSON_DEPTH - 1, research.MAX_JSON_DEPTH])
def test_servable_json_accepts_nesting_up_to_the_cap_and_serves_it(depth):
    value = research._servable_json("[" * depth + "]" * depth)
    assert research._depth(value) == depth
    _render({"meta": value})  # nested one level deeper still, as /api/outputs serves it


@pytest.mark.parametrize("depth", [research.MAX_JSON_DEPTH + 1, 9_000])
def test_servable_json_refuses_nesting_past_the_cap(depth):
    with pytest.raises(ValueError, match=f"nested deeper than {research.MAX_JSON_DEPTH} levels"):
        research._servable_json("[" * depth + "]" * depth)


# --------------------------------------------------------------------------- /api/traits.json

_traits_json = st.one_of(
    _json_value.map(json.dumps),
    st.text(max_size=30),
    st.sampled_from(["[NaN]", "[1e999]", '["\\udfff"]', "[" * 5000, "[" + "1" * 4400 + "]"]),
    st.integers(min_value=1, max_value=12_000).map(lambda n: "[" * n + "]" * n),
)


@_settings(60)
@given(st.lists(st.one_of(st.none(), _traits_json), min_size=0, max_size=5))
def test_traits_json_serves_one_entry_per_rubric_whatever_it_holds(blobs):
    db = _private_session()
    try:
        cat = Category(slug="c", name="C")
        db.add(cat)
        db.flush()
        task = Task(category_id=cat.id, title="t", prompt="p")
        db.add(task)
        db.flush()
        rubrics = [
            TraitRubric(task_id=task.id, taxon=f"T{i}", traits_json=b) for i, b in enumerate(blobs)
        ]
        db.add_all(rubrics)
        db.commit()
        body = research.api_traits(db)
        _render(body)
        entries = body["rubrics"]
        assert sorted(e["taxon"] for e in entries) == sorted(r.taxon for r in rubrics)
        for entry in entries:
            raw = next(r.traits_json for r in rubrics if r.taxon == entry["taxon"])
            if "error" in entry:
                assert entry["traits"] is None
                assert re.search(
                    r"traits_json (is not valid JSON|is a \w+, not a list)", entry["error"]
                )
            else:
                assert isinstance(entry["traits"], list)
                assert entry["traits"] == json.loads(raw or "[]")
    finally:
        db.close()


# ---------------------------------------------------------- the /benchmark default task id


def _reference_default(spec, category_ids):
    """The docstring, read literally: the lowest-id task in scope that has a ReconTask row and a
    non-gold output with an ok Metric; else the lowest-id task in scope; else None."""
    in_scope = [t for t in spec if category_ids is None or t["cat"] in category_ids]
    for t in in_scope:
        if t["recon"] and any(not gold and status == "ok" for gold, status in t["outputs"]):
            return t["id"]
    return in_scope[0]["id"] if in_scope else None


_task_spec = st.fixed_dictionaries(
    {
        "cat": st.sampled_from([1, 2]),
        "recon": st.booleans(),
        "outputs": st.lists(
            st.tuples(st.booleans(), st.sampled_from(["ok", "error", "skipped", None])),
            max_size=3,
        ),
    }
)


@_settings(80)
@given(
    st.lists(_task_spec, max_size=6),
    st.sampled_from([None, {1}, {2}, {1, 2}, set()]),
)
def test_default_benchmark_task_matches_its_docstring(spec, category_ids):
    db = _private_session()
    try:
        cats = [Category(slug="a", name="A"), Category(slug="b", name="B")]
        gen = Generator(slug="g", name="G", kind="model")
        db.add_all([*cats, gen])
        db.flush()
        for i, t in enumerate(spec):
            task = Task(category_id=t["cat"], title=f"t{i}", prompt="p")
            db.add(task)
            db.flush()
            t["id"] = task.id
            if t["recon"]:
                db.add(ReconTask(task_id=task.id, species_slug=f"s{i}"))
            for j, (gold, status) in enumerate(t["outputs"]):
                out = ModelOutput(
                    task_id=task.id, generator_id=gen.id, asset_path=f"{i}-{j}.glb", is_gold=gold
                )
                db.add(out)
                db.flush()
                if status is not None:
                    db.add(Metric(output_id=out.id, status=status))
        db.commit()
        got = research._default_benchmark_task_id(db, category_ids=category_ids)
        assert got == _reference_default(spec, category_ids)
    finally:
        db.close()


# ------------------------------------------------------------------- /api/submissions listing


@pytest.fixture
def private_app(monkeypatch):
    db = _private_session()

    def _override():
        yield db

    app.dependency_overrides[get_db] = _override
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    try:
        yield db
    finally:
        app.dependency_overrides.pop(get_db, None)
        db.close()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("", ["approved", "pending", "rejected"]),
        ("?status=", ["approved", "pending", "rejected"]),
        ("?status=pending", ["pending"]),
        ("?status=reserved", ["reserved"]),
        ("?status=unknown", []),
    ],
)
def test_submissions_listing_by_status(private_app, query, expected):
    cat = Category(slug="c", name="C")
    private_app.add(cat)
    private_app.flush()
    task = Task(category_id=cat.id, title="t", prompt="p")
    private_app.add(task)
    private_app.flush()
    for st_ in ("pending", "reserved", "approved", "rejected"):
        private_app.add(
            Submission(task_id=task.id, generator_slug=st_, asset_path=f"{st_}.glb", status=st_)
        )
    private_app.commit()
    r = TestClient(app).get(f"/api/submissions{query}", headers=AUTH)
    assert r.status_code == 200
    assert sorted(s["status"] for s in r.json()["submissions"]) == expected


# ------------------------------------------------------------------------ branch coverage


def test_default_benchmark_task_is_none_without_tasks():
    db = _private_session()
    try:
        assert research._default_benchmark_task_id(db) is None
        assert research._default_benchmark_task_id(db, category_ids={1}) is None
    finally:
        db.close()


def test_api_benchmark_needs_a_task_id(private_app):
    r = TestClient(app).get("/api/benchmark")
    assert (r.status_code, r.json()) == (400, {"error": "task_id required"})


def test_api_benchmark_for_a_task(private_app):
    # A task that exists: an unknown task_id is a 404 (test_audit_errors).
    cat = Category(slug="c", name="C")
    private_app.add(cat)
    private_app.flush()
    task = Task(category_id=cat.id, title="t", prompt="p")
    private_app.add(task)
    private_app.commit()
    r = TestClient(app).get(f"/api/benchmark?task_id={task.id}")
    assert r.status_code == 200
    assert set(r.json()) == {"leaderboard", "per_output", "confounds", "agreement"}


def test_benchmark_page_with_no_tasks_renders_without_a_default(private_app, monkeypatch):
    calls = []
    monkeypatch.setattr(
        research, "_default_benchmark_task_id", lambda *a, **k: calls.append(a) or None
    )
    r = TestClient(app).get("/benchmark?kingdom=all")
    assert r.status_code == 200
    assert calls == []  # no tasks, so no default is looked for


def test_benchmark_page_shows_the_roadmap_for_a_kingdom_that_is_not_live(private_app):
    r = TestClient(app).get("/benchmark?kingdom=fungi")
    assert r.status_code == 200
    assert '<select name="task_id"' not in r.text


def test_benchmark_page_for_an_explicit_task(private_app, monkeypatch):
    cat = Category(slug="plants", name="Plants")
    private_app.add(cat)
    private_app.flush()
    private_app.add(Task(category_id=cat.id, title="Only task", prompt="p"))
    private_app.commit()
    monkeypatch.setattr(
        research,
        "_default_benchmark_task_id",
        lambda *a, **k: pytest.fail("an explicit task_id needs no default"),
    )
    r = TestClient(app).get("/benchmark?kingdom=all&task_id=1")
    assert r.status_code == 200
    assert '<option value="1" selected>Only task</option>' in r.text


def test_coverage_json_is_served(private_app, monkeypatch):
    monkeypatch.setattr(research.service, "coverage_summary", lambda db: {"stub": True})
    assert TestClient(app).get("/api/coverage.json").json() == {"stub": True}


def test_create_task_in_an_unknown_category_is_a_400(private_app):
    r = TestClient(app).post(
        "/api/tasks", headers=AUTH, json={"category": "nope", "title": "t", "prompt": "p"}
    )
    assert r.status_code == 400
    assert r.json()["detail"] == "Unknown category 'nope'. Create it first."


def test_submit_refuses_a_failed_captcha_before_reserving(private_app, monkeypatch):
    integrity.reset_rate_limits()
    monkeypatch.setattr(integrity, "captcha_ok_for_session", lambda *a: False)
    r = TestClient(app).post(
        "/api/submit",
        data={"task_id": "1", "generator_slug": "g"},
        files={"file": ("x.glb", b"x", "model/gltf-binary")},
    )
    assert (r.status_code, r.json()["detail"]) == (403, "Captcha verification required/failed")
    assert private_app.query(Submission).count() == 0


def test_submit_to_an_unknown_task_is_a_400_and_reserves_nothing(private_app):
    integrity.reset_rate_limits()
    r = TestClient(app).post(
        "/api/submit",
        data={"task_id": "424242", "generator_slug": "g"},
        files={"file": ("x.glb", b"x", "model/gltf-binary")},
    )
    assert (r.status_code, r.json()["detail"]) == (400, "Unknown task_id 424242.")
    assert private_app.query(Submission).count() == 0


def setup_module(_module):
    seed_all(force=True)
