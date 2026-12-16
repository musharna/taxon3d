"""Public-contract audit: documented signatures, schemas and return shapes versus what the code
actually accepts and returns.

Scope: the JSON/upload API (README "Ingesting real generator outputs" and "Research API"), the
admin form routes, the Python client `app.client.Taxon3DClient` that README tells pipelines to
use, and `app.ingest.validate_asset` / `register_output`, whose docstrings state the validation
and dedup contract the routes rely on.

Nothing here leaves the process: every HTTP call goes to the in-process ASGI app through
`fastapi.testclient.TestClient` (the client under test gets a TestClient as its transport), and
no route exercised here reaches a subprocess, Blender, a GPU or a paid API.

Each `xfail(strict=True)` test reproduces a real bug and names it in its reason. Their positive
controls raise `ControlFailed`, which is NOT an AssertionError, and the xfail marks pass
`raises=AssertionError`, so a broken control turns the test red instead of hiding inside the
expected failure.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config, ingest
from app.assets_gen import build_asset
from app.client import Taxon3DClient
from app.database import SessionLocal
from app.main import app
from app.models import Category, Criterion, Generator, ModelOutput, Task
from app.seed import seed_all

ADMIN = {"X-Admin-Token": "test-token"}
TOKEN = "test-token"
PREFIX = "audit-contract"


class ControlFailed(Exception):
    """A positive control did not hold: the test setup, not the bug, is broken."""


def control(cond: bool, msg: str) -> None:
    if not cond:
        raise ControlFailed(msg)


def bug(reason: str):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


@pytest.fixture(scope="module", autouse=True)
def _seeded():
    seed_all(force=True)
    yield


@pytest.fixture
def http() -> TestClient:
    # raise_server_exceptions=False: a 500 must reach the test as the status a caller sees.
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def api_client() -> Taxon3DClient:
    """The documented Python client, wired to the in-process app instead of a network socket."""
    c = Taxon3DClient("http://testserver", admin_token=TOKEN)
    c._http.close()
    c._http = TestClient(app)
    yield c
    c.close()


@pytest.fixture(scope="module")
def glb_bytes(tmp_path_factory) -> bytes:
    p = tmp_path_factory.mktemp("glb") / "flower.glb"
    build_asset("flower", 7, p)
    data = p.read_bytes()
    assert data[:4] == b"glTF"
    return data


@pytest.fixture(scope="module")
def other_glb_bytes(tmp_path_factory) -> bytes:
    p = tmp_path_factory.mktemp("glb2") / "flower2.glb"
    build_asset("flower", 8, p)
    return p.read_bytes()


def _first_task_id(http: TestClient) -> int:
    tasks = http.get("/api/tasks").json()["tasks"]
    control(len(tasks) > 0, "seed produced no tasks")
    return tasks[0]["id"]


def _post_output(http: TestClient, task_id, data: bytes, *, slug: str, meta="{}", name="x.glb"):
    return http.post(
        "/api/outputs",
        data={"task_id": str(task_id), "generator_slug": slug, "meta": meta},
        files={"file": (name, data, "model/gltf-binary")},
        headers=ADMIN,
    )


def _upload_files() -> set[str]:
    d = Path(config.ASSET_DIR) / "uploads"
    return {p.name for p in d.iterdir()} if d.is_dir() else set()


# =============================================================== POST /api/outputs (README)


def test_register_output_returns_documented_shape_and_dedups(http, glb_bytes):
    """README: returns `{id, created, ...}`, `created=false` when an identical asset was already
    registered. The route returns exactly these seven keys."""
    tid = _first_task_id(http)
    slug = f"{PREFIX}-shape-gen"
    r1 = _post_output(http, tid, glb_bytes, slug=slug, meta=json.dumps({"seed": 7}))
    assert r1.status_code == 200, r1.text
    body = r1.json()
    assert set(body) == {"id", "created", "task_id", "generator_id", "asset_url", "format", "meta"}
    assert body["created"] is True
    assert body["task_id"] == tid
    assert body["format"] == "glb"
    assert body["meta"]["sha256"] == ingest.sha256(glb_bytes)
    assert body["meta"]["seed"] == 7
    assert body["meta"]["kind"] == "mesh"
    assert body["meta"]["ingested"] is True
    with SessionLocal() as db:
        gen = db.query(Generator).filter_by(slug=slug).one()
        out = db.get(ModelOutput, body["id"])
        assert body["generator_id"] == gen.id
        assert out.task_id == tid and out.asset_format == "glb"
        assert body["meta"]["vertices"] == json.loads(out.meta_json)["vertices"]
        assert body["meta"]["vertices"] > 0

    r2 = _post_output(http, tid, glb_bytes, slug=slug, meta=json.dumps({"seed": 7}))
    assert r2.status_code == 200
    assert r2.json()["created"] is False
    assert r2.json()["id"] == body["id"]


@pytest.mark.parametrize(
    "meta, detail",
    [
        ("[1, 2]", "meta must be a JSON object"),
        ('"text"', "meta must be a JSON object"),
        ("7", "meta must be a JSON object"),
    ],
)
def test_register_output_meta_must_be_object(http, glb_bytes, meta, detail):
    tid = _first_task_id(http)
    r = _post_output(http, tid, glb_bytes, slug=f"{PREFIX}-meta-gen", meta=meta)
    assert r.status_code == 400
    assert r.json() == {"detail": detail}
    # Positive control: `null` is documented-tolerated (parsed as no meta).
    ok = _post_output(http, tid, glb_bytes, slug=f"{PREFIX}-meta-gen", meta="null")
    assert ok.status_code == 200


def test_register_output_rejects_bad_json_unknown_task_and_format(http, glb_bytes):
    tid = _first_task_id(http)
    bad_json = _post_output(http, tid, glb_bytes, slug=f"{PREFIX}-v-gen", meta="{")
    assert bad_json.status_code == 400
    assert bad_json.json()["detail"].startswith("meta must be valid JSON: ")

    unknown = _post_output(http, 999_999, glb_bytes, slug=f"{PREFIX}-v-gen")
    assert unknown.status_code == 400
    assert unknown.json() == {"detail": "Unknown task_id 999999."}

    stl = _post_output(http, tid, glb_bytes, slug=f"{PREFIX}-v-gen", name="x.stl")
    assert stl.status_code == 400
    assert stl.json()["detail"] == (
        f"Unsupported format 'stl'. Arena renders {sorted(ingest.ALLOWED_FORMATS)}."
    )

    no_token = http.post(
        "/api/outputs",
        data={"task_id": str(tid), "generator_slug": f"{PREFIX}-v-gen"},
        files={"file": ("x.glb", glb_bytes, "model/gltf-binary")},
    )
    assert no_token.status_code == 401
    assert no_token.json() == {"detail": "Invalid or missing admin token"}

    # Positive control: the same request with a valid body succeeds.
    assert _post_output(http, tid, glb_bytes, slug=f"{PREFIX}-v-gen").status_code == 200


@bug(
    "ingest.register_output merges caller meta AFTER the server sha256, so meta={'sha256': ...} "
    "overwrites the dedup key and identical bytes are registered twice"
)
def test_register_output_caller_meta_cannot_break_dedup(http, glb_bytes, other_glb_bytes):
    tid = _first_task_id(http)
    # Control: with ordinary meta, identical bytes dedup to the same output.
    slug_ok = f"{PREFIX}-dedup-ok"
    a = _post_output(http, tid, other_glb_bytes, slug=slug_ok, meta=json.dumps({"seed": 1}))
    b = _post_output(http, tid, other_glb_bytes, slug=slug_ok, meta=json.dumps({"seed": 1}))
    control(a.status_code == 200 and b.status_code == 200, f"{a.text} / {b.text}")
    control(b.json()["created"] is False and b.json()["id"] == a.json()["id"], "dedup control")

    slug = f"{PREFIX}-dedup-sha"
    meta = json.dumps({"sha256": "caller-supplied"})
    r1 = _post_output(http, tid, glb_bytes, slug=slug, meta=meta)
    r2 = _post_output(http, tid, glb_bytes, slug=slug, meta=meta)
    control(r1.status_code == 200 and r2.status_code == 200, f"{r1.text} / {r2.text}")
    # The stored digest is the server's, and re-posting identical bytes does not duplicate.
    assert r1.json()["meta"]["sha256"] == ingest.sha256(glb_bytes)
    assert r2.json()["created"] is False
    assert r2.json()["id"] == r1.json()["id"]


# ============================================================ /api/generators, /api/categories


@bug(
    "POST /api/generators accepts GeneratorIn.is_anonymous but never passes it on; "
    "the row is always created with is_anonymous=True"
)
def test_upsert_generator_honours_is_anonymous(http):
    # Control: the default (True) round-trips.
    slug_default = f"{PREFIX}-anon-default"
    r0 = http.post("/api/generators", json={"slug": slug_default, "name": "D"}, headers=ADMIN)
    control(r0.status_code == 200, r0.text)
    with SessionLocal() as db:
        control(
            db.query(Generator).filter_by(slug=slug_default).one().is_anonymous is True,
            "default is_anonymous should be True",
        )

    slug = f"{PREFIX}-anon-false"
    r = http.post(
        "/api/generators",
        json={"slug": slug, "name": "Named", "is_anonymous": False},
        headers=ADMIN,
    )
    control(r.status_code == 200, r.text)
    control(r.json()["slug"] == slug and r.json()["name"] == "Named", r.text)
    with SessionLocal() as db:
        assert db.query(Generator).filter_by(slug=slug).one().is_anonymous is False


def test_upsert_generator_and_category_return_documented_shape(http):
    g = http.post(
        "/api/generators",
        json={"slug": f"{PREFIX}-shape-g", "name": "Shape G", "kind": "procedural"},
        headers=ADMIN,
    )
    assert g.status_code == 200
    assert set(g.json()) == {"id", "slug", "name", "kind"}
    assert g.json()["slug"] == f"{PREFIX}-shape-g"
    assert g.json()["name"] == "Shape G"
    assert g.json()["kind"] == "procedural"

    c = http.post(
        "/api/categories", json={"slug": f"{PREFIX}-shape-c", "name": "Shape C"}, headers=ADMIN
    )
    assert c.status_code == 200
    assert set(c.json()) == {"id", "slug", "name"}
    assert c.json()["name"] == "Shape C"
    # Upsert by slug: same id, name updated.
    c2 = http.post(
        "/api/categories", json={"slug": f"{PREFIX}-shape-c", "name": "Renamed"}, headers=ADMIN
    )
    assert c2.json() == {"id": c.json()["id"], "slug": f"{PREFIX}-shape-c", "name": "Renamed"}

    # Schema: name is required on both, so omitting it is a 422, not a silent default.
    assert http.post("/api/categories", json={"slug": "x"}, headers=ADMIN).status_code == 422
    assert http.post("/api/generators", json={"slug": "x"}, headers=ADMIN).status_code == 422
    # Auth: header only.
    assert http.post("/api/categories", json={"slug": "x", "name": "y"}).status_code == 401


@bug(
    "CategoryIn.slug has no constraint, so POST /api/categories accepts slug '' and creates a "
    "category that ?category= can never select ('' means all)"
)
def test_upsert_category_rejects_empty_slug(http):
    control(
        http.post(
            "/api/categories", json={"slug": f"{PREFIX}-nonempty", "name": "N"}, headers=ADMIN
        ).status_code
        == 200,
        "a non-empty slug must be accepted",
    )
    r = http.post("/api/categories", json={"slug": "", "name": "Empty"}, headers=ADMIN)
    with SessionLocal() as db:
        created = db.query(Category).filter_by(slug="").first()
        if created is not None:  # keep later tests' /api/meta clean
            db.delete(created)
            db.commit()
    assert r.status_code == 422
    assert created is None


def test_create_task_contract(http):
    cat = f"{PREFIX}-task-cat"
    http.post("/api/categories", json={"slug": cat, "name": "Task cat"}, headers=ADMIN)
    r = http.post(
        "/api/tasks",
        json={"category": cat, "title": "T1", "prompt": "P1", "criteria_note": "N1"},
        headers=ADMIN,
    )
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"id", "title", "category"}
    assert body["title"] == "T1" and body["category"] == cat
    with SessionLocal() as db:
        t = db.get(Task, body["id"])
        assert (t.prompt, t.criteria_note) == ("P1", "N1")

    missing = http.post(
        "/api/tasks", json={"category": "no-such-cat", "title": "T", "prompt": "P"}, headers=ADMIN
    )
    assert missing.status_code == 400
    assert missing.json() == {"detail": "Unknown category 'no-such-cat'. Create it first."}
    # README: `{category, title, prompt}` are the required body.
    assert http.post("/api/tasks", json={"category": cat}, headers=ADMIN).status_code == 422

    listed = {t["id"]: t for t in http.get("/api/tasks").json()["tasks"]}
    assert listed[body["id"]] == {
        "id": body["id"],
        "title": "T1",
        "category": cat,
        "n_outputs": 0,
        "active": True,
    }


# ===================================================================== app.client (README)


def test_client_round_trip_matches_routes(api_client, http, glb_bytes, tmp_path):
    """The README's documented client flow, end to end, against the real routes."""
    cat = f"{PREFIX}-client-cat"
    assert api_client.upsert_category(cat, "Client Cat")["name"] == "Client Cat"
    task = api_client.create_task(cat, "Client task", "prompt")
    assert task["category"] == cat and task["title"] == "Client task"
    gen = api_client.upsert_generator(f"{PREFIX}-client-gen", "Client Gen")
    assert gen["name"] == "Client Gen" and gen["kind"] == "model"

    glb = tmp_path / "out.glb"
    glb.write_bytes(glb_bytes)
    first = api_client.register_output(task["id"], f"{PREFIX}-client-gen", glb, meta={"seed": 7})
    again = api_client.register_output(task["id"], f"{PREFIX}-client-gen", glb, meta={"seed": 7})
    assert first["created"] is True
    assert again["created"] is False and again["id"] == first["id"]
    assert first["meta"]["seed"] == 7

    assert api_client.list_tasks() == http.get("/api/tasks").json()["tasks"]
    assert api_client.health() == {"status": "ok", "version": app.version}
    assert api_client.leaderboard() == http.get("/api/leaderboard").json()["rows"]
    rec = api_client.recompute()
    assert rec["status"] == "recomputed"
    meta = api_client.meta()
    assert set(meta) == {"categories", "criteria"}


@bug(
    "Taxon3DClient.upsert_category(slug) documents name as optional but sends name=slug, "
    "which renames an existing category's display name to its slug"
)
def test_client_upsert_category_without_name_keeps_existing_name(api_client):
    slug = f"{PREFIX}-keep-cat"
    control(api_client.upsert_category(slug, "Pretty Name")["name"] == "Pretty Name", "create")
    # Control: the same call through ingest (the server-side contract) keeps the name.
    with SessionLocal() as db:
        control(ingest.upsert_category(db, slug).name == "Pretty Name", "ingest keeps name")
        db.rollback()
    again = api_client.upsert_category(slug)
    assert again["name"] == "Pretty Name"


@bug(
    "Taxon3DClient.upsert_generator(slug) documents name as optional but sends name=slug, "
    "which renames an existing generator's display name to its slug"
)
def test_client_upsert_generator_without_name_keeps_existing_name(api_client):
    slug = f"{PREFIX}-keep-gen"
    control(api_client.upsert_generator(slug, "Pretty Gen")["name"] == "Pretty Gen", "create")
    with SessionLocal() as db:
        control(ingest.upsert_generator(db, slug).name == "Pretty Gen", "ingest keeps name")
        db.rollback()
    again = api_client.upsert_generator(slug)
    assert again["name"] == "Pretty Gen"


# ======================================================================= GET /api/leaderboard


def test_leaderboard_response_shape(http):
    r = http.get("/api/leaderboard")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"criterion", "category", "paradigm", "verified", "note", "boards", "rows"}
    assert (body["criterion"], body["category"], body["paradigm"], body["verified"]) == (
        "overall",
        "all",
        None,
        False,
    )
    assert body["rows"] == [row for b in body["boards"] for row in b["rows"]]
    assert len(body["rows"]) > 0
    for b in body["boards"]:
        assert [row["rank"] for row in b["rows"]][:1] == [1]
        # The "Unclassified" board is labelled None; its rows carry paradigm "" (un-backfilled).
        assert all((row.get("paradigm") or None) == b["paradigm"] for row in b["rows"])

    p = body["boards"][0]["paradigm"]
    one = http.get(f"/api/leaderboard?paradigm={p}").json()
    assert one["paradigm"] == p and [b["paradigm"] for b in one["boards"]] == [p]

    assert http.get("/api/leaderboard?paradigm=no-such-modality").status_code == 404
    assert http.get("/api/leaderboard?paradigm=no-such-modality").json() == {
        "detail": "Unknown modality"
    }
    # An unknown criterion has no ratings: empty, not someone else's board.
    bogus = http.get("/api/leaderboard?criterion=no-such-criterion").json()
    assert bogus["boards"] == [] and bogus["rows"] == []


@bug(
    "GET /api/leaderboard?category=<unknown slug> silently serves the GLOBAL board labelled as "
    "that category (web_common._resolve_category_id maps unknown -> None == all)"
)
def test_leaderboard_unknown_category_is_not_global(http):
    everything = http.get("/api/leaderboard?category=all").json()
    control(len(everything["rows"]) > 0, "seeded global board is empty")
    # Control: a REAL category with no tasks is an empty slice, not the global board.
    empty_slug = f"{PREFIX}-empty-cat"
    http.post("/api/categories", json={"slug": empty_slug, "name": "Empty"}, headers=ADMIN)
    empty = http.get(f"/api/leaderboard?category={empty_slug}").json()
    control(empty["rows"] == [] and empty["category"] == empty_slug, f"{empty}")

    r = http.get("/api/leaderboard?category=no-such-category")
    assert r.status_code == 404 or r.json()["rows"] == []


# ======================================================== /api/meta, /api/vote schema, misc


def test_meta_shape(http):
    body = http.get("/api/meta").json()
    assert set(body) == {"categories", "criteria"}
    assert all(set(c) == {"slug", "name", "coming_soon"} for c in body["categories"])
    assert all(set(c) == {"slug", "name"} for c in body["criteria"])
    with SessionLocal() as db:
        assert {c["slug"] for c in body["criteria"]} == {c.slug for c in db.query(Criterion).all()}
    assert "overall" in {c["slug"] for c in body["criteria"]}


@pytest.mark.parametrize("winner", ["A", "", "left", "a "])
def test_vote_winner_schema_rejects_outside_enum(http, winner):
    r = http.post("/api/vote", json={"comparison_id": 1, "winner": winner})
    assert r.status_code == 422
    # Positive control: a well-formed body passes validation and reaches the handler (404 for an
    # id that does not exist, not 422).
    ok = http.post("/api/vote", json={"comparison_id": 999_999_999, "winner": "a"})
    assert ok.status_code == 404
    assert ok.json() == {"detail": "Unknown comparison"}


def test_kvote_rejects_output_not_on_ballot(http):
    nxt = http.get("/api/next?set=kwise")
    assert nxt.status_code == 200, nxt.text
    payload = nxt.json()
    if payload.get("kind") != "kwise":
        pytest.skip("seeded corpus cannot fill a k-wise ballot")
    shown = [o["output_id"] for o in payload["outputs"]]
    bad = http.post("/api/kvote", json={"ballot_id": payload["ballot_id"], "best_output_id": -1})
    assert bad.status_code == 400
    assert bad.json() == {"detail": "best_output_id not among the shown outputs"}
    good = http.post(
        "/api/kvote", json={"ballot_id": payload["ballot_id"], "best_output_id": shown[0]}
    )
    assert good.status_code == 200
    assert good.json()["reveal"]["best_output_id"] == shown[0]
    assert {o["output_id"] for o in good.json()["reveal"]["outputs"]} == set(shown)


def test_benchmark_requires_task_id(http, monkeypatch):
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    r = http.get("/api/benchmark")
    assert r.status_code == 400
    assert r.json() == {"error": "task_id required"}
    ok = http.get(f"/api/benchmark?task_id={_first_task_id(http)}")
    assert ok.status_code == 200
    assert set(ok.json()) == {"leaderboard", "per_output", "confounds", "agreement"}
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", False)
    assert http.get("/api/benchmark?task_id=1").status_code == 404


# ======================================================================= ingest.validate_asset


def test_validate_asset_documented_kinds():
    assert ingest.validate_asset(b"ATOM      1  N   ALA A   1\n", "PDB") == {
        "kind": "molecular",
        "atoms": 1,
    }
    cif = b"data_x\nloop_\n_atom_site.group_PDB\n_atom_site.id\nATOM 1\nHETATM 2\n"
    assert ingest.validate_asset(cif, "cif") == {"kind": "molecular", "atoms": 2}
    mol = b"x\n  prog\n\n  2  1  0  0  0  0            999 V2000\n"
    assert ingest.validate_asset(mol, "mol") == {
        "kind": "molecular",
        "atoms": 2,
        "molecules": 1,
        "subformat": "sdf",
    }
    for data, ext in [(b"HEADER only\n", "pdb"), (b"x\n\n\n  0  0 V2000\n", "sdf")]:
        with pytest.raises(ingest.IngestError):
            ingest.validate_asset(data, ext)
    with pytest.raises(ingest.IngestError, match="Unsupported format 'stl'"):
        ingest.validate_asset(b"solid x", "stl")


@bug(
    "ingest.validate_asset accepts an mmCIF/CIF whose _atom_site loop has zero ATOM/HETATM rows "
    "(returns atoms=0) despite documenting that empty assets raise IngestError"
)
def test_validate_asset_rejects_atomless_mmcif():
    # Controls: a populated CIF is accepted; an atomless PDB is rejected.
    populated = b"data_x\nloop_\n_atom_site.group_PDB\nATOM 1\n"
    control(ingest.validate_asset(populated, "cif")["atoms"] == 1, "populated CIF")
    try:
        ingest.validate_asset(b"HEADER only\n", "pdb")
        control(False, "atomless PDB must raise")
    except ingest.IngestError:
        pass

    raised = False
    try:
        ingest.validate_asset(b"data_x\nloop_\n_atom_site.group_PDB\n_atom_site.id\n", "cif")
    except ingest.IngestError:
        raised = True
    assert raised


# ================================================================= admin form routes (HTML)


def test_admin_forms_require_token_and_redirect(http):
    slug = f"{PREFIX}-form-crit-ok"
    bad = http.post(
        "/admin/criterion",
        data={"token": "wrong", "slug": slug, "name": "X"},
        follow_redirects=False,
    )
    assert bad.status_code == 401
    ok = http.post(
        "/admin/criterion",
        data={"token": TOKEN, "slug": slug, "name": "X"},
        follow_redirects=False,
    )
    assert ok.status_code == 303
    assert ok.headers["location"] == "/admin"
    with SessionLocal() as db:
        assert db.query(Criterion).filter_by(slug=slug).one().name == "X"


@bug("POST /admin/category with an existing slug 500s (unhandled IntegrityError) instead of 4xx")
def test_admin_category_duplicate_slug_is_client_error(http):
    slug = f"{PREFIX}-form-cat-dup"
    first = http.post(
        "/admin/category",
        data={"token": TOKEN, "slug": slug, "name": "One"},
        follow_redirects=False,
    )
    control(first.status_code == 303, f"create: {first.status_code}")
    dup = http.post(
        "/admin/category",
        data={"token": TOKEN, "slug": slug, "name": "Two"},
        follow_redirects=False,
    )
    assert dup.status_code in (400, 409)


@bug("POST /admin/criterion with an existing slug 500s (unhandled IntegrityError) instead of 4xx")
def test_admin_criterion_duplicate_slug_is_client_error(http):
    slug = f"{PREFIX}-form-crit-dup"
    first = http.post(
        "/admin/criterion",
        data={"token": TOKEN, "slug": slug, "name": "One"},
        follow_redirects=False,
    )
    control(first.status_code == 303, f"create: {first.status_code}")
    dup = http.post(
        "/admin/criterion",
        data={"token": TOKEN, "slug": slug, "name": "Two"},
        follow_redirects=False,
    )
    assert dup.status_code in (400, 409)


@bug("POST /admin/generator with an existing slug 500s (unhandled IntegrityError) instead of 4xx")
def test_admin_generator_duplicate_slug_is_client_error(http):
    slug = f"{PREFIX}-form-gen-dup"
    first = http.post(
        "/admin/generator",
        data={"token": TOKEN, "slug": slug, "name": "One"},
        follow_redirects=False,
    )
    control(first.status_code == 303, f"create: {first.status_code}")
    dup = http.post(
        "/admin/generator",
        data={"token": TOKEN, "slug": slug, "name": "Two"},
        follow_redirects=False,
    )
    assert dup.status_code in (400, 409)


@bug("POST /admin/task with an unknown category_id 500s (FK IntegrityError) instead of 4xx")
def test_admin_task_unknown_category_is_client_error(http):
    with SessionLocal() as db:
        cat_id = db.query(Category).filter_by(slug="plants").one().id
    ok = http.post(
        "/admin/task",
        data={"token": TOKEN, "category_id": str(cat_id), "title": "t", "prompt": "p"},
        follow_redirects=False,
    )
    control(ok.status_code == 303, f"valid category: {ok.status_code}")
    bad = http.post(
        "/admin/task",
        data={"token": TOKEN, "category_id": "999999", "title": "t", "prompt": "p"},
        follow_redirects=False,
    )
    assert bad.status_code in (400, 404)


@bug(
    "POST /admin/output with an unknown task_id writes the blob to storage, then 500s on the FK "
    "(no 4xx, orphan file left in uploads/)"
)
def test_admin_output_unknown_task_is_client_error_and_stores_nothing(http, glb_bytes):
    tid = _first_task_id(http)
    with SessionLocal() as db:
        gid = db.query(Generator).filter_by(slug="gen-alpha").one().id
    ok = http.post(
        "/admin/output",
        data={"token": TOKEN, "task_id": str(tid), "generator_id": str(gid)},
        files={"file": ("x.glb", glb_bytes, "model/gltf-binary")},
        follow_redirects=False,
    )
    control(ok.status_code == 303, f"valid upload: {ok.status_code}")

    before = _upload_files()
    bad = http.post(
        "/admin/output",
        data={"token": TOKEN, "task_id": "999999", "generator_id": str(gid)},
        files={"file": ("x.glb", glb_bytes, "model/gltf-binary")},
        follow_redirects=False,
    )
    leaked = _upload_files() - before
    assert bad.status_code in (400, 404)
    assert leaked == set()
