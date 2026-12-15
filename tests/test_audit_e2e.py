"""End-to-end audit: drive the public HTTP routes (and the Python client) across module boundaries.

Every flow goes in through the real FastAPI app (`TestClient`) and reads results back through the
public routes or the persisted rows the routes wrote: ingest -> admissibility -> matchmaking ->
vote -> ranking -> leaderboard/export, and submit -> moderation -> arena.

Nothing here reaches a network, GPU, Blender or paid API. The only scorer that is NOT run for real
is the semantic (VLM) admissibility pass, which is a paid model call: `_run_scorers` records an
admitting semantic verdict in its place. The structural scorer is the real
`structural.evaluate_outputs` over the stored bytes, i.e. exactly the batch pass an operator runs.

Each test builds its own category/task/generators under a random tag and scopes every ballot request
with `?category=`, so it neither sees nor disturbs rows other tests in the shared suite DB create.

Tests marked `xfail(strict=True)` reproduce a real bug: they assert the correct behaviour, fail on
the current code, and will XPASS (and so fail the run) once the bug is fixed, prompting removal of
the marker.
"""

from __future__ import annotations

import hashlib
import json
import uuid

import pytest
import trimesh
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import config, structural
from app.admissibility import Verdict
from app.client import Taxon3DClient
from app.database import SessionLocal, init_db
from app.main import app
from app.models import (
    Comparison,
    Criterion,
    Generator,
    KBallot,
    ModelOutput,
    Rating,
    Submission,
    Vote,
)

TOKEN = "test-token"  # conftest.py sets BIO3D_ADMIN_TOKEN to this
ADMIN = {"X-Admin-Token": TOKEN}
GLB_MIME = "model/gltf-binary"


# ----------------------------------------------------------------------------------- helpers


def _glb(scale: float) -> bytes:
    """A real, structurally admissible GLB (a box: 8 verts, 12 faces, full 3D extent). `scale`
    changes the bytes, so distinct scales give distinct sha256 digests."""
    return trimesh.creation.box(extents=(scale, scale * 1.3, scale * 0.7)).export(file_type="glb")


def _post_output(c, task_id, slug, data, *, meta=None, name=None, filename="asset.glb"):
    form = {"task_id": str(task_id), "generator_slug": slug, "meta": json.dumps(meta or {})}
    if name is not None:
        form["generator_name"] = name
    return c.post(
        "/api/outputs", data=form, files={"file": (filename, data, GLB_MIME)}, headers=ADMIN
    )


def _submit(c, task_id, slug, data, *, meta=None):
    return c.post(
        "/api/submit",
        data={"task_id": str(task_id), "generator_slug": slug, "meta": json.dumps(meta or {})},
        files={"file": ("community.glb", data, GLB_MIME)},
    )


def _run_scorers(output_ids):
    """The admissibility passes an operator runs after ingest. Structural is the real scorer over
    the stored bytes; semantic is a paid VLM call, so an admitting verdict stands in for it."""
    with SessionLocal() as db:
        structural.evaluate_outputs(db, list(output_ids))
        for oid in output_ids:
            structural.upsert_verdict(db, oid, "semantic", Verdict(True), "audit-mock")
        db.commit()


def _new_task(c, tag, suffix=""):
    """Create a category + task through the JSON ingestion API; return (slug, category_id, task_id)."""
    slug = f"audit-{tag}{suffix}"
    rc = c.post(
        "/api/categories", json={"slug": slug, "name": f"Audit {tag}{suffix}"}, headers=ADMIN
    )
    assert rc.status_code == 200, rc.text
    rt = c.post(
        "/api/tasks",
        json={"category": slug, "title": f"Task {tag}{suffix}", "prompt": "a plant"},
        headers=ADMIN,
    )
    assert rt.status_code == 200, rt.text
    assert rt.json()["category"] == slug
    return slug, rc.json()["id"], rt.json()["id"]


def _task_output_ids(task_id):
    with SessionLocal() as db:
        return sorted(
            db.execute(select(ModelOutput.id).where(ModelOutput.task_id == task_id)).scalars()
        )


@pytest.fixture
def env(monkeypatch):
    """A client plus a unique tag. Attention checks off (GOLD_RATE=0 is the documented off switch)
    so every ballot is a real one; the 'overall' criterion every ballot needs is ensured."""
    init_db()
    with SessionLocal() as db:
        if db.execute(select(Criterion).where(Criterion.slug == "overall")).first() is None:
            db.add(Criterion(slug="overall", name="Overall"))
            db.commit()
    monkeypatch.setattr(config, "GOLD_RATE", 0.0)
    return TestClient(app, raise_server_exceptions=False), uuid.uuid4().hex[:10]


# ------------------------------------------------------------------- positive end-to-end flows


def test_ingest_vote_recompute_leaderboard_and_export_round_trip(env):
    c, tag = env
    cat, _cat_id, tid = _new_task(c, tag)
    slug_a, slug_b = f"trellis-{tag}-a", f"trellis-{tag}-b"
    bytes_a, bytes_b = _glb(1.0), _glb(2.0)

    # The ingestion API is token-gated.
    assert _post_output(c, tid, slug_a, bytes_a).status_code == 200  # positive control
    unauth = c.post(
        "/api/outputs",
        data={"task_id": str(tid), "generator_slug": slug_a},
        files={"file": ("x.glb", bytes_a, GLB_MIME)},
    )
    assert unauth.status_code == 401

    rb = _post_output(c, tid, slug_b, bytes_b)
    assert rb.status_code == 200
    body_b = rb.json()
    assert body_b["created"] is True
    assert body_b["format"] == "glb"
    assert body_b["meta"] == {
        "sha256": hashlib.sha256(bytes_b).hexdigest(),
        "ingested": True,
        "kind": "mesh",
        "vertices": 8,
        "meshes": 1,
    }
    ids = _task_output_ids(tid)
    assert len(ids) == 2

    # Fail-closed gate: nothing is servable until the scorers have spoken...
    assert c.get(f"/api/next?category={cat}").status_code == 404
    _run_scorers(ids)
    # ...and the ingest path classified both slugs into the same votable paradigm.
    with SessionLocal() as db:
        paradigms = {
            g.slug: g.paradigm
            for g in db.execute(
                select(Generator).where(Generator.slug.in_([slug_a, slug_b]))
            ).scalars()
        }
    assert paradigms == {slug_a: "image_recon", slug_b: "image_recon"}

    nxt = c.get(f"/api/next?category={cat}")
    assert nxt.status_code == 200
    ballot = nxt.json()
    shown = {ballot["a"]["output_id"], ballot["b"]["output_id"]}
    assert shown == set(ids)
    for side in ("a", "b"):
        assert ballot[side]["url"] == f"/media/o/{ballot[side]['output_id']}.glb"
        assert ballot[side]["lod_url"] is None
        assert c.get(ballot[side]["url"]).status_code == 200
    assert ballot["task"]["title"] == f"Task {tag}"
    assert ballot["criterion"]["slug"] == "overall"
    assert tag not in json.dumps({"a": ballot["a"], "b": ballot["b"]})  # anonymised

    with SessionLocal() as db:
        gen_of = {o.id: o.generator.slug for o in db.query(ModelOutput).filter_by(task_id=tid)}
    winner_slug = gen_of[ballot["a"]["output_id"]]
    loser_slug = gen_of[ballot["b"]["output_id"]]

    vote = c.post(
        f"/api/vote?category={cat}", json={"comparison_id": ballot["comparison_id"], "winner": "a"}
    )
    assert vote.status_code == 200
    vb = vote.json()
    assert vb["status"] == "ok"
    assert vb["reveal"] == {"a": {"name": winner_slug}, "b": {"name": loser_slug}, "winner": "a"}
    assert vb["next"] is None  # the only pairing in this category has been voted
    dup = c.post("/api/vote", json={"comparison_id": ballot["comparison_id"], "winner": "b"})
    assert dup.status_code == 409

    # The online Elo moved by exactly K/2 each way (equal priors -> expected score 0.5).
    with SessionLocal() as db:
        elo = {
            slug: (rating, games)
            for slug, rating, games in db.execute(
                select(Generator.slug, Rating.elo, Rating.n_games)
                .join(Generator, Generator.id == Rating.generator_id)
                .where(Generator.slug.in_([slug_a, slug_b]), Rating.category_id.is_(None))
            ).all()
        }
    half_k = config.ELO_K / 2
    assert elo == {winner_slug: (1000.0 + half_k, 1), loser_slug: (1000.0 - half_k, 1)}

    assert c.post("/admin/recompute", data={"token": "wrong"}).status_code == 401
    rec = c.post("/admin/recompute", data={"token": TOKEN})
    assert rec.status_code == 200
    assert rec.json()["status"] == "recomputed"

    board = c.get(f"/api/leaderboard?category={cat}").json()
    rows = {r["generator"]: r for r in board["rows"]}
    assert set(rows) == {winner_slug, loser_slug}
    assert rows[winner_slug]["rank"] == 1
    assert rows[loser_slug]["rank"] == 2
    assert rows[winner_slug]["n_games"] == rows[loser_slug]["n_games"] == 1
    assert rows[winner_slug]["bt_score"] > 1000.0 > rows[loser_slug]["bt_score"]
    # Two entrants, one decisive game, symmetric prior: the fit is symmetric about 1000.
    assert rows[winner_slug]["bt_score"] + rows[loser_slug]["bt_score"] == pytest.approx(
        2000.0, abs=0.2
    )

    exported = [v for v in c.get("/api/export.json").json()["votes"] if v["task"] == f"Task {tag}"]
    assert len(exported) == 1
    rec0 = exported[0]
    assert (rec0["generator_a"], rec0["generator_b"], rec0["winner"]) == (
        winner_slug,
        loser_slug,
        "a",
    )
    assert rec0["category"] == cat


def test_reingesting_identical_bytes_is_deduplicated(env):
    c, tag = env
    _cat, _cid, tid = _new_task(c, tag)
    slug = f"trellis-{tag}"
    first = _post_output(c, tid, slug, _glb(1.0)).json()
    again = _post_output(c, tid, slug, _glb(1.0)).json()
    other = _post_output(c, tid, slug, _glb(2.0)).json()
    assert first["created"] is True
    assert (again["created"], again["id"]) == (False, first["id"])
    assert other["created"] is True and other["id"] != first["id"]  # positive control
    assert _task_output_ids(tid) == sorted([first["id"], other["id"]])


def test_kwise_ballot_resolves_into_three_relations(env):
    c, tag = env
    cat, _cid, tid = _new_task(c, tag)
    slugs = [f"trellis-{tag}-{i}" for i in range(4)]
    for i, s in enumerate(slugs):
        assert _post_output(c, tid, s, _glb(1.0 + i)).status_code == 200
    ids = _task_output_ids(tid)
    _run_scorers(ids)

    k = c.get(f"/api/next?category={cat}&set=kwise")
    assert k.status_code == 200
    kb = k.json()
    assert kb["kind"] == "kwise"
    shown = [o["output_id"] for o in kb["outputs"]]
    assert sorted(shown) == ids

    bogus = c.post("/api/kvote", json={"ballot_id": kb["ballot_id"], "best_output_id": 10**9})
    assert bogus.status_code == 400
    best = shown[2]
    res = c.post(
        f"/api/kvote?category={cat}&set=kwise",
        json={"ballot_id": kb["ballot_id"], "best_output_id": best},
    )
    assert res.status_code == 200
    with SessionLocal() as db:
        slug_of = {o.id: o.generator.slug for o in db.query(ModelOutput).filter_by(task_id=tid)}
        comps = (
            db.execute(select(Comparison).where(Comparison.ballot_id == kb["ballot_id"]))
            .scalars()
            .all()
        )
        assert sorted(cp.output_b_id for cp in comps) == sorted(set(ids) - {best})
        assert {cp.output_a_id for cp in comps} == {best}
        winners = {
            v.winner
            for v in db.execute(
                select(Vote).where(Vote.comparison_id.in_([cp.id for cp in comps]))
            ).scalars()
        }
        assert winners == {"a"}
        kbal = db.get(KBallot, kb["ballot_id"])
        assert (kbal.resolved, kbal.best_output_id) == (True, best)
    assert res.json()["reveal"] == {
        "outputs": [{"output_id": oid, "name": slug_of[oid]} for oid in shown],
        "best_output_id": best,
    }
    again = c.post("/api/kvote", json={"ballot_id": kb["ballot_id"], "best_output_id": best})
    assert again.status_code == 409


def test_hidden_output_is_withheld_from_media_and_ballots_until_restored(env):
    c, tag = env
    cat, _cid, tid = _new_task(c, tag)
    for i in range(3):
        assert _post_output(c, tid, f"trellis-{tag}-{i}", _glb(1.0 + i)).status_code == 200
    ids = _task_output_ids(tid)
    _run_scorers(ids)
    hidden = ids[0]
    assert c.get(f"/media/o/{hidden}.glb").status_code == 200  # positive control

    assert c.post(f"/admin/outputs/{hidden}/hide", data={"token": "nope"}).status_code == 401
    h = c.post(f"/admin/outputs/{hidden}/hide", data={"token": TOKEN}, follow_redirects=False)
    assert h.status_code == 303
    assert c.get(f"/media/o/{hidden}.glb").status_code == 404
    assert c.get(f"/media/o/{ids[1]}.glb").status_code == 200

    nb = c.get(f"/api/next?category={cat}").json()
    assert {nb["a"]["output_id"], nb["b"]["output_id"]} == {ids[1], ids[2]}
    v = c.post("/api/vote", json={"comparison_id": nb["comparison_id"], "winner": "tie"})
    assert v.status_code == 200
    assert c.get(f"/api/next?category={cat}").status_code == 404  # only a hidden pairing left

    r = c.post(f"/admin/outputs/{hidden}/restore", data={"token": TOKEN}, follow_redirects=False)
    assert r.status_code == 303
    assert c.get(f"/media/o/{hidden}.glb").status_code == 200
    nb2 = c.get(f"/api/next?category={cat}").json()
    assert hidden in {nb2["a"]["output_id"], nb2["b"]["output_id"]}


def test_submission_moderation_round_trip(env):
    c, tag = env
    _cat, _cid, tid = _new_task(c, tag)
    slug = f"trellis-{tag}"
    keep, drop = _glb(1.0), _glb(2.0)

    s1 = _submit(c, tid, slug, keep, meta={"sha256": "forged", "seed": 7})
    s2 = _submit(c, tid, slug, drop)
    assert s1.status_code == s2.status_code == 200
    assert s1.json()["status"] == "pending"
    id1, id2 = s1.json()["submission_id"], s2.json()["submission_id"]
    unknown_task = _submit(c, 10**9, slug, keep)
    assert unknown_task.status_code == 400

    assert c.get("/api/submissions?status=pending").status_code == 401
    listed = c.get("/api/submissions?status=pending", headers=ADMIN).json()["submissions"]
    mine = {s["id"]: s for s in listed if s["task_id"] == tid}
    assert set(mine) == {id1, id2}
    assert mine[id1]["generator_slug"] == slug
    assert mine[id1]["format"] == "glb"
    assert mine[id1]["status"] == "pending"

    rj = c.post(
        f"/admin/submissions/{id2}/reject",
        data={"token": TOKEN, "note": "dup"},
        follow_redirects=False,
    )
    assert rj.status_code == 303
    assert c.post(f"/admin/submissions/{id2}/reject", data={"token": TOKEN}).status_code == 400

    ap = c.post(f"/admin/submissions/{id1}/approve", data={"token": TOKEN}, follow_redirects=False)
    assert ap.status_code == 303
    assert c.post(f"/admin/submissions/{id1}/approve", data={"token": TOKEN}).status_code == 400

    with SessionLocal() as db:
        sub1, sub2 = db.get(Submission, id1), db.get(Submission, id2)
        assert (sub2.status, sub2.review_note, sub2.model_output_id) == ("rejected", "dup", None)
        assert sub1.status == "approved"
        out = db.get(ModelOutput, sub1.model_output_id)
        assert out.task_id == tid and out.generator.slug == slug
        out_id = out.id
        meta = json.loads(out.meta_json)
    # The submitter cannot restate the server-computed digest; their own keys survive.
    assert meta["sha256"] == hashlib.sha256(keep).hexdigest()
    assert (meta["seed"], meta["submitted"], meta["vertices"]) == (7, True, 8)
    assert c.get(f"/media/o/{out_id}.glb").status_code == 200


def test_python_client_drives_the_ingestion_api(env, tmp_path):
    c, tag = env
    client = Taxon3DClient("http://testserver", admin_token=TOKEN)
    client._http.close()
    client._http = c  # TestClient is an httpx.Client bound to the in-process app
    cat = f"audit-{tag}"
    assert client.health()["status"] == "ok"
    assert client.upsert_category(cat, "Client Cat")["slug"] == cat
    task = client.create_task(cat, f"Client task {tag}", "a fern")
    asset = tmp_path / "fern.glb"
    asset.write_bytes(_glb(1.5))
    out = client.register_output(task["id"], f"trellis-{tag}", asset, meta={"seed": 3})
    assert out["created"] is True
    assert out["meta"]["seed"] == 3
    assert out["meta"]["sha256"] == hashlib.sha256(asset.read_bytes()).hexdigest()
    again = client.register_output(task["id"], f"trellis-{tag}", asset, meta={"seed": 3})
    assert (again["created"], again["id"]) == (False, out["id"])
    listed = {t["id"]: t for t in client.list_tasks()}
    assert listed[task["id"]]["n_outputs"] == 1
    assert listed[task["id"]]["category"] == cat
    assert client.recompute()["status"] == "recomputed"
    assert isinstance(client.leaderboard(category=cat), list)
    assert cat in {m["slug"] for m in client.meta()["categories"]}


# --------------------------------------------------------------------- reproduced bugs (xfail)


@pytest.mark.xfail(
    strict=True,
    reason="ingest.register_output lets caller meta overwrite the computed sha256, so "
    "re-posting identical bytes is not deduplicated",
)
def test_caller_meta_sha256_does_not_defeat_dedup(env):
    c, tag = env
    _cat, _cid, tid = _new_task(c, tag)
    data = _glb(1.0)
    meta = {"sha256": "hash-of-the-pipeline-input-photo"}
    first = _post_output(c, tid, f"trellis-{tag}", data, meta=meta)
    assert first.status_code == 200 and first.json()["created"] is True  # positive control
    again = _post_output(c, tid, f"trellis-{tag}", data, meta=meta).json()
    assert (again["created"], again["id"]) == (False, first.json()["id"])


@pytest.mark.xfail(
    strict=True,
    reason="ingest.register_output lets caller meta set sha256, so new bytes are falsely "
    "deduplicated against an unrelated output and silently dropped",
)
def test_caller_meta_sha256_cannot_make_new_bytes_vanish(env):
    c, tag = env
    _cat, _cid, tid = _new_task(c, tag)
    x, y = _glb(1.0), _glb(2.0)
    first = _post_output(
        c, tid, f"trellis-{tag}", x, meta={"sha256": hashlib.sha256(y).hexdigest()}
    )
    assert first.status_code == 200 and first.json()["created"] is True  # positive control
    second = _post_output(c, tid, f"trellis-{tag}", y).json()
    assert second["created"] is True
    assert second["id"] != first.json()["id"]


@pytest.mark.xfail(
    strict=True,
    reason="submissions.approve upserts the generator without classifying its paradigm, so an "
    "approved community output is off the vote roster and never served",
)
def test_approved_submission_reaches_the_arena(env):
    c, tag = env
    # Positive control: the SAME kind of slugs through the admin ingest path are served.
    cat1, _c1, t1 = _new_task(c, tag, "-ingest")
    for i in range(2):
        assert _post_output(c, t1, f"trellis-{tag}-ing{i}", _glb(1.0 + i)).status_code == 200
    _run_scorers(_task_output_ids(t1))
    assert c.get(f"/api/next?category={cat1}").status_code == 200

    cat2, _c2, t2 = _new_task(c, tag, "-community")
    for i in range(2):
        sid = _submit(c, t2, f"trellis-{tag}-com{i}", _glb(3.0 + i)).json()["submission_id"]
        ap = c.post(
            f"/admin/submissions/{sid}/approve", data={"token": TOKEN}, follow_redirects=False
        )
        assert ap.status_code == 303
    approved = _task_output_ids(t2)
    assert len(approved) == 2
    _run_scorers(approved)
    served = c.get(f"/api/next?category={cat2}")
    assert served.status_code == 200
    assert {served.json()["a"]["output_id"], served.json()["b"]["output_id"]} == set(approved)


@pytest.mark.xfail(
    strict=True,
    reason="submitter-supplied meta {'lod': true} survives approval, so the ballot advertises "
    "a /media/o/{id}.lod.glb that 404s",
)
def test_submitter_meta_cannot_advertise_a_missing_lod(env):
    c, tag = env
    # Generators already on the roster (classified by the ingest path) so approval keeps them.
    _cat1, _c1, t1 = _new_task(c, tag, "-ingest")
    slugs = [f"trellis-{tag}-{i}" for i in range(2)]
    for i, s in enumerate(slugs):
        assert _post_output(c, t1, s, _glb(1.0 + i)).status_code == 200

    cat2, _c2, t2 = _new_task(c, tag, "-community")
    for i, s in enumerate(slugs):
        sid = _submit(c, t2, s, _glb(5.0 + i), meta={"lod": True}).json()["submission_id"]
        ap = c.post(
            f"/admin/submissions/{sid}/approve", data={"token": TOKEN}, follow_redirects=False
        )
        assert ap.status_code == 303
    _run_scorers(_task_output_ids(t2))
    ballot = c.get(f"/api/next?category={cat2}")
    assert ballot.status_code == 200  # positive control: the approved pair is served
    payload = ballot.json()
    for side in ("a", "b"):
        assert c.get(payload[side]["url"]).status_code == 200  # the full mesh is fine
        lod = payload[side]["lod_url"]
        assert lod is None or c.get(lod).status_code == 200


@pytest.mark.xfail(
    strict=True,
    reason="service.generator_display_names disambiguates by the slug tail after the first '-', "
    "so two same-named generators can still get one identical label",
)
def test_same_named_generators_get_distinct_display_names(env):
    c, tag = env
    cat, _cid, tid = _new_task(c, tag)
    name = f"Model {tag}"
    slug_a, slug_b = f"fal-trellis{tag}", f"replicate-trellis{tag}"
    assert _post_output(c, tid, slug_a, _glb(1.0), name=name).status_code == 200
    assert _post_output(c, tid, slug_b, _glb(2.0), name=name).status_code == 200
    _run_scorers(_task_output_ids(tid))
    ballot = c.get(f"/api/next?category={cat}").json()
    vote = c.post("/api/vote", json={"comparison_id": ballot["comparison_id"], "winner": "a"})
    assert vote.status_code == 200
    assert c.post("/admin/recompute", data={"token": TOKEN}).status_code == 200
    rows = c.get(f"/api/leaderboard?category={cat}").json()["rows"]
    assert len(rows) == 2  # positive control: both entrants are on the board
    assert all(r["generator"].startswith(name) for r in rows)
    reveal = vote.json()["reveal"]
    assert reveal["a"]["name"] != reveal["b"]["name"]
    assert rows[0]["generator"] != rows[1]["generator"]


def _admin_case_duplicate_category(c, tag):
    form = {"token": TOKEN, "slug": f"audit-dup-{tag}", "name": "Dup"}

    def post():
        return c.post("/admin/category", data=form, follow_redirects=False)

    return post(), post


def _admin_case_duplicate_generator(c, tag):
    form = {"token": TOKEN, "slug": f"audit-gen-{tag}", "name": "Gen"}

    def post():
        return c.post("/admin/generator", data=form, follow_redirects=False)

    return post(), post


def _admin_case_task_unknown_category(c, tag):
    _slug, cat_id, _tid = _new_task(c, tag)

    def post(category_id):
        return c.post(
            "/admin/task",
            data={"token": TOKEN, "category_id": str(category_id), "title": "t", "prompt": "p"},
            follow_redirects=False,
        )

    return post(cat_id), lambda: post(10**9)


def _admin_case_output_unknown_task(c, tag):
    _slug, _cat_id, tid = _new_task(c, tag)
    gen = _post_output(c, tid, f"trellis-{tag}", _glb(1.0)).json()["generator_id"]

    def post(task_id, scale):
        return c.post(
            "/admin/output",
            data={"token": TOKEN, "task_id": str(task_id), "generator_id": str(gen)},
            files={"file": ("x.glb", _glb(scale), GLB_MIME)},
            follow_redirects=False,
        )

    return post(tid, 2.0), lambda: post(10**9, 3.0)


@pytest.mark.xfail(
    strict=True,
    reason="admin form routes commit unvalidated input, so a duplicate slug or a dangling id is "
    "an IntegrityError 500 instead of a 4xx",
)
@pytest.mark.parametrize(
    "case",
    [
        _admin_case_duplicate_category,
        _admin_case_duplicate_generator,
        _admin_case_task_unknown_category,
        _admin_case_output_unknown_task,
    ],
    ids=["dup-category", "dup-generator", "task-unknown-category", "output-unknown-task"],
)
def test_admin_forms_reject_bad_input_with_a_client_error(env, case):
    c, tag = env
    ok, bad = case(c, tag)
    assert ok.status_code == 303  # positive control: the valid form is accepted
    resp = bad()
    assert 400 <= resp.status_code < 500, resp.status_code


@pytest.mark.xfail(
    strict=True,
    reason="ingest._validate_molecular accepts an mmCIF whose _atom_site loop has zero atoms "
    "(stored with atoms: 0)",
)
def test_mmcif_without_atoms_is_rejected(env):
    c, tag = env
    _cat, _cid, tid = _new_task(c, tag)
    header = "data_x\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
    good = _post_output(
        c, tid, f"trellis-{tag}-ok", (header + "ATOM 1 C\n").encode(), filename="ok.cif"
    )
    assert good.status_code == 200 and good.json()["meta"]["atoms"] == 1  # positive control
    pdb_empty = _post_output(c, tid, f"trellis-{tag}-pdb", b"HEADER x\nEND\n", filename="e.pdb")
    assert pdb_empty.status_code == 400  # the same contract, already enforced for PDB
    empty = _post_output(c, tid, f"trellis-{tag}-cif", header.encode(), filename="empty.cif")
    assert empty.status_code == 400, empty.json()
