"""Correctness review of `app/routes/vote.py` (2026-12-15).

Each defect below was reproduced against the unfixed module first; every regression test sits
beside a positive control that the valid path still answers as before.

1. `/api/kvote` checked `ballot.resolved` and then wrote, so two requests for one ballot that
   both read it unresolved each expanded it into best-beats-loser votes: the ballot counted
   twice on the board. `/api/vote` is protected by `Vote.comparison_id` being UNIQUE; the
   k-wise path had nothing.
2. `_arena_lod_url` read `meta_json` and called `.get` on whatever it decoded, so a row holding
   a JSON array, string or number raised AttributeError and 500'd every ballot shape that
   serves that output without the pool predicate (calibration, gold).
3. Ids from a request body or a media URL went straight to `db.get`, so one the database
   integer cannot hold (SQLite: past 2**63-1; Postgres INTEGER: past 2**31-1) was a 500
   instead of the route's own "unknown" 404.
4. The media routes compared `If-None-Match` with `==`, so the list and weak forms RFC 9110
   defines (`"x", "y"`, `W/"x"`, `*`) re-downloaded a mesh the client already holds.
5. `/media/o/{id}.lod.{ext}` for a non-GLB output served the FULL asset, because
   `mesh_lod.lod_path` returns a non-GLB path unchanged — the silent fallback that route's
   docstring says it must never be.
"""

from __future__ import annotations

import json
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select

from app import config, service
from app.database import SessionLocal, init_db
from app.main import SESSION_COOKIE, app
from app.models import (
    CalibrationPair,
    Category,
    Comparison,
    Criterion,
    Generator,
    KBallot,
    ModelOutput,
    Task,
    Vote,
)
from app.routes import vote as vote_mod


def setup_module(_m):
    init_db()


def _client(sid: str | None = None) -> tuple[TestClient, str]:
    sid = sid or uuid.uuid4().hex
    c = TestClient(app)
    c.cookies.set(SESSION_COOKIE, sid)
    return c, sid


def _criterion(db) -> Criterion:
    crit = db.execute(select(Criterion).where(Criterion.slug == "overall")).scalars().first()
    if crit is None:
        crit = Criterion(slug="overall", name="Overall")
        db.add(crit)
        db.flush()
    return crit


def _seed_task(db, n_outputs: int, *, fmt: str = "glb", metas=None) -> tuple[Task, list]:
    """A fresh category + task with `n_outputs` outputs, each from its own generator."""
    tag = uuid.uuid4().hex[:10]
    cat = Category(slug=f"vrc-cat-{tag}", name=f"VRC {tag}")
    db.add(cat)
    db.flush()
    task = Task(category_id=cat.id, title=f"vrc-task-{tag}", prompt="p")
    db.add(task)
    db.flush()
    outs = []
    for i in range(n_outputs):
        g = Generator(slug=f"vrc-g{i}-{tag}", name=f"VRC G{i} {tag}")
        db.add(g)
        db.flush()
        o = ModelOutput(
            task_id=task.id,
            generator_id=g.id,
            asset_path=f"vrc/{tag}_{i}.{fmt}",
            asset_format=fmt,
            meta_json=(metas[i] if metas else "{}"),
        )
        db.add(o)
        outs.append(o)
    db.flush()
    return task, outs


# --------------------------------------------------------------------- 1. k-wise double resolve


def _seed_kballot(sid: str) -> tuple[int, list[int]]:
    with SessionLocal() as db:
        task, outs = _seed_task(db, 4)
        crit = _criterion(db)
        ballot = KBallot(
            task_id=task.id,
            criterion_id=crit.id,
            session_id=sid,
            output_ids_json=json.dumps([o.id for o in outs]),
        )
        db.add(ballot)
        db.commit()
        return ballot.id, [o.id for o in outs]


def _votes_for_ballot(ballot_id: int) -> int:
    with SessionLocal() as db:
        return db.execute(
            select(func.count(Vote.id))
            .join(Comparison, Comparison.id == Vote.comparison_id)
            .where(Comparison.ballot_id == ballot_id)
        ).scalar_one()


def test_kvote_resolved_by_a_concurrent_request_is_not_counted_twice():
    """The request reads the ballot unresolved; a concurrent request for the same ballot then
    resolves and commits it before this one writes. Reproduced by running that competitor in
    its own session the moment this request's session loads the ballot row."""
    client, sid = _client()
    ballot_id, ids = _seed_kballot(sid)
    fired = {"n": 0}

    def competitor(target, _context):
        if target.id != ballot_id or fired["n"]:
            return
        fired["n"] += 1
        with SessionLocal() as other:
            b = other.get(KBallot, ballot_id)
            service.resolve_kballot(other, b, ids[0], sid)
            other.commit()

    event.listen(KBallot, "load", competitor)
    try:
        r = client.post("/api/kvote", json={"ballot_id": ballot_id, "best_output_id": ids[0]})
    finally:
        event.remove(KBallot, "load", competitor)
    assert fired["n"] == 1, "the competitor never ran, so this test observed nothing"
    assert r.status_code == 409, r.text
    assert r.json() == {"detail": "Ballot already resolved"}
    assert _votes_for_ballot(ballot_id) == 3  # the competitor's three, not six


def test_kvote_positive_control_resolves_once_and_then_409s():
    client, sid = _client()
    ballot_id, ids = _seed_kballot(sid)
    r = client.post("/api/kvote", json={"ballot_id": ballot_id, "best_output_id": ids[2]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok"
    assert body["reveal"]["best_output_id"] == ids[2]
    assert [o["output_id"] for o in body["reveal"]["outputs"]] == ids
    assert _votes_for_ballot(ballot_id) == 3
    with SessionLocal() as db:
        b = db.get(KBallot, ballot_id)
        assert b.resolved is True and b.best_output_id == ids[2]
    again = client.post("/api/kvote", json={"ballot_id": ballot_id, "best_output_id": ids[2]})
    assert again.status_code == 409
    assert _votes_for_ballot(ballot_id) == 3


def test_kvote_all_bad_resolves_with_no_relations():
    client, sid = _client()
    ballot_id, ids = _seed_kballot(sid)
    r = client.post("/api/kvote", json={"ballot_id": ballot_id, "best_output_id": None})
    assert r.status_code == 200, r.text
    assert r.json()["reveal"]["best_output_id"] is None
    assert _votes_for_ballot(ballot_id) == 0
    with SessionLocal() as db:
        assert db.get(KBallot, ballot_id).resolved is True


def test_kvote_pick_outside_the_ballot_is_400_and_leaves_it_open():
    client, sid = _client()
    ballot_id, ids = _seed_kballot(sid)
    r = client.post("/api/kvote", json={"ballot_id": ballot_id, "best_output_id": max(ids) + 999})
    assert r.status_code == 400
    with SessionLocal() as db:
        assert db.get(KBallot, ballot_id).resolved is False
    # positive control: the same ballot still accepts a valid pick afterwards
    ok = client.post("/api/kvote", json={"ballot_id": ballot_id, "best_output_id": ids[1]})
    assert ok.status_code == 200, ok.text


# ------------------------------------------------------------- 2. non-object meta_json on a ballot


@pytest.mark.parametrize("raw", ["[1]", '"lod"', "3", "true"])
def test_lod_url_is_none_for_meta_that_is_not_an_object(raw):
    o = ModelOutput(id=1, asset_format="glb", meta_json=raw)
    assert vote_mod._arena_lod_url(o) is None


def test_lod_url_positive_control_reads_an_object():
    assert (
        vote_mod._arena_lod_url(ModelOutput(id=7, asset_format="glb", meta_json='{"lod": true}'))
        == "/media/o/7.lod.glb"
    )
    assert vote_mod._arena_lod_url(ModelOutput(id=7, asset_format="glb", meta_json="[]")) is None


@pytest.fixture()
def calibration_pair():
    """Seed a one-pair calibration set with the given metas; restore the rows afterwards.

    The suite shares one database, and a row holding non-object meta left behind breaks every
    later test that builds the open vote pool (see the PR's note on `sourcing.untextured_flag`),
    so the seeded outputs get plain `{}` meta and their task is retired at teardown."""
    seeded: list[int] = []

    def seed(meta_a: str, meta_b: str = "{}") -> None:
        with SessionLocal() as db:
            for t in (Vote, Comparison, CalibrationPair):
                db.query(t).delete()
            task, (oa, ob) = _seed_task(db, 2, metas=[meta_a, meta_b])
            crit = _criterion(db)
            db.add(
                CalibrationPair(
                    task_id=task.id, output_a_id=oa.id, output_b_id=ob.id, criterion_id=crit.id
                )
            )
            db.commit()
            seeded.extend([oa.id, ob.id])

    yield seed
    with SessionLocal() as db:
        for oid in seeded:
            o = db.get(ModelOutput, oid)
            o.meta_json = "{}"
            o.task.active = False
        db.query(CalibrationPair).filter(CalibrationPair.output_a_id.in_(seeded)).delete()
        db.commit()


def test_calibration_ballot_with_a_non_object_meta_is_served(calibration_pair):
    calibration_pair("[1]")
    client, _ = _client()
    r = client.get("/api/next?set=calibration")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["progress"] == {"voted": 0, "total": 1}
    assert body["a"]["lod_url"] is None and body["b"]["lod_url"] is None


def test_calibration_ballot_positive_control_advertises_lod_on_both(calibration_pair):
    calibration_pair('{"lod": true}', '{"lod": 1}')
    client, _ = _client()
    body = client.get("/api/next?set=calibration").json()
    assert body["a"]["lod_url"] == f"/media/o/{body['a']['output_id']}.lod.glb"
    assert body["b"]["lod_url"] == f"/media/o/{body['b']['output_id']}.lod.glb"


# --------------------------------------------------------------------- 3. ids the DB cannot hold


HUGE = [2**63, 2**64 + 5, -(2**63) - 1]


@pytest.mark.parametrize("big", HUGE)
def test_vote_on_an_id_the_database_cannot_hold_is_404(big):
    client, _ = _client()
    r = client.post("/api/vote", json={"comparison_id": big, "winner": "a"})
    assert r.status_code == 404, r.text
    assert r.json() == {"detail": "Unknown comparison"}


@pytest.mark.parametrize("big", HUGE)
def test_kvote_on_an_id_the_database_cannot_hold_is_404(big):
    client, _ = _client()
    r = client.post("/api/kvote", json={"ballot_id": big, "best_output_id": None})
    assert r.status_code == 404, r.text
    assert r.json() == {"detail": "Unknown ballot"}


@pytest.mark.parametrize("route", ["/media/o/{}.glb", "/media/o/{}.lod.glb"])
@pytest.mark.parametrize("big", [2**63, 2**70])
def test_media_on_an_id_the_database_cannot_hold_is_404(route, big):
    r = TestClient(app).get(route.format(big))
    assert r.status_code == 404, r.text
    assert r.json() == {"detail": "Unknown output"}


@pytest.mark.parametrize(
    "value,expected",
    [
        (0, True),
        (1, True),
        (2**31 - 1, True),
        (-(2**31), True),
        (2**31, False),
        (-(2**31) - 1, False),
        (2**63, False),
    ],
)
def test_storable_id_bounds_are_the_portable_integer_column(value, expected):
    """Postgres INTEGER is 32-bit signed, the narrowest engine the app runs on; a value past it
    raises DataError there, so no row can have it and the lookup is answered as a miss."""
    assert vote_mod._storable_id(value) is expected


def test_unknown_but_storable_ids_positive_control_still_404():
    client, _ = _client()
    assert client.post("/api/vote", json={"comparison_id": 2**31 - 1, "winner": "a"}).json() == {
        "detail": "Unknown comparison"
    }
    assert TestClient(app).get(f"/media/o/{2**31 - 1}.glb").status_code == 404


# ----------------------------------------------------------------- 4. If-None-Match list / weak


def _write_asset(rel: str, data: bytes) -> None:
    # The routes bind `storage` at import, rooted at the suite's config.ASSET_DIR, so fixture
    # files go there (under a fresh name) rather than into a repointed tmp dir.
    p = config.ASSET_DIR / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


@pytest.fixture()
def local_glb():
    rel = f"vrc/{uuid.uuid4().hex}.glb"
    _write_asset(rel, b"glTF-full")
    _write_asset(rel.replace(".glb", ".lod.glb"), b"glTF-lod")
    with SessionLocal() as db:
        _task, (o,) = _seed_task(db, 1)
        o.asset_path = rel
        db.commit()
        oid = o.id
    yield oid
    for r in (rel, rel.replace(".glb", ".lod.glb")):
        (config.ASSET_DIR / r).unlink(missing_ok=True)


class _FakeRemote:
    remote = True

    def __init__(self, body: bytes):
        self.body = body

    def read(self, rel):
        return self.body

    def exists(self, rel):
        return True


@pytest.mark.parametrize("route", ["/media/o/{}.glb", "/media/o/{}.lod.glb"])
def test_if_none_match_list_weak_and_star_forms_are_304(local_glb, route):
    url = route.format(local_glb)
    first = TestClient(app).get(url)
    assert first.status_code == 200
    etag = first.headers["etag"]
    for header in (f'"nope", {etag}', f"W/{etag}", f'W/"x" ,W/{etag}', "*"):
        r = TestClient(app).get(url, headers={"If-None-Match": header})
        assert r.status_code == 304, (header, r.status_code)
        assert r.headers["etag"] == etag


@pytest.mark.parametrize("route", ["/media/o/{}.glb", "/media/o/{}.lod.glb"])
def test_if_none_match_on_remote_storage(monkeypatch, local_glb, route):
    monkeypatch.setattr(vote_mod, "storage", _FakeRemote(b"glTF-remote"))
    url = route.format(local_glb)
    first = TestClient(app).get(url)
    assert first.status_code == 200 and first.content == b"glTF-remote"
    etag = first.headers["etag"]
    assert TestClient(app).get(url, headers={"If-None-Match": f'"a", W/{etag}'}).status_code == 304
    assert TestClient(app).get(url, headers={"If-None-Match": '"a"'}).status_code == 200


@pytest.mark.parametrize("route", ["/media/o/{}.glb", "/media/o/{}.lod.glb"])
def test_if_none_match_positive_controls(local_glb, route):
    url = route.format(local_glb)
    etag = TestClient(app).get(url).headers["etag"]
    assert TestClient(app).get(url, headers={"If-None-Match": etag}).status_code == 304
    for header in ('"other"', 'W/"other"', "", etag[1:-1], f'{etag[:-1]}x"'):
        r = TestClient(app).get(url, headers={"If-None-Match": header})
        assert r.status_code == 200, (header, r.status_code)


# ------------------------------------------------------------------ 5. LOD route on a non-GLB


def test_lod_route_does_not_serve_the_full_asset_of_a_non_glb():
    rel = f"vrc/{uuid.uuid4().hex}.ply"
    _write_asset(rel, b"ply-full-bytes")
    with SessionLocal() as db:
        _task, (o,) = _seed_task(db, 1, fmt="ply")
        o.asset_path = rel
        db.commit()
        oid = o.id
    try:
        r = TestClient(app).get(f"/media/o/{oid}.lod.ply")
        assert r.status_code == 404, r.content
        assert r.json() == {"detail": "No LOD for this output"}
        # positive control: the full asset is still served at its own URL
        full = TestClient(app).get(f"/media/o/{oid}.ply")
        assert full.status_code == 200 and full.content == b"ply-full-bytes"
    finally:
        (config.ASSET_DIR / rel).unlink(missing_ok=True)


def test_lod_route_on_remote_storage_does_not_serve_the_full_asset_of_a_non_glb(monkeypatch):
    with SessionLocal() as db:
        _task, (o,) = _seed_task(db, 1, fmt="ply")
        db.commit()
        oid = o.id
    monkeypatch.setattr(vote_mod, "storage", _FakeRemote(b"ply-full-bytes"))
    r = TestClient(app).get(f"/media/o/{oid}.lod.ply")
    assert r.status_code == 404
    assert TestClient(app).get(f"/media/o/{oid}.ply").content == b"ply-full-bytes"


def test_lod_route_positive_control_serves_the_companion(local_glb):
    r = TestClient(app).get(f"/media/o/{local_glb}.lod.glb")
    assert r.status_code == 200 and r.content == b"glTF-lod"
    full = TestClient(app).get(f"/media/o/{local_glb}.glb")
    assert full.status_code == 200 and full.content == b"glTF-full"


# ------------------------------------------- 6. fix wave 2026-12-19: missing blob, spent captcha


class _BrokenRemote:
    """Remote storage whose blob IS present but whose read fails (an outage, a permissions
    error): unlike a missing blob, that is a real server error and must not become a 404."""

    remote = True

    def read(self, rel):
        raise RuntimeError("storage is down")

    def exists(self, rel):
        return True


def test_media_on_remote_storage_still_raises_a_failed_read_of_a_present_blob(monkeypatch):
    with SessionLocal() as db:
        _task, (o,) = _seed_task(db, 1)
        db.commit()
        oid = o.id
    # positive control: a present blob that reads is served
    monkeypatch.setattr(vote_mod, "storage", _FakeRemote(b"glTF-remote"))
    assert TestClient(app).get(f"/media/o/{oid}.glb").content == b"glTF-remote"
    monkeypatch.setattr(vote_mod, "storage", _BrokenRemote())
    r = TestClient(app, raise_server_exceptions=False).get(f"/media/o/{oid}.glb")
    assert r.status_code == 500


def test_kvote_session_verified_on_a_refused_request_stays_verified_after_restart(monkeypatch):
    """The /api/kvote twin of the /api/vote captcha test in test_audit_statemachine: a session
    that passes the gate on a request refused afterwards (an unknown ballot) keeps its
    verification once the in-process cache is gone, because its single-use token is spent."""
    from app import integrity

    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", True)
    monkeypatch.setattr(config, "CAPTCHA_SECRET", "test-secret")
    live = {"tok-ok", "tok-refused"}

    def verify(token, *, _post=None):
        if token in live:
            live.discard(token)
            return True
        return False

    monkeypatch.setattr(integrity, "verify_captcha", verify)
    integrity.reset_captcha_sessions()
    try:
        # positive control: verified on a kvote that commits -> a second ballot needs no token
        client, sid = _client()
        bid, ids = _seed_kballot(sid)
        r = client.post(
            "/api/kvote",
            json={"ballot_id": bid, "best_output_id": ids[0]},
            headers={"X-Captcha-Token": "tok-ok"},
        )
        assert r.status_code == 200, r.text
        integrity.reset_captcha_sessions()  # restart
        bid2, ids2 = _seed_kballot(sid)
        r = client.post("/api/kvote", json={"ballot_id": bid2, "best_output_id": ids2[0]})
        assert r.status_code == 200, r.text
        # gate control: a fresh session with no live token is refused
        other, _ = _client()
        assert other.post("/api/kvote", json={"ballot_id": bid2}).status_code == 403

        client, sid = _client()
        bid, ids = _seed_kballot(sid)
        r = client.post(
            "/api/kvote",
            json={"ballot_id": -1, "best_output_id": None},
            headers={"X-Captcha-Token": "tok-refused"},
        )
        assert r.status_code == 404
        integrity.reset_captcha_sessions()  # restart
        r = client.post(
            "/api/kvote",
            json={"ballot_id": bid, "best_output_id": ids[0]},
            headers={"X-Captcha-Token": "tok-refused"},
        )
        assert r.status_code == 200, r.text
    finally:
        integrity.reset_captcha_sessions()
