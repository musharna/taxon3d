"""Branch coverage for `app/routes/vote.py`: the refusals, fallbacks and dangling-row paths that
no other test reached. Each refusal sits beside the request that must still succeed, and each
result is compared whole rather than probed one field at a time.
"""

from __future__ import annotations

import json
import logging
import uuid

import pytest
from fastapi import HTTPException
from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import config, integrity, matchmaking, study
from app.database import SessionLocal, init_db
from app.main import SESSION_COOKIE, app
from app.models import (
    CalibrationPair,
    Category,
    Comparison,
    Criterion,
    Generator,
    GoldPair,
    KBallot,
    ModelOutput,
    Task,
    Vote,
    VoterSession,
)
from app.routes import vote as vote_mod


def setup_module(_m):
    init_db()


def _client() -> tuple[TestClient, str]:
    sid = uuid.uuid4().hex
    c = TestClient(app)
    c.cookies.set(SESSION_COOKIE, sid)
    return c, sid


def _overall(db) -> Criterion:
    crit = db.execute(select(Criterion).where(Criterion.slug == "overall")).scalars().first()
    if crit is None:
        crit = Criterion(slug="overall", name="Overall")
        db.add(crit)
        db.flush()
    return crit


def _seed(db, n: int, *, gold: bool = False) -> tuple[Task, list[ModelOutput]]:
    tag = uuid.uuid4().hex[:10]
    cat = Category(slug=f"vrb-{tag}", name=f"VRB {tag}")
    db.add(cat)
    db.flush()
    task = Task(category_id=cat.id, title=f"vrb-{tag}", prompt="p")
    db.add(task)
    db.flush()
    outs = []
    for i in range(n):
        g = Generator(slug=f"vrb-g{i}-{tag}", name=f"VRB G{i} {tag}")
        db.add(g)
        db.flush()
        o = ModelOutput(
            task_id=task.id, generator_id=g.id, asset_path=f"vrb/{tag}_{i}.glb", is_gold=gold
        )
        db.add(o)
        outs.append(o)
    db.flush()
    return task, outs


# ------------------------------------------------------------------------------ criteria


def test_default_criterion_missing_is_a_500_naming_the_seed():
    with SessionLocal() as db:
        _overall(db)
        db.commit()
        db.query(Criterion).filter_by(slug="overall").update({"slug": "renamed-in-test"})
        with pytest.raises(HTTPException) as ei:
            vote_mod._default_criterion(db)
        db.rollback()
        assert (ei.value.status_code, ei.value.detail) == (
            500,
            "No 'overall' criterion — run the seed.",
        )
        assert vote_mod._default_criterion(db).slug == "overall"  # positive control


def test_criterion_or_default_resolves_known_and_falls_back_for_unknown():
    with SessionLocal() as db:
        overall = _overall(db)
        other = Criterion(slug=f"vrb-crit-{uuid.uuid4().hex[:8]}", name="Other")
        db.add(other)
        db.flush()
        assert vote_mod._criterion_or_default(db, other.slug).id == other.id
        assert vote_mod._criterion_or_default(db, "no-such-criterion").id == overall.id
        assert vote_mod._criterion_or_default(db, None).id == overall.id
        assert vote_mod._criterion_or_default(db, "").id == overall.id
        db.rollback()


# ---------------------------------------------------------------------------------- gold


def test_gold_builder_returns_none_without_a_pair(monkeypatch):
    monkeypatch.setattr(matchmaking, "pick_gold_pair", lambda db: None)
    with SessionLocal() as db:
        assert vote_mod._build_gold_comparison(db, "s", _overall(db)) is None


def test_gold_builder_skips_a_dangling_pair(monkeypatch, caplog):
    with SessionLocal() as db:
        task, (good, _bad) = _seed(db, 2, gold=True)
        gp = GoldPair(task_id=task.id, good_output_id=good.id, bad_output_id=2**31 - 7)
        monkeypatch.setattr(matchmaking, "pick_gold_pair", lambda _db: gp)
        before = db.query(Comparison).count()
        with caplog.at_level(logging.WARNING, logger=vote_mod.logger.name):
            assert vote_mod._build_gold_comparison(db, "s", _overall(db)) is None
        assert db.query(Comparison).count() == before
        assert "skipping dangling gold pair" in caplog.text
        db.rollback()


@pytest.mark.parametrize("coin,expected", [(0.1, "a"), (0.9, "b")])
def test_gold_builder_records_which_slot_holds_the_good_output(monkeypatch, coin, expected):
    sid = uuid.uuid4().hex
    with SessionLocal() as db:
        task, (good, bad) = _seed(db, 2, gold=True)
        gp = GoldPair(task_id=task.id, good_output_id=good.id, bad_output_id=bad.id)
        db.add(gp)
        db.commit()
        monkeypatch.setattr(matchmaking, "pick_gold_pair", lambda _db: gp)
        monkeypatch.setattr(vote_mod.random, "random", lambda: coin)
        payload = vote_mod._build_gold_comparison(db, sid, _overall(db))
        comp = db.get(Comparison, payload["comparison_id"])
        assert (comp.is_gold, comp.gold_expected, comp.session_id) == (True, expected, sid)
        slots = (good.id, bad.id) if expected == "a" else (bad.id, good.id)
        assert (payload["a"]["output_id"], payload["b"]["output_id"]) == slots
        assert (comp.output_a_id, comp.output_b_id) == slots


def test_ballot_falls_through_to_a_real_one_when_gold_is_due_but_unavailable(monkeypatch):
    calls = []
    monkeypatch.setattr(integrity, "should_serve_gold", lambda *a: True)
    monkeypatch.setattr(vote_mod, "_build_gold_comparison", lambda *a: calls.append("gold"))
    monkeypatch.setattr(
        vote_mod, "_build_comparison", lambda *a, **k: calls.append("pair") or {"x": 1}
    )
    with SessionLocal() as db:
        assert vote_mod._build_ballot(db, uuid.uuid4().hex) == {"x": 1}
    assert calls == ["gold", "pair"]


def test_ballot_serves_gold_when_due_and_available(monkeypatch):
    monkeypatch.setattr(integrity, "should_serve_gold", lambda *a: True)
    monkeypatch.setattr(vote_mod, "_build_gold_comparison", lambda *a: {"gold": True})
    monkeypatch.setattr(vote_mod, "_build_comparison", lambda *a, **k: pytest.fail("no pair"))
    with SessionLocal() as db:
        assert vote_mod._build_ballot(db, uuid.uuid4().hex, mode="kwise") == {"gold": True}


def test_calibration_never_gets_a_gold_check(monkeypatch):
    monkeypatch.setattr(integrity, "should_serve_gold", lambda *a: pytest.fail("asked"))
    monkeypatch.setattr(vote_mod, "_build_calibration_comparison", lambda db, sid: {"cal": sid})
    with SessionLocal() as db:
        assert vote_mod._build_ballot(db, "s1", mode="calibration") == {"cal": "s1"}


def test_gold_vote_abstention_leaves_trust_untouched_and_a_binary_answer_scores():
    client, sid = _client()
    with SessionLocal() as db:
        task, (good, bad) = _seed(db, 2, gold=True)
        crit = _overall(db)
        comps = [
            Comparison(
                task_id=task.id,
                output_a_id=good.id,
                output_b_id=bad.id,
                criterion_id=crit.id,
                session_id=sid,
                is_gold=True,
                gold_expected="a",
            )
            for _ in range(2)
        ]
        db.add_all(comps)
        db.commit()
        tie_id, a_id = comps[0].id, comps[1].id
    r = client.post("/api/vote", json={"comparison_id": tie_id, "winner": "tie"})
    assert r.status_code == 200, r.text
    assert r.json()["reveal"] is None  # gold is never revealed
    with SessionLocal() as db:
        vs = db.get(VoterSession, sid)
        assert (vs.gold_seen, vs.gold_passed, vs.n_votes) == (0, 0, 1)
    r = client.post("/api/vote", json={"comparison_id": a_id, "winner": "a"})
    assert r.status_code == 200, r.text
    with SessionLocal() as db:
        vs = db.get(VoterSession, sid)
        assert (vs.gold_seen, vs.gold_passed, vs.n_votes) == (1, 1, 2)


# ------------------------------------------------------------------------- pair building


def test_pairwise_builder_returns_none_when_no_pair_fits(monkeypatch):
    with SessionLocal() as db:
        task, _ = _seed(db, 2)
        db.commit()
        monkeypatch.setattr(matchmaking, "pick_task", lambda *a, **k: task)
        monkeypatch.setattr(matchmaking, "pick_pair", lambda *a, **k: None)
        before = db.query(Comparison).count()
        assert vote_mod._build_comparison(db, "s") is None
        assert db.query(Comparison).count() == before


def test_calibration_skips_a_voted_pair_and_serves_the_next():
    _client_, sid = _client()
    with SessionLocal() as db:
        for t in (Vote, Comparison, CalibrationPair):
            db.query(t).delete()
        task, (o1, o2, o3) = _seed(db, 3)
        crit = _overall(db)
        db.add_all(
            [
                CalibrationPair(
                    task_id=task.id, output_a_id=o1.id, output_b_id=o2.id, criterion_id=crit.id
                ),
                CalibrationPair(
                    task_id=task.id, output_a_id=o1.id, output_b_id=o3.id, criterion_id=crit.id
                ),
                # unvoted, after the target: counted in the total, never served first
                CalibrationPair(
                    task_id=task.id, output_a_id=o2.id, output_b_id=o3.id, criterion_id=crit.id
                ),
            ]
        )
        voted = Comparison(
            task_id=task.id,
            output_a_id=o2.id,
            output_b_id=o1.id,
            criterion_id=crit.id,
            session_id=sid,
        )
        db.add(voted)
        db.flush()
        db.add(Vote(comparison_id=voted.id, winner="a", session_id=sid))
        db.commit()
        payload = vote_mod._build_calibration_comparison(db, sid)
        assert payload["progress"] == {"voted": 1, "total": 3}
        assert payload["set"] == "calibration"
        assert {payload["a"]["output_id"], payload["b"]["output_id"]} == {o1.id, o3.id}


# ---------------------------------------------------------------------------------- /api/vote


def test_vote_race_on_the_unique_vote_is_409_not_500(monkeypatch):
    """Two requests for one ballot both pass `comparison.vote is None`; the second INSERT hits
    `Vote.comparison_id` UNIQUE. Reproduced by committing the competitor's vote right after
    this request's last check, before it inserts."""
    client, sid = _client()
    with SessionLocal() as db:
        task, (a, b) = _seed(db, 2)
        comp = Comparison(
            task_id=task.id,
            output_a_id=a.id,
            output_b_id=b.id,
            criterion_id=_overall(db).id,
            session_id=sid,
        )
        db.add(comp)
        db.commit()
        cid = comp.id
    real = integrity.already_voted_pair

    def competitor(*args):
        answer = real(*args)
        with SessionLocal() as other:
            other.add(Vote(comparison_id=cid, winner="b", session_id=sid))
            other.commit()
        return answer

    monkeypatch.setattr(integrity, "already_voted_pair", competitor)
    r = client.post("/api/vote", json={"comparison_id": cid, "winner": "a"})
    assert (r.status_code, r.json()) == (409, {"detail": "Comparison already voted"})
    with SessionLocal() as db:
        assert [v.winner for v in db.query(Vote).filter_by(comparison_id=cid)] == ["b"]


def test_vote_reveal_names_both_generators():
    client, sid = _client()
    with SessionLocal() as db:
        task, (a, b) = _seed(db, 2)
        comp = Comparison(
            task_id=task.id,
            output_a_id=a.id,
            output_b_id=b.id,
            criterion_id=_overall(db).id,
            session_id=sid,
        )
        db.add(comp)
        db.commit()
        cid = comp.id
        names = [db.get(Generator, o.generator_id).name for o in (a, b)]
    r = client.post("/api/vote", json={"comparison_id": cid, "winner": "b"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok"
    assert body["reveal"] == {"a": {"name": names[0]}, "b": {"name": names[1]}, "winner": "b"}


def test_vote_on_a_comparison_already_voted_is_409():
    client, sid = _client()
    with SessionLocal() as db:
        task, (a, b) = _seed(db, 2)
        comp = Comparison(
            task_id=task.id,
            output_a_id=a.id,
            output_b_id=b.id,
            criterion_id=_overall(db).id,
            session_id=sid,
        )
        db.add(comp)
        db.commit()
        cid = comp.id
    assert client.post("/api/vote", json={"comparison_id": cid, "winner": "a"}).status_code == 200
    r = client.post("/api/vote", json={"comparison_id": cid, "winner": "a"})
    assert (r.status_code, r.json()) == (409, {"detail": "Comparison already voted"})


# --------------------------------------------------------------------------------- /api/kvote


def _kballot(sid: str, ids: list[int], task_id: int, crit_id: int, resolved=False) -> int:
    with SessionLocal() as db:
        b = KBallot(
            task_id=task_id,
            criterion_id=crit_id,
            session_id=sid,
            output_ids_json=json.dumps(ids),
            resolved=resolved,
        )
        db.add(b)
        db.commit()
        return b.id


def test_kvote_refusals_in_order(monkeypatch):
    client, sid = _client()
    with SessionLocal() as db:
        task, outs = _seed(db, 4)
        crit_id = _overall(db).id
        db.commit()
        ids = [o.id for o in outs]
    resolved = _kballot(sid, ids, task.id, crit_id, resolved=True)
    r = client.post("/api/kvote", json={"ballot_id": resolved, "best_output_id": ids[0]})
    assert (r.status_code, r.json()) == (409, {"detail": "Ballot already resolved"})
    r = client.post("/api/kvote", json={"ballot_id": 2**31 - 3, "best_output_id": None})
    assert (r.status_code, r.json()) == (404, {"detail": "Unknown ballot"})
    monkeypatch.setattr(integrity, "check_ip_rate_limit", lambda ip: False)
    r = client.post("/api/kvote", json={"ballot_id": resolved, "best_output_id": None})
    assert r.status_code == 429


def test_kvote_reveal_skips_an_id_with_no_row():
    client, sid = _client()
    with SessionLocal() as db:
        task, outs = _seed(db, 3)
        crit_id = _overall(db).id
        db.commit()
        names = [db.get(Generator, o.generator_id).name for o in outs]
        ids = [o.id for o in outs]
    bid = _kballot(sid, [*ids, 2**31 - 5], task.id, crit_id)
    r = client.post("/api/kvote", json={"ballot_id": bid, "best_output_id": None})
    assert r.status_code == 200, r.text
    assert r.json()["reveal"] == {
        "outputs": [{"output_id": i, "name": n} for i, n in zip(ids, names, strict=True)],
        "best_output_id": None,
    }


# ---------------------------------------------------------------------------------- /api/flag


def test_flag_route_refusals_and_success(monkeypatch):
    monkeypatch.setattr(config, "INTERNAL_PAGES", True, raising=False)
    monkeypatch.setattr(vote_mod, "require_internal_pages", lambda: None, raising=False)
    app.dependency_overrides[vote_mod.require_internal_pages] = lambda: None
    try:
        client, _sid = _client()
        with SessionLocal() as db:
            _task, (o,) = _seed(db, 1)
            db.commit()
            oid = o.id
        r = client.post("/api/flag", json={"output_id": 2**40})
        assert (r.status_code, r.json()) == (404, {"detail": "Unknown output"})
        r = client.post("/api/flag", json={"output_id": 2**31 - 9})
        assert (r.status_code, r.json()) == (404, {"detail": "Unknown output"})
        monkeypatch.setattr(config, "FLAG_HIDE_THRESHOLD", 1)
        r = client.post("/api/flag", json={"output_id": oid, "reason": "failed"})
        assert (r.status_code, r.json()) == (200, {"status": "ok", "hidden": True, "flags": 1})
        monkeypatch.setattr(integrity, "check_rate_limit", lambda sid: False)
        assert client.post("/api/flag", json={"output_id": oid}).status_code == 429
    finally:
        app.dependency_overrides.pop(vote_mod.require_internal_pages, None)


# ---------------------------------------------------------------------- pages and progress


def test_arena_page_returns_the_roadmap_when_the_kingdom_is_not_live(monkeypatch):
    page = HTMLResponse("roadmap-sentinel")
    monkeypatch.setattr(vote_mod, "_roadmap_or_none", lambda request, db: page)
    r = TestClient(app).get("/arena")
    assert (r.status_code, r.text) == (200, "roadmap-sentinel")


def test_study_page_is_404_without_a_study_and_renders_with_one(monkeypatch):
    monkeypatch.setattr(study, "study_enabled", lambda: False)
    r = TestClient(app).get("/study")
    assert (r.status_code, r.json()) == (404, {"detail": "no study is running"})
    monkeypatch.setattr(study, "study_enabled", lambda: True)
    monkeypatch.setattr(study, "completion_state", lambda db, sid: {"cohort": None, "done": False})
    assert TestClient(app).get("/study").status_code == 200


@pytest.mark.parametrize(
    "enabled,state,want",
    [
        (False, {"cohort": "c1"}, None),
        (True, {"cohort": None, "voted": 3}, None),
        (True, {"cohort": "", "voted": 3}, None),
        (True, {"cohort": "c1", "voted": 3}, {"cohort": "c1", "voted": 3}),
    ],
)
def test_study_progress_rides_only_for_a_cohort_member(monkeypatch, enabled, state, want):
    monkeypatch.setattr(study, "study_enabled", lambda: enabled)
    monkeypatch.setattr(study, "progress", lambda db, sid: state)

    class _Req:
        class state:  # noqa: N801 - mimics request.state
            session_id = "s"

    assert vote_mod._study_progress(_Req(), None) == want


def test_api_meta_scopes_categories_to_the_kingdom(monkeypatch):
    with SessionLocal() as db:
        _task, _ = _seed(db, 1)
        empty = Category(slug=f"vrb-empty-{uuid.uuid4().hex[:8]}", name="Empty")
        db.add(empty)
        db.commit()
        keep_slug = _task.category.slug
        keep_id = _task.category_id
        empty_slug = empty.slug
    monkeypatch.setattr(vote_mod.kingdoms, "category_ids_for_kingdom", lambda db, k: {keep_id})
    body = TestClient(app).get("/api/meta").json()
    assert [c["slug"] for c in body["categories"]] == [keep_slug]
    assert body["categories"][0]["coming_soon"] is False
    monkeypatch.setattr(vote_mod.kingdoms, "category_ids_for_kingdom", lambda db, k: None)
    cats = {c["slug"]: c for c in TestClient(app).get("/api/meta").json()["categories"]}
    assert cats[empty_slug]["coming_soon"] is True and cats[keep_slug]["coming_soon"] is False
    assert {"slug": "overall", "name": _overall_name()} in body["criteria"]


def _overall_name() -> str:
    with SessionLocal() as db:
        return _overall(db).name


# ---------------------------------------------------------------------------------- media


class _Store:
    def __init__(self, *, remote: bool, exists: bool = True, body: bytes = b""):
        self.remote, self._exists, self.body = remote, exists, body

    def exists(self, rel):
        return self._exists

    def read(self, rel):
        return self.body


def _glb_output() -> int:
    with SessionLocal() as db:
        _task, (o,) = _seed(db, 1)
        db.commit()
        return o.id


def test_local_asset_missing_on_disk_is_404(monkeypatch):
    oid = _glb_output()  # its asset_path names a file that was never written
    r = TestClient(app).get(f"/media/o/{oid}.glb")
    assert (r.status_code, r.json()) == (404, {"detail": "Asset missing"})


def test_lod_that_storage_reports_but_disk_lacks_is_404(monkeypatch):
    oid = _glb_output()
    monkeypatch.setattr(vote_mod, "storage", _Store(remote=False, exists=True))
    r = TestClient(app).get(f"/media/o/{oid}.lod.glb")
    assert (r.status_code, r.json()) == (404, {"detail": "No LOD for this output"})


def test_lod_storage_does_not_have_is_404(monkeypatch):
    oid = _glb_output()
    monkeypatch.setattr(vote_mod, "storage", _Store(remote=True, exists=False))
    r = TestClient(app).get(f"/media/o/{oid}.lod.glb")
    assert (r.status_code, r.json()) == (404, {"detail": "No LOD for this output"})


def test_remote_lod_is_streamed_with_a_content_etag(monkeypatch):
    import hashlib

    oid = _glb_output()
    monkeypatch.setattr(vote_mod, "storage", _Store(remote=True, body=b"lod-bytes"))
    r = TestClient(app).get(f"/media/o/{oid}.lod.glb")
    assert (r.status_code, r.content) == (200, b"lod-bytes")
    assert r.headers["etag"] == f'"{hashlib.sha256(b"lod-bytes").hexdigest()[:32]}"'
    assert r.headers["cache-control"] == f"public, max-age={vote_mod.MEDIA_MAX_AGE}"
    again = TestClient(app).get(
        f"/media/o/{oid}.lod.glb", headers={"If-None-Match": r.headers["etag"]}
    )
    assert (again.status_code, again.content) == (304, b"")
