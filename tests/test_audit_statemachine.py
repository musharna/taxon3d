"""State-machine audit: every lifecycle field the app writes, its legal transitions, the illegal
ones it must refuse, and what a REPEATED or CONCURRENT event does to it.

Lifecycles covered, one section each:

* Submission.status      reserved -> pending -> approved | rejected   (app/submissions.py)
* KBallot.resolved       False -> True, once                          (service.resolve_kballot)
* Comparison/Vote        served -> voted, once                        (routes/vote.py)
* VoterSession.captcha_verified  False -> True, durable               (integrity.py)
* ModelOutput.hidden_at  visible -> hidden -> restored                (flags.py, routes/admin.py)
* Metric.status          ok <-> error on rescore                      (recon_service.py)
* DGenIteration.is_best / promoted entrant                            (dgen.ingest_best)
* CommissionAttempt      dispatch_failed (retryable) -> ok -> skipped (commission.run_batch)
* image->3D provider job queued -> running -> success | failed | timeout (image3d.py)

Nothing here reaches the network, Blender, a GPU or a paid API: provider transports, the LLM,
the Blender runner and the captcha siteverify are all in-process fakes, and every clock is fake.

Tests marked xfail(strict=True) reproduce a real bug; each one still carries a positive control
that passes today, so the xfail can only be satisfied by the bug's own assertion.
"""

from __future__ import annotations

import json
import types
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from app import config, image3d, ingest, integrity, service, submissions
from app.database import SessionLocal, init_db
from app.main import SESSION_COOKIE, app
from app.models import (
    Base,
    Comparison,
    CommissionAttempt,
    DGenIteration,
    DGenRun,
    Generator,
    KBallot,
    Metric,
    ModelOutput,
    OutputFlag,
    Submission,
    TraitRubric,
    Vote,
    VoterSession,
)
from tests import _service_db as sdb
from tests.factories import make_outputs, overall_criterion


def setup_module(_m):
    init_db()


@pytest.fixture
def mem():
    db = sdb.new_db()
    try:
        yield db
    finally:
        sdb.close_db(db)


def _file_db(tmp_path) -> tuple[Session, Session]:
    """Two independent sessions on one private SQLite FILE, so two 'requests' can interleave
    the way two FastAPI workers do. (An in-memory DB is per-connection; the suite's shared DB
    would leak these rows into other modules.)"""
    engine = create_engine(f"sqlite:///{tmp_path / 'race.db'}")

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    return (
        Session(engine, autoflush=False, expire_on_commit=False),
        Session(engine, autoflush=False, expire_on_commit=False),
    )


def _client(sid: str) -> TestClient:
    # `sid` must have the shape ensure_session mints (32 lowercase hex, `uuid4().hex`): any
    # other cookie is not a session it issued, so it is replaced by a fresh one per request.
    c = TestClient(app)
    c.cookies.set(SESSION_COOKIE, sid)
    return c


# ----------------------------------------------------------------- Submission lifecycle


def _pending_submission(db, *, status="pending", slug="community-gen") -> Submission:
    t = sdb.task(db, sdb.cat(db, f"c-{uuid.uuid4().hex[:8]}"), title="Rose")
    sub = Submission(
        task_id=t.id,
        generator_slug=slug,
        generator_name="Community Gen",
        title="",
        asset_path=f"submissions/{uuid.uuid4().hex}.glb",
        asset_format="glb",
        meta_json='{"sha256": "x"}',
        session_id="s-sub",
        status=status,
    )
    db.add(sub)
    db.flush()
    return sub


def test_submission_approve_is_terminal_and_repeat_events_are_refused(mem):
    sub = _pending_submission(mem)
    out = submissions.approve(mem, sub.id, note="looks right")
    # Legal transition pending -> approved, with every field it owns.
    assert (sub.status, sub.review_note, sub.model_output_id) == ("approved", "looks right", out.id)
    assert sub.reviewed_at is not None
    assert (out.task_id, out.asset_path, out.asset_format, out.meta_json, out.title) == (
        sub.task_id,
        sub.asset_path,
        "glb",
        '{"sha256": "x"}',
        "Rose — Community Gen",
    )
    stamped = sub.reviewed_at

    # Repeated approve and a late reject are both illegal from a terminal state.
    with pytest.raises(ingest.IngestError, match=r"^Submission already approved\.$"):
        submissions.approve(mem, sub.id)
    with pytest.raises(ingest.IngestError, match=r"^Submission already approved\.$"):
        submissions.reject(mem, sub.id, note="changed my mind")
    assert (sub.status, sub.review_note, sub.reviewed_at) == ("approved", "looks right", stamped)
    assert mem.query(ModelOutput).filter_by(asset_path=sub.asset_path).count() == 1


def test_submission_reject_is_terminal_and_never_mints_an_output(mem):
    sub = _pending_submission(mem)
    assert submissions.reject(mem, sub.id, note="not a rose").status == "rejected"
    with pytest.raises(ingest.IngestError, match=r"^Submission already rejected\.$"):
        submissions.approve(mem, sub.id)
    with pytest.raises(ingest.IngestError, match=r"^Submission already rejected\.$"):
        submissions.reject(mem, sub.id)
    assert (sub.status, sub.review_note, sub.model_output_id) == ("rejected", "not a rose", None)
    assert mem.query(ModelOutput).count() == 0
    with pytest.raises(ingest.IngestError, match=r"^Unknown submission\.$"):
        submissions.approve(mem, sub.id + 999)


def test_a_reserved_slot_cannot_be_moderated_and_is_not_in_the_queue(mem):
    reserved = _pending_submission(mem, status=submissions.RESERVED)
    pending = _pending_submission(mem)
    for op in (submissions.approve, submissions.reject):
        with pytest.raises(ingest.IngestError, match=r"^Submission already reserved\.$"):
            op(mem, reserved.id)
    assert reserved.status == "reserved"
    # positive control: the queue lists exactly the pending one
    assert [s.id for s in submissions.list_submissions(mem, status="pending")] == [pending.id]


def test_slot_reserve_release_cycle_and_release_never_touches_a_filled_slot(mem):
    t = sdb.task(mem, sdb.cat(mem, "slot-cat"))
    first = submissions.reserve_slot(mem, "s-slot", t.id, cap=1)
    assert isinstance(first, int)
    assert mem.get(Submission, first).status == "reserved"
    # The cap is held by the reservation: a second claim is refused...
    assert submissions.reserve_slot(mem, "s-slot", t.id, cap=1) is None
    # ...another session is not affected (positive control on the per-session count)...
    assert isinstance(submissions.reserve_slot(mem, "s-other", t.id, cap=1), int)
    # ...and releasing gives it back.
    submissions.release_slot(mem, first)
    assert mem.get(Submission, first) is None
    second = submissions.reserve_slot(mem, "s-slot", t.id, cap=1)
    assert isinstance(second, int)

    # A filled (pending) slot is not a reservation: a stray release must not delete it.
    mem.get(Submission, second).status = "pending"
    mem.commit()
    submissions.release_slot(mem, second)
    mem.expire_all()
    assert mem.get(Submission, second).status == "pending"
    # ...and it still holds the session's slot.
    assert submissions.reserve_slot(mem, "s-slot", t.id, cap=1) is None
    # Rejection frees it: only pending/reserved rows count against the cap.
    submissions.reject(mem, second)
    mem.commit()
    assert isinstance(submissions.reserve_slot(mem, "s-slot", t.id, cap=1), int)


def test_filling_a_slot_twice_is_refused(mem, monkeypatch):
    monkeypatch.setattr(ingest, "validate_asset", lambda data, ext: {"vertices": 3, "faces": 1})
    saved: list[str] = []
    monkeypatch.setattr(
        submissions,
        "get_storage",
        lambda: types.SimpleNamespace(save=lambda rel, data: saved.append(rel)),
    )
    t = sdb.task(mem, sdb.cat(mem, "fill-cat"))
    slot = submissions.reserve_slot(mem, "s-fill", t.id, cap=3)
    sub = submissions.create_submission(
        mem, t.id, "gen-x", b"GLB", ext="GLB", session_id="s-fill", slot=slot
    )
    assert (sub.id, sub.status, sub.asset_format) == (slot, "pending", "glb")
    assert json.loads(sub.meta_json) == {
        "sha256": ingest.sha256(b"GLB"),
        "submitted": True,
        "vertices": 3,
        "faces": 1,
    }
    assert saved == [sub.asset_path]
    # The same slot delivered a second time (a retried request) must not overwrite the first.
    with pytest.raises(ingest.IngestError, match=r"^Submission slot is no longer reserved\.$"):
        submissions.create_submission(mem, t.id, "gen-y", b"OTHER", session_id="s-fill", slot=slot)
    # The row is untouched, and since PR #399 the refusal comes before the upload is stored, so
    # no orphan blob is written either.
    assert (sub.generator_slug, len(saved)) == ("gen-x", 1)


@pytest.mark.parametrize("second", ["reject", "approve"])
def test_concurrent_moderation_of_one_submission_lets_exactly_one_win(
    tmp_path, monkeypatch, second
):
    a, b = _file_db(tmp_path)
    sub = _pending_submission(a)
    a.commit()

    # Positive control: sequential double moderation is refused (the in-process check works).
    ctl = _pending_submission(a)
    a.commit()
    submissions.approve(a, ctl.id)
    a.commit()
    with pytest.raises(ingest.IngestError):
        getattr(submissions, second)(a, ctl.id)
    a.rollback()

    # Interleave: request A has passed its `status != "pending"` check and is about to write;
    # request B (another admin tab, a double-submit) runs to completion in between.
    real = ingest.upsert_generator
    fired = {"n": 0}

    def interleaved(db, *args, **kw):
        if db is a and fired["n"] == 0:
            fired["n"] += 1
            getattr(submissions, second)(b, sub.id, note="second")
            b.commit()
        return real(db, *args, **kw)

    monkeypatch.setattr(ingest, "upsert_generator", interleaved)
    errors = 0
    try:
        submissions.approve(a, sub.id, note="first")
        a.commit()
    except ingest.IngestError:
        errors += 1
        a.rollback()
    assert fired["n"] == 1

    a.expire_all()
    final = a.get(Submission, sub.id)
    outputs = a.query(ModelOutput).filter_by(asset_path=final.asset_path).count()
    # Exactly one moderation may take effect; the loser must be told.
    assert errors == 1, (final.status, final.review_note, outputs)
    assert outputs == (1 if final.status == "approved" else 0)


@pytest.mark.parametrize("insert_path", ["on_conflict", "savepoint"])
@pytest.mark.parametrize("target", ["same", "sibling"])
def test_concurrent_approvals_creating_one_new_generator_slug(
    tmp_path, monkeypatch, target, insert_path
):
    """Two approvals that both find a slug's generator missing both try to INSERT it, and
    `Generator.slug` is UNIQUE. The loser's IntegrityError is not an IngestError, so it was a 500
    instead of "Submission already approved." (same submission), or a lost approval (a sibling
    submission under the same new slug, which must succeed too).

    `insert_path` runs both of ingest._insert_generator's forms on this SQLite file: the SQLite
    ON CONFLICT one, and the portable SAVEPOINT one every other dialect (Postgres, MySQL) gets."""
    monkeypatch.setattr(ingest, "_insert_ignores_conflict", lambda _d: insert_path == "on_conflict")
    a, b = _file_db(tmp_path)

    # Positive control: sequential approvals under one new slug share one generator.
    c1, c2 = _pending_submission(a, slug="ctl-gen"), _pending_submission(a, slug="ctl-gen")
    a.commit()
    o1 = submissions.approve(a, c1.id)
    o2 = submissions.approve(a, c2.id)
    a.commit()
    assert o1.generator_id == o2.generator_id

    sub = _pending_submission(a, slug="brand-new-gen")
    sibling = _pending_submission(a, slug="brand-new-gen")
    a.commit()
    other = sub if target == "same" else sibling

    # Interleave: request A has read that no generator exists and is about to INSERT one;
    # request B approves (creating the generator) and commits in between.
    fired = {"n": 0}

    @event.listens_for(a.get_bind(), "before_cursor_execute")
    def _race(_conn, _cursor, statement, *_rest):  # noqa: ANN001
        # Request A issues the first generator INSERT; B's own INSERT runs after `fired` is set.
        if fired["n"] == 0 and statement.lstrip().upper().startswith("INSERT INTO GENERATOR"):
            fired["n"] += 1
            submissions.approve(b, other.id, note="second")
            b.commit()

    errors = 0
    try:
        submissions.approve(a, sub.id, note="first")
        a.commit()
    except ingest.IngestError:
        errors += 1
        a.rollback()
    assert fired["n"] == 1

    a.expire_all()
    gens = a.query(Generator).filter_by(slug="brand-new-gen").all()
    assert len(gens) == 1
    approved = [s for s in (sub, sibling) if a.get(Submission, s.id).status == "approved"]
    assert errors == (1 if target == "same" else 0)
    assert len(approved) == (1 if target == "same" else 2)
    assert a.query(ModelOutput).filter_by(generator_id=gens[0].id).count() == len(approved)


@pytest.mark.parametrize("insert_path", ["on_conflict", "savepoint"])
def test_a_lost_generator_race_reads_the_winner_with_a_locking_read(
    tmp_path, monkeypatch, insert_path
):
    """After losing the slug race, the loser must read the winner's row with a locking read.

    Under MySQL's default REPEATABLE READ a plain SELECT answers from the snapshot the loser's
    first read took, before the winner committed, so it finds no row: the SAVEPOINT path then
    re-raised the IntegrityError (a 500) and `upsert_generator` returned None. SQLite cannot show
    that snapshot, so this pins the read itself: every Generator read the loser issues after the
    conflict, compiled for MySQL, must carry a lock clause."""
    from sqlalchemy.dialects import mysql

    monkeypatch.setattr(ingest, "_insert_ignores_conflict", lambda _d: insert_path == "on_conflict")
    a, b = _file_db(tmp_path)
    sub = _pending_submission(a, slug="race-read-gen")
    sibling = _pending_submission(a, slug="race-read-gen")
    a.commit()

    state = {"fired": False, "recording": True}
    reads: list[str] = []

    @event.listens_for(a.get_bind(), "before_cursor_execute")
    def _race(_conn, _cursor, statement, *_rest):  # noqa: ANN001
        if not state["fired"] and statement.lstrip().upper().startswith("INSERT INTO GENERATOR"):
            state["fired"] = True
            submissions.approve(b, sibling.id, note="winner")
            b.commit()

    @event.listens_for(a, "do_orm_execute")
    def _record(orm_ctx):  # noqa: ANN001
        stmt = orm_ctx.statement
        if not (state["fired"] and state["recording"] and orm_ctx.is_select):
            return
        if Generator.__table__ in stmt.get_final_froms():
            reads.append(str(stmt.compile(dialect=mysql.dialect())))

    out = submissions.approve(a, sub.id, note="loser of the slug race")
    state["recording"] = False  # the checks below are the test's own reads
    a.commit()
    # Positive control: the race resolved, both approved under the one generator B created.
    gens = a.query(Generator).filter_by(slug="race-read-gen").all()
    assert len(gens) == 1 and out.generator_id == gens[0].id
    assert reads, "the loser never read the generator back after the conflict"
    assert all("LOCK IN SHARE MODE" in sql for sql in reads), reads


# ----------------------------------------------------------------- KBallot lifecycle


def _kballot(db, sid: str) -> tuple[KBallot, list[ModelOutput]]:
    outs = make_outputs(db, 4)
    crit = overall_criterion(db)
    b = KBallot(
        task_id=outs[0].task_id,
        criterion_id=crit.id,
        session_id=sid,
        output_ids_json=json.dumps([o.id for o in outs]),
    )
    db.add(b)
    db.commit()
    return b, outs


def test_kvote_resolves_once_and_a_repeat_is_409_with_no_extra_relations():
    sid = uuid.uuid4().hex
    with SessionLocal() as db:
        ballot, outs = _kballot(db, sid)
        bid, best = ballot.id, outs[2].id
    c = _client(sid)
    r = c.post("/api/kvote", json={"ballot_id": bid, "best_output_id": best})
    assert r.status_code == 200, r.text
    r2 = c.post("/api/kvote", json={"ballot_id": bid, "best_output_id": outs[0].id})
    assert (r2.status_code, r2.json()["detail"]) == (409, "Ballot already resolved")
    with SessionLocal() as db:
        b = db.get(KBallot, bid)
        assert (b.resolved, b.best_output_id) == (True, best)
        comps = db.query(Comparison).filter_by(ballot_id=bid).all()
        assert sorted((cm.output_a_id, cm.output_b_id) for cm in comps) == [
            (best, outs[0].id),
            (best, outs[1].id),
            (best, outs[3].id),
        ]
        assert [cm.vote.winner for cm in comps] == ["a", "a", "a"]
        assert [db.get(ModelOutput, o.id).n_comparisons for o in outs] == [1, 1, 3, 1]
        assert db.get(VoterSession, sid).n_votes == 1


def test_kvote_all_bad_resolves_with_no_relations_and_cannot_be_re_resolved():
    sid = uuid.uuid4().hex
    with SessionLocal() as db:
        ballot, outs = _kballot(db, sid)
        bid = ballot.id
    c = _client(sid)
    r = c.post("/api/kvote", json={"ballot_id": bid, "best_output_id": None})
    assert r.status_code == 200, r.text
    # An 'all bad' ballot is resolved too: a later pick must not turn it into 3 wins.
    r2 = c.post("/api/kvote", json={"ballot_id": bid, "best_output_id": outs[0].id})
    assert r2.status_code == 409
    with SessionLocal() as db:
        b = db.get(KBallot, bid)
        assert (b.resolved, b.best_output_id) == (True, None)
        assert db.query(Comparison).filter_by(ballot_id=bid).count() == 0


def test_kvote_with_an_output_not_on_the_ballot_leaves_it_unresolved():
    sid = uuid.uuid4().hex
    with SessionLocal() as db:
        ballot, outs = _kballot(db, sid)
        bid = ballot.id
    c = _client(sid)
    r = c.post("/api/kvote", json={"ballot_id": bid, "best_output_id": outs[0].id + 10_000})
    assert (r.status_code, r.json()["detail"]) == (
        400,
        "best_output_id not among the shown outputs",
    )
    with SessionLocal() as db:
        assert db.get(KBallot, bid).resolved is False
    # positive control: the refused attempt did not burn the ballot
    assert (
        c.post("/api/kvote", json={"ballot_id": bid, "best_output_id": outs[1].id}).status_code
        == 200
    )


@pytest.mark.xfail(
    strict=True,
    reason="the double count is fixed (api_kvote claims the ballot with a conditional UPDATE, "
    "and n == hits == 3 here); what still fails is the harness: request 2 runs INSIDE request "
    "1's open write transaction, so it waits out the SQLite busy timeout and answers 503, not "
    "409. Two real requests cannot interleave that way; passing it would mean committing the "
    "claim apart from the expansion, which can burn a ballot with no relations recorded",
)
def test_concurrent_kvotes_on_one_ballot_record_it_once(monkeypatch):
    sid = uuid.uuid4().hex
    with SessionLocal() as db:
        ballot, outs = _kballot(db, sid)
        bid, best = ballot.id, outs[0].id
        control, ctl_outs = _kballot(db, sid)
        cid, ctl_best = control.id, ctl_outs[0].id

    # Positive control: one submit records exactly K-1 = 3 relations.
    r = _client(sid).post("/api/kvote", json={"ballot_id": cid, "best_output_id": ctl_best})
    assert r.status_code == 200, r.text
    with SessionLocal() as db:
        assert db.query(Comparison).filter_by(ballot_id=cid).count() == 3

    real = service.resolve_kballot
    inner: dict = {}

    def interleaved(db, ballot, best_output_id, session_id):
        if ballot.id == bid and not inner:
            # Request 1 passed `if ballot.resolved` and has not written yet; request 2 (a
            # double-tap, a retried fetch) runs to completion now. Claim the hook first so
            # request 2's own call goes straight through.
            inner["started"] = True
            inner["resp"] = _client(sid).post(
                "/api/kvote", json={"ballot_id": bid, "best_output_id": best}
            )
        return real(db, ballot, best_output_id, session_id)

    monkeypatch.setattr(service, "resolve_kballot", interleaved)
    outer = _client(sid).post("/api/kvote", json={"ballot_id": bid, "best_output_id": best})
    codes = sorted([outer.status_code, inner["resp"].status_code])
    with SessionLocal() as db:
        n = db.query(Comparison).filter_by(ballot_id=bid).count()
        hits = db.get(ModelOutput, best).n_comparisons
    assert (codes, n, hits) == ([200, 409], 3, 3)


# ----------------------------------------------------------------- pairwise vote lifecycle


def _served_comparisons(sid: str, n_pairs: int) -> tuple[list[int], list[int]]:
    with SessionLocal() as db:
        outs = make_outputs(db, 2 * n_pairs)
        crit = overall_criterion(db)
        ids = []
        for i in range(n_pairs):
            cm = Comparison(
                task_id=outs[0].task_id,
                output_a_id=outs[2 * i].id,
                output_b_id=outs[2 * i + 1].id,
                criterion_id=crit.id,
                session_id=sid,
            )
            db.add(cm)
            db.flush()
            ids.append(cm.id)
        db.commit()
        return ids, [o.id for o in outs]


def test_a_comparison_is_voted_once_and_a_repeat_does_not_move_counts():
    sid = uuid.uuid4().hex
    (cid,), (oa, ob) = _served_comparisons(sid, 1)
    c = _client(sid)
    r = c.post("/api/vote", json={"comparison_id": cid, "winner": "b"})
    assert r.status_code == 200, r.text
    r2 = c.post("/api/vote", json={"comparison_id": cid, "winner": "a"})
    assert (r2.status_code, r2.json()["detail"]) == (409, "Comparison already voted")
    with SessionLocal() as db:
        assert [v.winner for v in db.query(Vote).filter_by(comparison_id=cid)] == ["b"]
        assert (db.get(ModelOutput, oa).n_comparisons, db.get(ModelOutput, ob).n_comparisons) == (
            1,
            1,
        )
        assert db.get(VoterSession, sid).n_votes == 1


# ----------------------------------------------------------------- captcha verification lifecycle


@pytest.fixture
def single_use_captcha(monkeypatch):
    """REQUIRE_CAPTCHA on, with siteverify replaced by a single-use token store (what Turnstile
    is: a token verifies once, then reports failure)."""
    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", True)
    monkeypatch.setattr(config, "CAPTCHA_SECRET", "test-secret")
    live = {"tok-ctl", "tok-bug"}

    def verify(token, *, _post=None):
        if token in live:
            live.discard(token)
            return True
        return False

    monkeypatch.setattr(integrity, "verify_captcha", verify)
    integrity.reset_captcha_sessions()
    yield
    integrity.reset_captcha_sessions()


def test_a_session_verified_on_a_refused_request_stays_verified_after_restart(single_use_captcha):
    # Positive control: verified on a vote that commits -> survives the restart.
    ok_sid = uuid.uuid4().hex
    (c1, c2), _ = _served_comparisons(ok_sid, 2)
    ok = _client(ok_sid)
    assert (
        ok.post(
            "/api/vote",
            json={"comparison_id": c1, "winner": "a"},
            headers={"X-Captcha-Token": "tok-ctl"},
        ).status_code
        == 200
    )
    integrity.reset_captcha_sessions()  # restart / deploy / second machine
    assert (
        ok.post(
            "/api/vote",
            json={"comparison_id": c2, "winner": "a"},
            headers={"X-Captcha-Token": "tok-ctl"},
        ).status_code
        == 200
    )
    # Gate control: an unverified session with a spent token is refused.
    assert (
        _client(uuid.uuid4().hex)
        .post(
            "/api/vote",
            json={"comparison_id": c2, "winner": "a"},
            headers={"X-Captcha-Token": "tok-ctl"},
        )
        .status_code
        == 403
    )

    sid = uuid.uuid4().hex
    (cid,), _ = _served_comparisons(sid, 1)
    c = _client(sid)
    # The session solves the challenge; its first request is refused AFTER the gate passed
    # (here: a comparison id that no longer exists). The token is now spent at the provider.
    r = c.post(
        "/api/vote",
        json={"comparison_id": -1, "winner": "a"},
        headers={"X-Captcha-Token": "tok-bug"},
    )
    assert r.status_code == 404
    integrity.reset_captcha_sessions()  # restart
    r = c.post(
        "/api/vote",
        json={"comparison_id": cid, "winner": "a"},
        headers={"X-Captcha-Token": "tok-bug"},
    )
    assert r.status_code == 200, r.text


# ----------------------------------------------------------------- flag / hide / restore lifecycle


def _flag_target(db) -> ModelOutput:
    t = sdb.task(db, sdb.cat(db, f"fl-{uuid.uuid4().hex[:6]}"))
    g = sdb.gen(db, f"fl-{uuid.uuid4().hex[:6]}")
    return sdb.out(db, t, g)


def test_flags_hide_at_threshold_and_repeat_flags_are_idempotent(mem):
    from app import flags

    o = _flag_target(mem)
    assert flags.record_flag(mem, o.id, "s1", "not_the_organism", threshold=2) == (False, 1)
    assert flags.record_flag(mem, o.id, "s1", "not_the_organism", threshold=2) == (False, 1)
    assert o.hidden_at is None
    assert flags.record_flag(mem, o.id, "s2", "failed", threshold=2) == (True, 2)
    stamp = o.hidden_at
    assert stamp is not None
    # A later flag on a hidden output neither re-stamps nor double-counts.
    assert flags.record_flag(mem, o.id, "s2", "failed", threshold=2) == (True, 2)
    assert flags.record_flag(mem, o.id, "s3", "failed", threshold=2) == (True, 3)
    assert o.hidden_at == stamp
    assert mem.query(OutputFlag).filter_by(output_id=o.id).count() == 3


def test_admin_restore_is_not_undone_by_a_repeated_flag(mem):
    from app import flags

    o = _flag_target(mem)
    assert flags.record_flag(mem, o.id, "s1", "not_the_organism", threshold=1) == (True, 1)
    o.hidden_at = None  # exactly what POST /admin/outputs/{id}/restore does
    mem.flush()

    # Positive control: a NEW session's report after the restore is a new event and re-hides.
    o2 = _flag_target(mem)
    assert flags.record_flag(mem, o2.id, "s1", "x", threshold=1) == (True, 1)
    o2.hidden_at = None
    assert flags.record_flag(mem, o2.id, "s2", "x", threshold=1) == (True, 2)

    # The bug: the same session clicking flag again (a stale tab) adds no flag (count stays 1)
    # yet still overrides the curator's restore.
    hidden, count = flags.record_flag(mem, o.id, "s1", "not_the_organism", threshold=1)
    assert count == 1
    assert (hidden, o.hidden_at) == (False, None)


# ----------------------------------------------------------------- Metric ok <-> error lifecycle


def _metric_output(db, tmp_path, monkeypatch):
    from app import storage

    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    storage.get_storage.cache_clear()
    t = sdb.task(db, sdb.cat(db, f"m-{uuid.uuid4().hex[:6]}"))
    g = sdb.gen(db, f"m-{uuid.uuid4().hex[:6]}")
    o = sdb.out(db, t, g, asset_path="recon/x.glb")
    storage.get_storage().save("recon/x.glb", b"glTF-bytes")
    return o


_CARD = {
    "bundle_version": "sha-1",
    "metrics": {
        "chamfer": 0.012,
        "matched_gt_index": 3,
        "fscore_at_tau": 0.81,
        "coverage": 0.9,
        "params": {"tau": 0.02, "n_points": 4096, "seed": 7, "metric": "chamfer_v2"},
    },
    "band": {"band_median": 0.01, "band_p75": 0.02},
    "within_variation": True,
}


def _boom(glb, slug):
    raise RuntimeError("scorer 503")


def test_metric_error_then_ok_rescore_clears_the_error(mem, tmp_path, monkeypatch):
    from app import recon_service

    o = _metric_output(mem, tmp_path, monkeypatch)
    m = recon_service.score_and_store(mem, o, scorer=_boom)
    assert (m.status, m.detail, m.chamfer) == ("error", "scorer 503", None)
    m = recon_service.score_and_store(mem, o, scorer=lambda glb, slug: _CARD)
    assert (m.status, m.detail, m.chamfer, m.fscore, m.species_verdict, m.gt_version_hash) == (
        "ok",
        "",
        0.012,
        0.81,
        "PASS",
        "sha-1",
    )
    assert mem.query(Metric).filter_by(output_id=o.id).count() == 1  # upsert, never a 2nd row


def test_metric_ok_then_error_rescore_does_not_keep_stale_scores(mem, tmp_path, monkeypatch):
    from app import recon_service, spotlight

    o = _metric_output(mem, tmp_path, monkeypatch)
    m = recon_service.score_and_store(mem, o, scorer=lambda glb, slug: _CARD)
    # Positive control: the ok row carries its scores, and the spotlight shows them.
    assert (m.status, m.chamfer) == ("ok", 0.012)
    assert spotlight._metrics_dict(m)["chamfer"] == 0.012

    m = recon_service.score_and_store(mem, o, scorer=_boom)
    assert (m.status, m.detail) == ("error", "scorer 503")
    assert spotlight.derive_flags(m) == [("unscored", "no objective score")]
    assert (m.chamfer, m.fscore, m.coverage, m.species_verdict) == (None, None, None, None)
    assert spotlight._metrics_dict(m)["chamfer"] is None


def test_metric_ok_then_unreadable_card_clears_the_scores(mem, tmp_path, monkeypatch):
    """A card no column can hold is an error like a failed scorer, and clears the earlier run's
    scores the same way. `within_variation` is the scorer's yes or no: the string "false" was
    read by its truthiness and stored as a PASS over the old row."""
    from app import recon_service

    o = _metric_output(mem, tmp_path, monkeypatch)
    m = recon_service.score_and_store(mem, o, scorer=lambda glb, slug: _CARD)
    assert (m.status, m.chamfer, m.species_verdict, m.gt_version_hash) == (
        "ok",
        0.012,
        "PASS",
        "sha-1",
    )  # positive control
    bad = {**_CARD, "within_variation": "false"}
    m = recon_service.score_and_store(mem, o, scorer=lambda glb, slug: bad)
    assert (m.status, m.detail) == (
        "error",
        "scorer card within_variation is not a boolean: 'false'",
    )
    assert [getattr(m, f) for f in recon_service._RESULT_FIELDS] == [None] * 11
    assert (m.scorer_version, m.gt_version_hash) == ("", "")


# ----------------------------------------------------------------- D-Gen promotion lifecycle


def test_a_second_dgen_promotion_does_not_rewrite_the_first_entrants_mesh(mem, tmp_path):
    from app.dgen import ingest_best

    t = sdb.task(mem, sdb.cat(mem, "dgen-cat"))
    mem.add(TraitRubric(task_id=t.id, taxon="Zea mays", traits_json="[]"))
    mem.flush()
    score = {"trait_results": [], "completeness_category": "complete", "completeness_score": 1.0}

    def promote(run_bytes: bytes) -> ModelOutput:
        run = DGenRun(model_id="vendor/model-a")
        mem.add(run)
        mem.flush()
        it = DGenIteration(run_id=run.id, taxon="Zea mays", round=1, fidelity=0.5, status="ok")
        mem.add(it)
        mem.flush()
        src = tmp_path / f"src-{run.id}.glb"
        src.write_bytes(run_bytes)
        oid = ingest_best(
            mem,
            model_id="vendor/model-a",
            task_id=t.id,
            glb_src=src,
            best_score=score,
            best_iter=it,
            asset_dir=tmp_path / "assets",
        )
        mem.flush()
        assert (it.is_best, it.output_id) == (True, oid)
        return None if oid is None else mem.get(ModelOutput, oid)

    first = promote(b"RUN-1-MESH")
    # Positive control: the first entrant serves the mesh it was promoted with.
    assert (tmp_path / "assets" / first.asset_path).read_bytes() == b"RUN-1-MESH"
    second = promote(b"RUN-2-MESH")
    # One entrant per (task, generator): the second run marks its best round, adds no entrant.
    assert second is None
    assert mem.query(ModelOutput).filter_by(task_id=t.id).count() == 1
    # Votes already cast on `first` were cast on RUN-1's mesh; it must still be that mesh.
    assert (tmp_path / "assets" / first.asset_path).read_bytes() == b"RUN-1-MESH"


# ----------------------------------------------------------------- commission attempt lifecycle


def test_commission_dispatch_failure_is_retryable_then_ok_then_skipped(mem, tmp_path):
    from app import commission

    t = sdb.task(mem, sdb.cat(mem, "comm-cat"))
    mem.commit()
    calls = {"complete": 0, "run": 0}
    plan = [RuntimeError("upstream 503"), "```python\nimport bpy\n```"]

    def complete_fn(model_id, prompt):
        calls["complete"] += 1
        step = plan.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def run_fn(script, out_glb):
        calls["run"] += 1
        Path(out_glb).write_bytes(b"MESH")
        return {
            "status": "ok",
            "stderr": "",
            "glb_path": str(out_glb),
            "mesh_stats": {"faces": 1},
            "duration_ms": 5,
        }

    kw = dict(
        complete_fn=complete_fn,
        run_fn=run_fn,
        roster=["vendor/m1"],
        taxon_tasks=[("Zea mays", t.id)],
        asset_dir=tmp_path,
        protocol="repair",
    )
    c1 = commission.run_batch(mem, **kw)
    assert (c1["dispatch_failed"], c1["ok"], c1["skipped"]) == (1, 0, 0)
    assert mem.query(CommissionAttempt).count() == 0  # nothing burned: the pair stays retryable
    c2 = commission.run_batch(mem, **kw)
    assert (c2["dispatch_failed"], c2["ok"], c2["pass_oneshot"], c2["skipped"]) == (0, 1, 1, 0)
    att = mem.query(CommissionAttempt).one()
    assert (att.status, att.status_oneshot, att.rounds, att.protocol) == ("ok", "ok", 1, "repair")
    assert att.output_id is not None
    c3 = commission.run_batch(mem, **kw)  # repeated event: already measured under this protocol
    assert (c3["skipped"], c3["ok"]) == (1, 0)
    assert calls == {"complete": 2, "run": 1}
    assert mem.query(ModelOutput).count() == 1


@pytest.mark.parametrize(
    "returncode,expected",
    [(3, "script_error"), (1, "error"), (-9, "error"), (0, "invalid_mesh")],
)
def test_run_bpy_maps_each_runner_exit_to_one_status(monkeypatch, tmp_path, returncode, expected):
    from app import commission

    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return types.SimpleNamespace(returncode=returncode, stderr="trace")

    monkeypatch.setattr(commission.subprocess, "run", fake_run)
    res = commission.run_bpy("print(1)", out_glb=tmp_path / "o.glb", blender_bin="fake-blender")
    assert (res["status"], res["glb_path"], res["mesh_stats"]) == (expected, None, {})
    assert seen["cmd"][:3] == ["fake-blender", "--background", "--python"]


def test_run_bpy_timeout_and_harness_failures(monkeypatch, tmp_path):
    import subprocess

    from app import commission

    def timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])

    monkeypatch.setattr(commission.subprocess, "run", timeout)
    assert commission.run_bpy("x", out_glb=tmp_path / "o.glb", timeout_s=7) == {
        "status": "timeout",
        "stderr": "wall-clock timeout",
        "duration_ms": 7000,
        "glb_path": None,
        "mesh_stats": {},
    }
    monkeypatch.setattr(
        commission.subprocess,
        "run",
        lambda cmd, **kw: types.SimpleNamespace(returncode=4, stderr="E"),
    )
    with pytest.raises(commission.HarnessError, match="OUR GLB export failed"):
        commission.run_bpy("x", out_glb=tmp_path / "o.glb")

    def missing(cmd, **kw):
        raise FileNotFoundError("no blender")

    monkeypatch.setattr(commission.subprocess, "run", missing)
    with pytest.raises(commission.HarnessError, match="cannot execute"):
        commission.run_bpy("x", out_glb=tmp_path / "o.glb")


@pytest.mark.parametrize(
    "statuses,expected_rounds,final",
    [
        (["ok"], 1, "ok"),
        (["script_error", "ok"], 2, "ok"),
        (["timeout", "invalid_mesh", "script_error"], 3, "script_error"),
    ],
)
def test_run_with_repair_retries_only_failed_runs(statuses, expected_rounds, final):
    from app import commission

    prompts: list[str] = []
    runs = list(statuses)

    def complete_fn(model_id, prompt):
        prompts.append(prompt)
        return f"```python\n# v{len(prompts)}\n```"

    def run_fn(script, out_glb):
        return {"status": runs.pop(0), "stderr": "Traceback: boom"}

    res = commission.run_with_repair(
        complete_fn=complete_fn, run_fn=run_fn, model_id="m", prompt="P", out_glb="o.glb"
    )
    assert (res["rounds"], res["run"]["status"], res["status_oneshot"]) == (
        expected_rounds,
        final,
        statuses[0],
    )
    assert len(prompts) == expected_rounds and runs == []
    assert res["script"] == f"# v{expected_rounds}"


# ----------------------------------------------------------------- image->3D job lifecycle


class _Clock:
    def __init__(self):
        self.t = 0.0
        self.sleeps: list[float] = []

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


class _Job:
    """A provider job scripted as a list of poll statuses; the last one repeats forever.
    Each poll costs `poll_cost` seconds of wall clock (network + server time)."""

    def __init__(
        self, clock, statuses, *, url="https://x/m.glb", glb=b"GLB", poll_cost=0.0, cap=2000
    ):
        self.clock, self.statuses, self.url, self.glb = clock, list(statuses), url, glb
        self.poll_cost, self.cap = poll_cost, cap
        self.polls = 0
        self.downloads: list[str] = []

    def _next(self):
        self.polls += 1
        if self.polls > self.cap:
            raise RuntimeError("runaway poll loop")
        self.clock.t += self.poll_cost
        s = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return s

    # tripo
    def upload(self, image_bytes, api_key):
        return "tok"

    def create_task(self, tok, api_key):
        return "task-1"

    def poll(self, req, api_key):
        s = self._next()
        return s, (self.url if (s or "").lower() in image3d._SUCCESS else None)

    # fal / replicate
    def submit(self, *a, **kw):
        return {"req": 1}

    def download(self, url):
        self.downloads.append(url)
        return self.glb


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(
        image3d, "time", types.SimpleNamespace(monotonic=c.monotonic, sleep=c.sleep)
    )
    return c


def _gen(kind, job, **kw):
    if kind == "tripo":
        return image3d.generate_tripo(b"img", api_key="k", transport=job, **kw)
    if kind == "fal":
        return image3d.generate_fal(b"img", api_key="k", model="m/x", transport=job, **kw)
    return image3d.generate_replicate(b"img", api_key="k", model="m/x", transport=job, **kw)


@pytest.mark.parametrize("kind", ["tripo", "fal", "replicate"])
def test_provider_job_queued_running_success_downloads_once(clock, kind):
    job = _Job(clock, ["queued", "running", "success"])
    assert _gen(kind, job, poll_interval_s=5) == b"GLB"
    assert (job.polls, job.downloads, clock.sleeps) == (3, ["https://x/m.glb"], [5, 5])


@pytest.mark.parametrize("kind", ["tripo", "fal", "replicate"])
@pytest.mark.parametrize("terminal", sorted(image3d._FAILED))
def test_provider_job_failure_states_stop_without_download(clock, kind, terminal):
    job = _Job(clock, ["running", terminal, "success"])
    with pytest.raises(image3d.Image3DError) as ei:
        _gen(kind, job)
    expected = {
        "tripo": f"tripo task task-1 ended: {terminal}",
        "fal": f"fal m/x: {terminal}",
        "replicate": f"replicate m/x: {terminal}",
    }[kind]
    assert str(ei.value) == expected
    assert (job.polls, job.downloads) == (2, [])


@pytest.mark.parametrize("kind", ["fal", "replicate"])
def test_provider_status_case_is_normalised(clock, kind):
    # fal reports IN_QUEUE / IN_PROGRESS / COMPLETED in upper case.
    assert _gen(kind, _Job(clock, ["IN_QUEUE", "IN_PROGRESS", "COMPLETED"])) == b"GLB"
    with pytest.raises(image3d.Image3DError, match=r": CANCELLED$"):
        _gen(kind, _Job(clock, ["IN_PROGRESS", "CANCELLED"]))


@pytest.mark.parametrize(
    "kind,msg",
    [
        ("tripo", "tripo: success but no model url"),
        ("fal", "fal m/x: completed but no model url"),
        ("replicate", "replicate m/x: succeeded but no model url"),
    ],
)
def test_provider_success_without_a_result_is_a_failure(clock, kind, msg):
    job = _Job(clock, ["success"], url=None)
    with pytest.raises(image3d.Image3DError) as ei:
        _gen(kind, job)
    assert (str(ei.value), job.downloads) == (msg, [])
    empty = _Job(clock, ["success"], glb=b"")
    with pytest.raises(image3d.Image3DError, match="empty"):
        _gen(kind, empty)
    assert empty.downloads == ["https://x/m.glb"]


@pytest.mark.parametrize("kind", ["tripo", "fal", "replicate"])
def test_provider_job_that_never_finishes_times_out(clock, kind):
    job = _Job(clock, ["running"])
    with pytest.raises(image3d.Image3DError, match=r"timed out after 20s$"):
        _gen(kind, job, timeout_s=20, poll_interval_s=5)
    assert (job.polls, job.downloads) == (5, [])  # t = 0, 5, 10, 15, 20


@pytest.mark.parametrize(
    "poll_cost,interval", [(100.0, 5), (1.0, 0)], ids=["slow-polls", "zero-interval"]
)
def test_tripo_timeout_is_a_wall_clock_budget_like_the_other_providers(clock, poll_cost, interval):
    # Positive control: fal (same loop, wall-clock budget) stops once 300 s have passed.
    fal = _Job(clock, ["running"], poll_cost=poll_cost)
    with pytest.raises(image3d.Image3DError, match="timed out after 300s"):
        _gen("fal", fal, timeout_s=300, poll_interval_s=interval)
    budget_polls = fal.polls

    clock.t = 0.0
    tripo = _Job(clock, ["running"], poll_cost=poll_cost)
    with pytest.raises(image3d.Image3DError, match="timed out after 300s"):
        _gen("tripo", tripo, timeout_s=300, poll_interval_s=interval)
    assert tripo.polls == budget_polls


def test_send_with_retry_budgets_per_status(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(
        image3d, "time", types.SimpleNamespace(sleep=slept.append, monotonic=lambda: 0)
    )

    def responder(codes, headers=None):
        it = iter(codes)
        calls = {"n": 0}

        def call():
            calls["n"] += 1
            return types.SimpleNamespace(status_code=next(it), headers=headers or {})

        return call, calls

    # 503 forever: 5 attempts, 4 backoffs, the last response is handed back.
    call, n = responder([503] * 5)
    assert image3d._send_with_retry(call).status_code == 503
    assert (n["n"], slept) == (5, [2.0, 4.0, 8.0, 16.0])
    # 403 forever: only the short flaky budget (3 attempts).
    slept.clear()
    call, n = responder([403] * 5)
    assert image3d._send_with_retry(call).status_code == 403
    assert (n["n"], slept) == (3, [2.0, 4.0])
    # Recovery mid-way stops retrying at once; Retry-After is honoured and capped.
    slept.clear()
    call, n = responder([429, 200], headers={"Retry-After": "3600"})
    assert image3d._send_with_retry(call).status_code == 200
    assert (n["n"], slept) == (2, [60.0])
