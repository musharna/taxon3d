"""Concurrency and re-entrancy audit: parallel requests on shared rows and shared process state,
and retries of calls that are not safe to repeat.

The arena's sync routes run in FastAPI's threadpool, so two requests run at once in one process,
each with its own database session. Every race here is driven deterministically: a second
thread is let in at the exact point where the interpreter or the database can switch to it (a
cursor event, or a forced switch between two bytecodes of the code under test), never by
sleeping and hoping.

Each race has two tests. A plain one runs the one-at-a-time path, so a broken fixture or model
change fails it outright. The racing one, a strict xfail until its bug was fixed, holds exactly one
`assert`, the bug's; everything else that can go wrong in it (setup, a thread that never arrives, a
deadlock) raises `HarnessError` or the error itself, which is not an AssertionError, so it does not
read as the race coming back.

Databases are private SQLite files in `tmp_path`, built with the app's own engine arguments,
pragmas and session settings, so two sessions are two real connections (an in-memory database
would hand both the same connection). No network: HTTP goes through `httpx.MockTransport`, and
the real transport refuses to connect.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque

import httpx
import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import sessionmaker

from app import config, database, image3d, integrity, ingest, ranking, service, submissions
from app.models import (
    Base,
    Category,
    Comparison,
    Criterion,
    Generator,
    ModelOutput,
    Rating,
    Submission,
    Task,
    Vote,
)

JOIN_S = 10
#: How long a forced thread switch waits for the other thread. A fixed (locked) implementation
#: never lets the other thread arrive, so the pause must end on its own and let the code go on.
PAUSE_S = 3


class HarnessError(Exception):
    """The test's own machinery failed. Never a finding."""


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    def refuse(self, request):
        raise HarnessError(f"real network call to {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


# ------------------------------------------------------------------------------- shared helpers


@pytest.fixture
def file_db(tmp_path):
    """(engine, session factory) on a private SQLite file, configured as `app.database` is."""
    url = f"sqlite:///{tmp_path / 'race.db'}"
    engine = create_engine(url, future=True, **database.engine_kwargs(url))

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _record):  # noqa: ANN001 — the app's own pragmas, shorter wait
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=10000")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)
    yield engine, factory
    engine.dispose()


def test_file_db_sessions_are_configured_like_the_apps():
    """The fixture is only a stand-in if its sessions behave like `SessionLocal()`'s."""
    kw = database._session_factory.kw
    assert (kw["autoflush"], kw["expire_on_commit"]) == (False, False)
    assert database.engine_kwargs("sqlite:///x.db") == {
        "connect_args": {"check_same_thread": False, "timeout": 30}
    }


class SecondRequest:
    """Run `fn(session)` on its own thread and session, as a second HTTP request would.

    `touched` is set once that thread has finished reading a row of `table`, or is about to
    write anything (a write may have to wait for the first request's lock, so the first request
    must be free to commit then). The caller commits the first request after `touched`, which
    puts that commit exactly between the second request's read and its write.
    """

    def __init__(self, engine, factory, table: str, fn, *, after=None):
        self.engine, self.factory, self.fn, self.after = engine, factory, fn, after
        self.read_marker = f"from {table}"
        self.touched = threading.Event()
        self.error: str | None = None
        self.thread = threading.Thread(target=self._run, name="second-request", daemon=True)

    def _mine(self) -> bool:
        return threading.current_thread() is self.thread

    def _after(self, conn, cursor, statement, params, context, executemany):  # noqa: ANN001
        if self._mine() and self.read_marker in statement.lower():
            self.touched.set()

    def _before(self, conn, cursor, statement, params, context, executemany):  # noqa: ANN001
        if self._mine() and statement.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE")):
            self.touched.set()

    def _run(self):
        db = self.factory()
        try:
            self.fn(db)
            if self.after is not None:
                self.after.wait(JOIN_S)
            db.commit()
        except Exception as e:  # noqa: BLE001 — reported to the test as a value
            db.rollback()
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.touched.set()
            db.close()

    def _finish(self) -> None:
        """Join the thread and take the cursor hooks off the engine, whatever happened."""
        self.thread.join(JOIN_S)
        for name, fn in (
            ("after_cursor_execute", self._after),
            ("before_cursor_execute", self._before),
        ):
            if event.contains(self.engine, name, fn):
                event.remove(self.engine, name, fn)
        if self.thread.is_alive():
            raise HarnessError("second request deadlocked")

    def __enter__(self):
        event.listen(self.engine, "after_cursor_execute", self._after)
        event.listen(self.engine, "before_cursor_execute", self._before)
        self.thread.start()
        if not self.touched.wait(JOIN_S):
            self._finish()
            raise HarnessError("second request never reached the database")
        return self

    def __exit__(self, *exc):
        self._finish()
        return False


# --------------------------------------------------------------- moderation: approve and reject


def _pending_submission(db, n: int) -> int:
    """A pending submission whose generator already exists (the common re-submitter case)."""
    cat = db.scalars(select(Category).where(Category.slug == "plants")).first()
    if cat is None:
        cat = Category(slug="plants", name="Plants")
        db.add(cat)
        db.flush()
        db.add(Task(category_id=cat.id, title="Rosa", prompt="p"))
        db.add(Generator(slug="community-gen", name="Community", paradigm="image_recon"))
        db.flush()
    task = db.scalars(select(Task)).first()
    sub = Submission(
        task_id=task.id,
        generator_slug="community-gen",
        generator_name="Community",
        title=f"sub {n}",
        asset_path=f"submissions/{n}.glb",
        asset_format="glb",
        meta_json='{"sha256": "x"}',
        session_id=f"s{n}",
        status="pending",
    )
    db.add(sub)
    db.commit()
    return sub.id


def _moderation_state(factory, sub_id):
    with factory() as db:
        sub = db.get(Submission, sub_id)
        outs = db.scalars(
            select(ModelOutput.id)
            .where(ModelOutput.asset_path == sub.asset_path, ModelOutput.hidden_at.is_(None))
            .order_by(ModelOutput.id)
        ).all()
        return sub.status, sub.review_note, sub.model_output_id, list(outs)


def test_a_second_approval_after_the_first_committed_is_refused(file_db):
    """Control for the race below: one approval after the other mints one output."""
    _engine, factory = file_db
    with factory() as db:
        control = _pending_submission(db, 1)
    with factory() as a:
        out = submissions.approve(a, control, "first")
        a.commit()
        out_id = out.id
    with factory() as b:
        with pytest.raises(ingest.IngestError) as e:
            submissions.approve(b, control, "second")
    assert str(e.value) == "Submission already approved."
    assert _moderation_state(factory, control) == ("approved", "first", out_id, [out_id])


def test_two_concurrent_approvals_of_one_submission_mint_one_output(file_db):
    engine, factory = file_db
    with factory() as db:
        raced = _pending_submission(db, 2)
    # Admin B's request reads the row after A's approval flushed but before A committed.
    a = factory()
    out = submissions.approve(a, raced, "first")
    with SecondRequest(
        engine, factory, "submission", lambda b: submissions.approve(b, raced, "second")
    ) as second:
        a.commit()
        a.close()
    assert (_moderation_state(factory, raced), second.error) == (
        ("approved", "first", out.id, [out.id]),
        "IngestError: Submission already approved.",
    )


def test_a_reject_after_the_approval_committed_is_refused(file_db):
    """Control for the race below: a late reject is refused and changes nothing."""
    _engine, factory = file_db
    with factory() as db:
        control = _pending_submission(db, 1)
    with factory() as a:
        out = submissions.approve(a, control, "ok")
        a.commit()
        out_id = out.id
    with factory() as b:
        with pytest.raises(ingest.IngestError) as e:
            submissions.reject(b, control, "spam")
    assert str(e.value) == "Submission already approved."
    assert _moderation_state(factory, control) == ("approved", "ok", out_id, [out_id])


def test_reject_racing_an_approval_cannot_leave_a_rejected_submission_in_the_arena(file_db):
    engine, factory = file_db
    with factory() as db:
        raced = _pending_submission(db, 2)
    # Moderator B rejects while moderator A's approval is in flight.
    a = factory()
    out = submissions.approve(a, raced, "ok")
    with SecondRequest(
        engine, factory, "submission", lambda b: submissions.reject(b, raced, "spam")
    ) as second:
        a.commit()
        a.close()
    assert (_moderation_state(factory, raced), second.error) == (
        ("approved", "ok", out.id, [out.id]),
        "IngestError: Submission already approved.",
    )


# ------------------------------------------------------------------ submission slot reservation


def test_reserve_slot_holds_its_cap_under_a_threaded_burst(file_db):
    """Eight requests from one session claim slots at once; exactly the cap's worth succeed."""
    _engine, factory = file_db
    with factory() as db:
        db.add(Category(slug="plants", name="Plants"))
        db.flush()
        db.add(Task(category_id=1, title="Rosa", prompt="p"))
        db.commit()

    # Control: one at a time, the fourth claim of a cap-3 session is refused.
    with factory() as db:
        serial = [submissions.reserve_slot(db, "calm", 1, 3) for _ in range(4)]
    assert serial == [1, 2, 3, None]

    start = threading.Barrier(8, timeout=JOIN_S)
    got: list[int | None] = []
    lock = threading.Lock()

    def claim():
        with factory() as db:
            start.wait()
            slot = submissions.reserve_slot(db, "burst", 1, 3)
        with lock:
            got.append(slot)

    threads = [threading.Thread(target=claim) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(JOIN_S)
    with factory() as db:
        held = db.scalars(select(Submission.status).where(Submission.session_id == "burst")).all()
    assert (sum(s is not None for s in got), sum(s is None for s in got), held) == (
        3,
        5,
        ["reserved", "reserved", "reserved"],
    )


# -------------------------------------------------------------------- vote bookkeeping (apply_vote)


def _vote_fixture(db, tag: str):
    """Output W (generator gw) beats X and Y in two comparisons from two voters; both votes stored."""
    cat = db.scalars(select(Category)).first()
    if cat is None:
        cat = Category(slug="plants", name="Plants")
        db.add(cat)
        db.flush()
        db.add(Task(category_id=cat.id, title="Rosa", prompt="p"))
        db.add(Criterion(slug="fidelity", name="Fidelity"))
        db.flush()
    task = db.scalars(select(Task)).first()
    crit = db.scalars(select(Criterion)).first()
    gens = [Generator(slug=f"{tag}-{s}", name=s, paradigm="image_recon") for s in "wxy"]
    db.add_all(gens)
    db.flush()
    outs = [
        ModelOutput(task_id=task.id, generator_id=g.id, asset_path=f"{g.slug}.glb") for g in gens
    ]
    db.add_all(outs)
    db.flush()
    db.add_all([Rating(generator_id=g.id, criterion_id=crit.id, category_id=None) for g in gens])
    w, x, y = outs
    votes = []
    for loser, sid in ((x, f"{tag}-v1"), (y, f"{tag}-v2")):
        comp = Comparison(
            task_id=task.id,
            output_a_id=w.id,
            output_b_id=loser.id,
            criterion_id=crit.id,
            session_id=sid,
        )
        db.add(comp)
        db.flush()
        vote = Vote(comparison_id=comp.id, winner="a", session_id=sid)
        db.add(vote)
        db.flush()
        votes.append(vote.id)
    db.commit()
    return [o.id for o in outs], [g.id for g in gens], votes


def _bookkeeping(factory, out_ids, gen_ids):
    with factory() as db:
        n = [db.get(ModelOutput, i).n_comparisons for i in out_ids]
        r = {
            r.generator_id: (r.n_games, round(r.elo, 9))
            for r in db.scalars(select(Rating).where(Rating.generator_id.in_(gen_ids)))
        }
        return n, [r[g] for g in gen_ids]


def _expected_after_two_wins():
    """W (1000) beats X (1000), then the updated W beats Y (1000), at the configured K."""
    w1, x1 = ranking.elo_update(1000.0, 1000.0, 1.0, k=config.ELO_K)
    w2, y1 = ranking.elo_update(w1, 1000.0, 1.0, k=config.ELO_K)
    return [2, 1, 1], [(2, round(w2, 9)), (1, round(x1, 9)), (1, round(y1, 9))]


def _apply(db, vote_id):
    service.apply_vote(db, db.get(Vote, vote_id))


def test_two_votes_one_request_after_the_other_both_count(file_db):
    """Control for the race below: sequential votes give both counts and both Elo steps."""
    _engine, factory = file_db
    with factory() as db:
        outs, gens, votes = _vote_fixture(db, "control")
    for vid in votes:
        with factory() as db:
            _apply(db, vid)
            db.commit()
    assert _bookkeeping(factory, outs, gens) == _expected_after_two_wins()


def test_two_concurrent_votes_on_one_output_both_count(file_db):
    engine, factory = file_db
    with factory() as db:
        r_outs, r_gens, r_votes = _vote_fixture(db, "raced")
    # Voter 2's request reads W's counters after voter 1's read, before voter 1 commits.
    a = factory()
    _apply(a, r_votes[0])
    a_committed = threading.Event()
    second = SecondRequest(
        engine, factory, "model_output", lambda b: _apply(b, r_votes[1]), after=a_committed
    )
    with second:
        a.commit()
        a.close()
        a_committed.set()
    if second.error is not None:  # not the finding: both votes must be stored either way
        raise RuntimeError(f"second vote failed: {second.error}")
    assert _bookkeeping(factory, r_outs, r_gens) == _expected_after_two_wins()


def _second_vote_shares_only_the_generator(db):
    """Two stored votes that share generator W but no output: W's two outputs beat X's and Y's."""
    outs, gens, votes = _vote_fixture(db, "gen")
    first = db.get(ModelOutput, outs[0])
    twin = ModelOutput(task_id=first.task_id, generator_id=gens[0], asset_path="twin.glb")
    db.add(twin)
    db.flush()
    db.get(Comparison, db.get(Vote, votes[1]).comparison_id).output_a_id = twin.id
    return outs + [twin.id], gens, votes


def test_two_concurrent_votes_on_one_generator_keep_both_elo_steps(file_db):
    """The rating is shared by every output of a generator, so no output's counter guards it."""
    engine, factory = file_db
    with factory() as db:
        outs, gens, votes = _second_vote_shares_only_the_generator(db)
        db.commit()
    a = factory()
    _apply(a, votes[0])
    a_committed = threading.Event()
    second = SecondRequest(
        engine, factory, "model_output", lambda b: _apply(b, votes[1]), after=a_committed
    )
    with second:
        a.commit()
        a.close()
        a_committed.set()
    if second.error is not None:
        raise HarnessError(f"second vote failed: {second.error}")
    _counts, ratings = _expected_after_two_wins()
    assert _bookkeeping(factory, outs, gens) == ([1, 1, 1, 1], ratings)


def test_a_vote_does_not_trust_rows_its_session_read_before_another_vote(file_db):
    """`expire_on_commit=False` keeps a session's rows as first read, across its own commits."""
    _engine, factory = file_db
    with factory() as db:
        outs, gens, votes = _vote_fixture(db, "stale")
    with factory() as b:
        held = [b.get(ModelOutput, outs[0]), *b.scalars(select(Rating))]
        b.commit()
        with factory() as a:
            _apply(a, votes[0])
            a.commit()
        if (held[0].n_comparisons, held[1].n_games) != (0, 0):
            raise HarnessError("the session re-read its rows; it is not stale")
        _apply(b, votes[1])
        b.commit()
    assert _bookkeeping(factory, outs, gens) == _expected_after_two_wins()


def test_a_vote_locks_its_generators_and_ratings_in_id_order(file_db):
    """SQLite drops FOR UPDATE, so its races above cannot show that Postgres gets row locks: this
    compiles the statements a vote runs for Postgres. The pair is voted on with the higher
    generator id first, and still locks the lower one first."""
    engine, factory = file_db
    with factory() as db:
        _outs, _gens, votes = _vote_fixture(db, "locks")
        comp = db.get(Comparison, db.get(Vote, votes[0]).comparison_id)
        comp.output_a_id, comp.output_b_id = comp.output_b_id, comp.output_a_id
        db.commit()
    ran = []

    @event.listens_for(engine, "before_execute")
    def _record(conn, clauseelement, multiparams, params, execution_options):  # noqa: ANN001
        if getattr(clauseelement, "is_select", False):
            ran.append(" ".join(str(clauseelement.compile(dialect=postgresql.dialect())).split()))

    with factory() as db:
        _apply(db, votes[0])
        db.commit()
    locking = [s[s.index("ORDER BY") :] for s in ran if "FOR " in s]
    assert locking == ["ORDER BY generator.id FOR NO KEY UPDATE", "ORDER BY rating.id FOR UPDATE"]


# --------------------------------------------------------------------- in-process rate limiter


class _SwitchingDeque(deque):
    """A bucket whose length check hands the interpreter to the other thread.

    CPython may switch threads between any two bytecodes; this makes it switch at the one place
    in `InMemoryRateLimiter.allow` where it matters, instead of waiting for a lucky schedule. If
    the other thread cannot get there (a lock holds it out), the pause times out and goes on."""

    barrier: threading.Barrier | None = None

    def __len__(self):
        n = super().__len__()
        if self.barrier is not None and threading.current_thread().name.startswith("voter-"):
            try:
                self.barrier.wait()
            except threading.BrokenBarrierError:
                pass
        return n


def _run_threads(n, target):
    out: dict[int, object] = {}

    def run(i):
        try:
            out[i] = target(i)
        except HarnessError as e:
            out[i] = e
        except Exception as e:  # noqa: BLE001 — the code under test's error, as a value
            out[i] = f"{type(e).__name__}: {e}"

    threads = [threading.Thread(target=run, args=(i,), name=f"voter-{i}") for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(JOIN_S)
    if any(t.is_alive() for t in threads):
        raise HarnessError("a voter thread is still running")
    for v in out.values():
        if isinstance(v, HarnessError):
            raise v
    return [out[i] for i in range(n)]


def test_rate_limit_cap_holds_one_request_at_a_time(monkeypatch):
    """Control for the race below: a limit of 1 lets exactly one of two serial calls through."""
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 60.0)
    lim = integrity.InMemoryRateLimiter()
    lim._buckets = defaultdict(_SwitchingDeque)  # inert without a barrier: same bucket type
    assert [lim.allow("sid", limit=1), lim.allow("sid", limit=1)] == [True, False]


def test_rate_limit_cap_holds_for_two_concurrent_requests(monkeypatch):
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 60.0)
    lim = integrity.InMemoryRateLimiter()
    _SwitchingDeque.barrier = threading.Barrier(2, timeout=PAUSE_S)
    lim._buckets = defaultdict(_SwitchingDeque)
    try:
        got = _run_threads(2, lambda _i: lim.allow("sid", limit=1))
    finally:
        _SwitchingDeque.barrier = None
    assert (sorted(got), len(lim._buckets["sid"])) == ([False, True], 1)


class _SweepPausingDeque(deque):
    """An idle bucket that, when the sweep inspects it, lets one other request run first."""

    in_sweep = threading.Event()
    other_done = threading.Event()

    def __len__(self):
        if threading.current_thread().name == "voter-0" and not self.in_sweep.is_set():
            self.in_sweep.set()
            self.other_done.wait(PAUSE_S)
        return super().__len__()


def test_rate_limit_sweep_drops_an_emptied_bucket(monkeypatch):
    """Control for the race below: alone, the 256th call sweeps the idle bucket and is allowed."""
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 60.0)
    monkeypatch.setattr(integrity.time, "monotonic", lambda: 1000.0)
    lim = integrity.InMemoryRateLimiter()
    lim._buckets["idle"] = deque()
    lim._calls = lim.SWEEP_EVERY - 1
    assert (lim.allow("sid", limit=5), sorted(lim._buckets)) == (True, ["sid"])


def test_rate_limit_sweep_survives_a_new_voter_arriving_mid_sweep(monkeypatch):
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 60.0)
    monkeypatch.setattr(integrity.time, "monotonic", lambda: 1000.0)
    lim = integrity.InMemoryRateLimiter()
    _SweepPausingDeque.in_sweep = threading.Event()
    _SweepPausingDeque.other_done = threading.Event()
    lim._buckets["idle"] = _SweepPausingDeque()
    lim._calls = lim.SWEEP_EVERY - 1

    def call(i):
        if i == 0:
            return lim.allow("sid", limit=5)  # the 256th call: sweeps
        if not _SweepPausingDeque.in_sweep.wait(JOIN_S):
            _SweepPausingDeque.other_done.set()
            raise HarnessError("the sweeping call never reached the idle bucket")
        try:
            return lim.allow("newcomer", limit=5)
        finally:
            _SweepPausingDeque.other_done.set()

    assert _run_threads(2, call) == [True, True]


# --------------------------------------------------------------------- retries of paid API calls


class _Wire:
    """A scripted HTTP peer: each answer is an (status, json) or an exception to raise."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.sent: list[httpx.Request] = []

    def __call__(self, request):
        self.sent.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, type) and issubclass(answer, Exception):
            raise answer("scripted", request=request)
        status, body = answer
        return httpx.Response(status, json=body)

    def fal(self):
        return image3d.FalTransport(httpx.Client(transport=httpx.MockTransport(self)))


HANDLE = {"request_id": "r1", "status_url": "https://q/s", "response_url": "https://q/r"}


def test_fal_submit_is_retried_after_a_connect_failure(monkeypatch):
    """Control for the race below: nothing was delivered, so one retry is safe and expected."""
    slept: list[float] = []
    monkeypatch.setattr(image3d.time, "sleep", slept.append)
    wire = _Wire(httpx.ConnectError, (200, HANDLE))
    assert wire.fal().submit(b"img", "fal-ai/trellis", "fk") == HANDLE
    assert ([r.method for r in wire.sent], slept) == (["POST", "POST"], [2.0])


def test_fal_submit_is_not_resent_after_the_request_was_delivered(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(image3d.time, "sleep", slept.append)
    # The body was sent and the response lost: the queue may already hold this job.
    wire = _Wire(httpx.ReadTimeout, (200, {**HANDLE, "request_id": "r2"}))
    try:
        result = wire.fal().submit(b"img", "fal-ai/trellis", "fk")
    except (httpx.TransportError, image3d.Image3DError):
        result = "raised"
    assert ([r.method for r in wire.sent], slept, result) == (["POST"], [], "raised")
