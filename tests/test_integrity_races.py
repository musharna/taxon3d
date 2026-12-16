"""Regressions from the 2026-12-15 review of app/integrity.py.

Every test here failed on the code before the fix:

  * the in-memory limiter's periodic sweep iterated the bucket map while other request threads
    inserted into it, so a vote could 500 with "dictionary changed size during iteration";
  * the per-session vote key was the raw session cookie, which the client chooses, so a session
    named `ip:<addr>` spent that address's per-IP budget;
  * the Redis limiter took `int(VOTE_RATE_WINDOW)` as its slot width, so a sub-second window
    divided by zero on every request;
  * the captcha cache checked membership and then moved the key, and an eviction in between
    raised KeyError;
  * get_or_create_session read, then inserted: a session row created by a concurrent request in
    between made the insert fail with IntegrityError, taking the caller's vote with it.

The threaded tests shrink the interpreter's switch interval so the interleaving the old code lost
to happens within a few thousand calls; after the fix they pass deterministically, because the
shared state is only touched under a lock.
"""

from __future__ import annotations

import sys
import threading
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app import config, integrity
from app.database import SessionLocal
from app.models import VoterSession


@contextmanager
def _fast_thread_switching():
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        yield
    finally:
        sys.setswitchinterval(old)


def _run_threads(target, n: int) -> list[str]:
    errors: list[str] = []

    def wrapped(i: int) -> None:
        try:
            target(i, errors)
        except Exception as e:  # noqa: BLE001 - the test asserts on what was raised
            errors.append(repr(e))

    threads = [threading.Thread(target=wrapped, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


# --- in-memory limiter ------------------------------------------------------------------------


def test_the_sweep_does_not_crash_a_concurrent_request(monkeypatch):
    monkeypatch.setattr(config, "VOTE_RATE_LIMIT", 60)
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 60.0)
    lim = integrity.InMemoryRateLimiter()
    lim.SWEEP_EVERY = 1  # sweep on every call so the race is reachable in a short test

    def hammer(n: int, errors: list[str]) -> None:
        for i in range(1000):
            if errors:
                return
            lim.allow(f"t{n}-{i}")  # a fresh key per call: every call inserts into the map

    with _fast_thread_switching():
        errors = _run_threads(hammer, 8)
    assert errors == []


def test_concurrent_requests_never_exceed_the_limit(monkeypatch):
    """Positive control for the lock: the cap is exact under contention, not approximately."""
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 60.0)
    lim = integrity.InMemoryRateLimiter()
    granted: list[int] = []
    barrier = threading.Barrier(16)

    def burst(_n: int, _errors: list[str]) -> None:
        barrier.wait()
        for _ in range(50):
            if lim.allow("shared", limit=100):
                granted.append(1)

    with _fast_thread_switching():
        errors = _run_threads(burst, 16)
    assert errors == []
    assert len(granted) == 100


# --- key namespaces ---------------------------------------------------------------------------


@pytest.fixture
def small_limits(monkeypatch):
    # The vote budget is at least as large as every other bucket's cap (the ballot cap is twice
    # the IP cap), so a session that spends all of it would fill any bucket it collided with.
    monkeypatch.setattr(config, "VOTE_RATE_LIMIT", 6)
    monkeypatch.setattr(config, "IP_VOTE_RATE_LIMIT", 3)
    monkeypatch.setattr(config, "SUBMIT_RATE_LIMIT", 3)
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 60.0)
    integrity._limiter.cache_clear()
    integrity.reset_rate_limits()
    yield
    integrity.reset_rate_limits()


@pytest.mark.parametrize(
    "session_id, victim_check",
    [
        ("ip:203.0.113.9", lambda: integrity.check_ip_rate_limit("203.0.113.9")),
        ("next:ip:203.0.113.9", lambda: integrity.check_next_rate_limit("203.0.113.9")),
        ("submit:ip:203.0.113.9", lambda: integrity.check_submit_rate_limit("s", "203.0.113.9")),
    ],
)
def test_a_session_cookie_cannot_spend_another_namespace(small_limits, session_id, victim_check):
    """The session id is the client's cookie, verbatim. Used raw as a limiter key it could name
    any other namespace's bucket and exhaust an IP it does not own."""
    for _ in range(config.VOTE_RATE_LIMIT):
        assert integrity.check_rate_limit(session_id) is True
    assert victim_check() is True


def test_the_session_vote_budget_still_applies(small_limits):
    """Positive control: namespacing the key must not detach the session from its own budget."""
    sid = f"s-{uuid.uuid4().hex}"
    n = config.VOTE_RATE_LIMIT
    assert [integrity.check_rate_limit(sid) for _ in range(n + 1)] == [True] * n + [False]
    assert integrity.check_rate_limit(f"s-{uuid.uuid4().hex}") is True  # sessions independent


# --- Redis limiter ----------------------------------------------------------------------------


class _FakeRedis:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.ttls: dict[str, int] = {}

    def incr(self, key: str) -> int:
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    def expire(self, key: str, seconds: int) -> None:
        self.ttls[key] = seconds


def _redis_limiter() -> tuple[integrity.RedisRateLimiter, _FakeRedis]:
    lim = integrity.RedisRateLimiter.__new__(integrity.RedisRateLimiter)  # skip redis import
    fake = _FakeRedis()
    lim._redis = fake
    return lim, fake


@pytest.mark.parametrize("window", [0.5, 0.0, -3.0])
def test_redis_limiter_survives_a_sub_second_window(monkeypatch, window):
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", window)
    lim, fake = _redis_limiter()
    assert lim.allow("k", limit=1) is True
    assert all(ttl >= 1 for ttl in fake.ttls.values())  # EXPIRE 0 would delete the counter


def test_redis_limiter_counts_and_expires_per_slot(monkeypatch):
    """Positive control on a normal window: first INCR sets the TTL, the limit is inclusive."""
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 60.0)
    lim, fake = _redis_limiter()
    assert [lim.allow("k", limit=2) for _ in range(3)] == [True, True, False]
    assert list(fake.ttls.values()) == [60]
    assert all(k.startswith("bio3d:rl:k:") for k in fake.counts)


# --- captcha cache ----------------------------------------------------------------------------


def test_a_cache_eviction_cannot_crash_a_verified_session(monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", True)
    monkeypatch.setattr(integrity, "_CAPTCHA_VERIFIED_MAX", 1)  # every new entry evicts
    integrity.reset_captcha_sessions()

    class _Db:  # the row says verified, so a cache miss re-caches instead of challenging
        def get(self, _model, _sid):
            return SimpleNamespace(captcha_verified=True)

    def worker(n: int, errors: list[str]) -> None:
        for i in range(100_000):
            if errors:
                return
            if n == 0:
                assert integrity.captcha_ok_for_session(_Db(), "voter", None) is True
            else:
                integrity._remember(f"other-{n}-{i}")

    try:
        with _fast_thread_switching():
            errors = _run_threads(worker, 2)
    finally:
        integrity.reset_captcha_sessions()
    assert errors == []
    assert len(integrity._CAPTCHA_VERIFIED) <= 1


# --- session rows -----------------------------------------------------------------------------


def test_a_session_row_created_concurrently_is_reused_not_a_crash():
    """Request B reads no row; request A inserts and commits that session's row; B inserts.
    B must get A's row back, and keep every other write it had pending.

    B's other write is pending, not flushed: on SQLite a flushed write would hold the database
    lock and serialize A behind B, so the interleaving below could not happen there (it can on
    Postgres, where the row lock is per row)."""
    sid = f"race-{uuid.uuid4().hex[:12]}"
    bystander = f"race-{uuid.uuid4().hex[:12]}"
    a, b = SessionLocal(), SessionLocal()
    try:
        b.add(VoterSession(session_id=bystander))  # B's own pending work

        real_get = b.get

        def get_then_a_commits(*args, **kwargs):
            row = real_get(*args, **kwargs)
            if row is None and args[1] == sid:
                integrity.get_or_create_session(a, sid).n_votes = 7
                a.commit()
            return row

        b.get = get_then_a_commits
        vs = integrity.get_or_create_session(b, sid)
        b.get = real_get

        assert vs.session_id == sid
        assert vs.n_votes == 7  # A's row, not a second one
        vs.n_votes += 1
        b.commit()

        with SessionLocal() as check:
            rows = check.execute(
                select(VoterSession).where(VoterSession.session_id.in_([sid, bystander]))
            ).scalars()
            assert {r.session_id: r.n_votes for r in rows} == {sid: 8, bystander: 0}
    finally:
        a.close()
        b.close()


def test_get_or_create_session_creates_then_reuses(db_session):
    """Positive control on the uncontended path."""
    sid = f"s-{uuid.uuid4().hex[:12]}"
    first = integrity.get_or_create_session(db_session, sid)
    assert (first.n_votes, first.gold_seen, first.trust) == (0, 0, 1.0)
    assert integrity.get_or_create_session(db_session, sid) is first


def test_an_insert_failure_that_is_not_the_race_still_raises(db_session, monkeypatch):
    """The savepoint recovers only when the row now exists. Any other integrity failure must
    reach the caller unchanged, not come back as a missing row."""
    from sqlalchemy.exc import IntegrityError

    def failing_savepoint():
        raise IntegrityError("INSERT INTO voter_session", {}, Exception("CHECK constraint"))

    monkeypatch.setattr(db_session, "begin_nested", failing_savepoint)
    with pytest.raises(IntegrityError):
        integrity.get_or_create_session(db_session, f"s-{uuid.uuid4().hex[:12]}")
