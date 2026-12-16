"""Property and table tests for app/integrity.py's invariants.

The properties are the ones the module documents: the sliding window grants exactly `limit` calls
per key per window and the periodic sweep never changes an answer; every limiter namespace is
independent of every other for any session id and IP a client can send; a gold answer is scored
only when it names a side; an unmeasured voter is certainly checked by the deadline and a rate of
zero turns checks off; trust is always the Laplace-smoothed pass rate; a captcha that is required
fails closed on any provider failure. The rest pins the paths no other test reached (the Redis
limiter, the siteverify POST, the bounded captcha cache, the seen-quad set).

Nothing here touches the network or a real Redis: the siteverify POST is given a fake `urlopen`,
the Redis limiter a fake client. Hypothesis runs derandomized with no example database, so a run
is the same run every time.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import sys
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import config, integrity
from app.database import SessionLocal
from app.models import Category, Comparison, Generator, KBallot, Task, Vote, VoterSession
from tests.factories import cascade_delete, make_outputs, overall_criterion

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=150,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


@contextmanager
def _config(**values):
    old = {k: getattr(config, k) for k in values}
    for k, v in values.items():
        setattr(config, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(config, k, v)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(integrity, "time", c)  # the module's own reference, not the stdlib's
    return c


@pytest.fixture
def in_memory_limiter():
    with _config(REDIS_URL=""):
        integrity._limiter.cache_clear()
        integrity.reset_rate_limits()
        yield
        integrity.reset_rate_limits()
        integrity._limiter.cache_clear()


# --- sliding window ---------------------------------------------------------------------------

_OPS = st.lists(
    st.tuples(st.integers(0, 3), st.integers(0, 15)),  # (key, seconds since the previous call)
    max_size=80,
)


@PROPS
@given(ops=_OPS, limit=st.integers(0, 5), sweep_every=st.sampled_from([1, 3, 256]))
def test_the_window_matches_a_reference_model(clock, ops, limit, sweep_every):
    """Whole-second steps put calls exactly on the window edge, where `< cutoff` decides."""
    window = 10.0
    with _config(VOTE_RATE_WINDOW=window):
        lim = integrity.InMemoryRateLimiter()
        lim.SWEEP_EVERY = sweep_every
        granted: dict[int, list[float]] = {}
        for key, step in ops:
            clock.now += step
            live = [t for t in granted.get(key, []) if t >= clock.now - window]
            expected = len(live) < limit
            if expected:
                live.append(clock.now)
            granted[key] = live
            assert lim.allow(f"k{key}", limit=limit) is expected
        assert len(lim._buckets) <= 4


def test_an_expired_window_admits_again(clock):
    with _config(VOTE_RATE_WINDOW=60.0, VOTE_RATE_LIMIT=2):
        lim = integrity.InMemoryRateLimiter()
        assert [lim.allow("s") for _ in range(3)] == [True, True, False]
        clock.now += 60.0  # the oldest call sits exactly on the edge: still counted
        assert lim.allow("s") is False
        clock.now += 0.5
        assert lim.allow("s") is True


_KEYS = st.text(max_size=40)  # any cookie or forwarded-for value, unicode and empty included


@PROPS
@given(sid=_KEYS, ip=_KEYS, other_sid=_KEYS)
def test_spending_one_namespace_never_touches_another(in_memory_limiter, sid, ip, other_sid):
    with _config(VOTE_RATE_LIMIT=4, IP_VOTE_RATE_LIMIT=2, SUBMIT_RATE_LIMIT=2):
        integrity.reset_rate_limits()
        for _ in range(config.VOTE_RATE_LIMIT):
            assert integrity.check_rate_limit(sid) is True
        assert integrity.check_rate_limit(sid) is False
        assert integrity.check_ip_rate_limit(ip) is True
        assert integrity.check_next_rate_limit(ip) is True
        assert integrity.check_submit_rate_limit(other_sid, ip) is True

        integrity.reset_rate_limits()
        for _ in range(config.IP_VOTE_RATE_LIMIT):
            integrity.check_ip_rate_limit(ip)
        for _ in range(config.IP_VOTE_RATE_LIMIT * 2):
            integrity.check_next_rate_limit(ip)
        for _ in range(config.SUBMIT_RATE_LIMIT):
            integrity.check_submit_rate_limit(other_sid, ip)
        assert integrity.check_rate_limit(sid) is True


def test_a_submission_spends_both_its_keys(in_memory_limiter):
    with _config(SUBMIT_RATE_LIMIT=2):
        assert integrity.check_submit_rate_limit("s1", "198.51.100.1") is True
        assert integrity.check_submit_rate_limit("s1", "198.51.100.1") is True
        # Session s1 is spent, and so is the IP: a fresh session behind it is refused too.
        assert integrity.check_submit_rate_limit("s1", "198.51.100.2") is False
        assert integrity.check_submit_rate_limit("s2", "198.51.100.1") is False
        assert integrity.check_submit_rate_limit("s2", "198.51.100.2") is True


# --- Redis limiter ----------------------------------------------------------------------------


class _FakeRedisClient:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.ttls: dict[str, int] = {}

    def incr(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    def expire(self, key, seconds):
        self.ttls[key] = seconds


@pytest.fixture
def fake_redis(monkeypatch):
    client = _FakeRedisClient()
    urls: list[str] = []

    def from_url(url):
        urls.append(url)
        return client

    module = SimpleNamespace(Redis=SimpleNamespace(from_url=from_url))
    monkeypatch.setitem(sys.modules, "redis", module)
    return client, urls


def test_redis_is_chosen_when_configured(fake_redis):
    client, urls = fake_redis
    with _config(REDIS_URL="redis://cache.invalid:6379/0"):
        integrity._limiter.cache_clear()
        try:
            lim = integrity._limiter()
            assert isinstance(lim, integrity.RedisRateLimiter)
            assert urls == ["redis://cache.invalid:6379/0"]
            integrity.reset_rate_limits()  # a no-op against Redis; must not raise
        finally:
            integrity._limiter.cache_clear()


def test_redis_slots_are_fixed_windows(fake_redis, clock):
    client, _ = fake_redis
    with _config(VOTE_RATE_WINDOW=60.0, VOTE_RATE_LIMIT=2):
        lim = integrity.RedisRateLimiter("redis://cache.invalid")
        clock.now = 600.0  # slot 10 starts here
        assert [lim.allow("s") for _ in range(3)] == [True, True, False]
        clock.now = 659.0  # same slot
        assert lim.allow("s") is False
        clock.now = 660.0  # next slot: a fresh counter
        assert lim.allow("s") is True
        assert client.counts == {"bio3d:rl:s:10": 4, "bio3d:rl:s:11": 1}
        assert client.ttls == {"bio3d:rl:s:10": 60, "bio3d:rl:s:11": 60}


# --- gold scheduling and trust ----------------------------------------------------------------


@pytest.mark.parametrize(
    "winner, expected, outcome",
    [
        ("a", "a", True),
        ("b", "b", True),
        ("a", "b", False),
        ("b", "a", False),
        ("tie", "a", None),
        ("bad", "b", None),
        ("", "a", None),
        ("A", "a", None),  # not a side this endpoint accepts: abstains, never passes
        ("a", None, False),  # a gold row missing its answer cannot be passed
    ],
)
def test_gold_outcome_table(winner, expected, outcome):
    assert integrity.gold_outcome(winner, expected) is outcome


@PROPS
@given(
    rate=st.floats(0.0, 1.0),
    deadline=st.integers(1, 40),
    since=st.integers(0, 60),
    seen=st.integers(0, 5),
    u=st.floats(0.0, 1.0, exclude_max=True),
)
def test_gold_scheduling_invariants(rate, deadline, since, seen, u):
    with _config(GOLD_RATE=rate, GOLD_DEADLINE=deadline):
        serve = integrity.should_serve_gold(since, seen, rng=lambda: u)
        if rate <= 0.0:
            assert serve is False  # off means off, deadline or not
        elif seen == 0 and since >= deadline - 1:
            assert serve is True  # certain by the last ballot of the window
        elif seen > 0:
            assert serve is (u < rate)  # measured: back to the plain rate
        elif u < rate:
            assert serve is True  # the deadline is a floor under the rate, never a ceiling
        if serve and u > 0.0:  # monotone in the draw: a lower draw serves as well
            assert integrity.should_serve_gold(since, seen, rng=lambda: u / 2) is True


@pytest.mark.parametrize("deadline", [1, 2, 8, 30])
def test_the_first_check_is_uniform_over_the_window_exactly(deadline):
    """With a negligible rate the per-ballot probability is 1/remaining, so the first check lands
    on each of the `deadline` ballots with probability exactly 1/deadline. Measured by finding
    each ballot's threshold, not by sampling."""

    def threshold(since: int) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if integrity.should_serve_gold(since, 0, rng=lambda: mid):
                lo = mid
            else:
                hi = mid
        return hi

    with _config(GOLD_RATE=1e-12, GOLD_DEADLINE=deadline):
        survive = 1.0
        for since in range(deadline):
            p = threshold(since)
            assert survive * p == pytest.approx(1.0 / deadline, abs=1e-9)
            survive *= 1.0 - p
        assert survive == pytest.approx(0.0, abs=1e-9)


@PROPS
@given(outcomes=st.lists(st.booleans(), min_size=1, max_size=30))
def test_trust_is_always_the_smoothed_pass_rate(db_session, outcomes):
    sid = f"p-{uuid.uuid4().hex[:16]}"
    for passed in outcomes:
        vs = integrity.record_gold_outcome(db_session, sid, passed)
        assert vs.gold_passed <= vs.gold_seen
        assert vs.trust == (vs.gold_passed + 1) / (vs.gold_seen + 1)
        assert 0.0 < vs.trust <= 1.0
    assert (vs.gold_seen, vs.gold_passed) == (len(outcomes), sum(outcomes))


def test_note_vote_counts_on_the_one_row(db_session):
    sid = f"n-{uuid.uuid4().hex[:16]}"
    for i in range(1, 4):
        assert integrity.note_vote(db_session, sid).n_votes == i
    assert db_session.get(VoterSession, sid).n_votes == 3


# --- captcha ----------------------------------------------------------------------------------


@pytest.fixture
def captcha_on():
    with _config(REQUIRE_CAPTCHA=True, CAPTCHA_SECRET="sek", CAPTCHA_PROVIDER="turnstile"):
        integrity.reset_captcha_sessions()
        yield
        integrity.reset_captcha_sessions()


_JSONISH = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=5),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=5), inner),
    max_leaves=6,
)


@PROPS
@given(response=_JSONISH | st.dictionaries(st.just("success"), _JSONISH, min_size=1))
def test_a_required_captcha_passes_only_on_a_dict_with_truthy_success(captcha_on, response):
    expected = isinstance(response, dict) and bool(response.get("success"))
    assert integrity.verify_captcha("tok", _post=lambda url, data: response) is expected


@pytest.mark.parametrize(
    "exc", [OSError("down"), TimeoutError(), ValueError("not json"), RuntimeError()]
)
def test_a_required_captcha_fails_closed_when_the_provider_fails(captcha_on, exc):
    def boom(url, data):
        raise exc

    assert integrity.verify_captcha("tok", _post=boom) is False


@pytest.mark.parametrize("token", [None, ""])
def test_an_absent_token_is_refused_without_a_provider_call(captcha_on, token):
    def never(url, data):
        raise AssertionError("no token must not reach the provider")

    assert integrity.verify_captcha(token, _post=never) is False


@pytest.mark.parametrize(
    "provider, host",
    [("hcaptcha", "api.hcaptcha.com"), ("turnstile", "challenges.cloudflare.com")],
)
def test_the_provider_picks_the_siteverify_endpoint(captcha_on, provider, host):
    seen = {}

    def post(url, data):
        seen.update(url=url, data=data)
        return {"success": True}

    with _config(CAPTCHA_PROVIDER=provider):
        assert integrity.verify_captcha("tok", _post=post) is True
    assert seen["url"].startswith(f"https://{host}/")
    assert seen["data"] == {"secret": "sek", "response": "tok"}


def test_post_form_sends_a_form_body_and_parses_json(monkeypatch):
    sent = {}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    def fake_urlopen(req, timeout):
        sent.update(
            url=req.full_url,
            body=req.data,
            ctype=req.get_header("Content-type"),
            timeout=timeout,
        )
        return _Resp(json.dumps({"success": True, "note": "ü"}).encode())

    monkeypatch.setattr(integrity._urlreq, "urlopen", fake_urlopen)
    out = integrity._post_form("https://x.invalid/verify", {"secret": "s&=", "response": "t ü"})
    assert out == {"success": True, "note": "ü"}
    assert sent["body"] == b"secret=s%26%3D&response=t+%C3%BC"
    assert sent["ctype"] == "application/x-www-form-urlencoded"
    assert sent["timeout"] == 10


def test_post_form_parse_failure_fails_the_captcha_closed(monkeypatch, captcha_on):
    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    monkeypatch.setattr(integrity._urlreq, "urlopen", lambda req, timeout: _Resp(b"<html>"))
    assert integrity.verify_captcha("tok") is False  # the real _post_form, with a bad body


def test_a_rejected_token_leaves_an_existing_row_unverified(captcha_on, db_session):
    sid = f"c-{uuid.uuid4().hex[:16]}"
    integrity.get_or_create_session(db_session, sid)
    assert integrity.captcha_ok_for_session(db_session, sid, "t", _post=lambda u, d: {}) is False
    assert db_session.get(VoterSession, sid).captcha_verified is False
    ok = integrity.captcha_ok_for_session(db_session, sid, "t", _post=lambda u, d: {"success": 1})
    assert ok is True
    assert db_session.get(VoterSession, sid).captcha_verified is True


def test_the_captcha_cache_is_bounded_and_least_recent_goes_first(captcha_on, monkeypatch):
    monkeypatch.setattr(integrity, "_CAPTCHA_VERIFIED_MAX", 3)
    for sid in ("a", "b", "c"):
        integrity._remember(sid)
    assert integrity._cached_as_verified("a") is True  # touching "a" makes "b" the oldest
    integrity._remember("d")
    assert list(integrity._CAPTCHA_VERIFIED) == ["c", "a", "d"]


def test_captcha_is_a_no_op_when_not_required():
    with _config(REQUIRE_CAPTCHA=False):
        assert integrity.captcha_ok_for_session(None, "any", None) is True


# --- matchmaking exclusion sets ---------------------------------------------------------------


@pytest.fixture(scope="module")
def four_outputs():
    """Four committed outputs on one fresh task, removed with everything that references them
    afterwards: later suites count every task and output in the shared database."""
    with SessionLocal() as db:
        outs = make_outputs(db, 4)
        crit = overall_criterion(db)
        task = db.get(Task, outs[0].task_id)
        category_id, generator_id = task.category_id, outs[0].generator_id
        yield [o.id for o in outs], task.id, crit.id
        cascade_delete(db, Category, Category.id == category_id)
        cascade_delete(db, Generator, Generator.id == generator_id)


def test_seen_quads_are_order_free_and_scoped(four_outputs):
    ids, task_id, crit_id = four_outputs
    sid = f"q-{uuid.uuid4().hex[:16]}"
    with SessionLocal() as db:
        db.add_all(
            [
                KBallot(
                    task_id=task_id,
                    criterion_id=crit_id,
                    session_id=sid,
                    output_ids_json=json.dumps(ids),
                ),
                KBallot(
                    task_id=task_id,
                    criterion_id=crit_id,
                    session_id=sid,
                    output_ids_json=json.dumps(list(reversed(ids))),
                ),
                KBallot(
                    task_id=task_id,
                    criterion_id=crit_id,
                    session_id="someone-else",
                    output_ids_json=json.dumps(ids[:3] + [ids[0]]),
                ),
            ]
        )
        db.commit()
        assert integrity.seen_quads_for(db, sid, crit_id) == {frozenset(ids)}
        assert integrity.seen_quads_for(db, sid, crit_id + 10_000) == set()
        assert integrity.seen_quads_for(db, f"none-{sid}", crit_id) == set()


def test_a_voted_pair_is_excluded_in_either_order_and_only_when_decided(four_outputs):
    (a, b, c, d), task_id, crit_id = four_outputs
    sid = f"v-{uuid.uuid4().hex[:16]}"
    with SessionLocal() as db:
        voted = Comparison(
            task_id=task_id, output_a_id=a, output_b_id=b, criterion_id=crit_id, session_id=sid
        )
        served = Comparison(
            task_id=task_id, output_a_id=c, output_b_id=d, criterion_id=crit_id, session_id=sid
        )
        gold = Comparison(
            task_id=task_id,
            output_a_id=a,
            output_b_id=c,
            criterion_id=crit_id,
            session_id=sid,
            is_gold=True,
            gold_expected="a",
        )
        db.add_all([voted, served, gold])
        db.flush()
        db.add_all(
            [
                Vote(comparison_id=voted.id, winner="bad", session_id=sid),
                Vote(comparison_id=gold.id, winner="a", session_id=sid),
            ]
        )
        db.commit()
        assert integrity.voted_pairs_for(db, sid, crit_id) == {frozenset((a, b))}
        for x, y, expected in [(a, b, True), (b, a, True), (c, d, False), (a, c, False)]:
            assert integrity.already_voted_pair(db, sid, x, y, crit_id) is expected
        assert integrity.already_voted_pair(db, "other", a, b, crit_id) is False


def test_ballots_since_last_gold_counts_each_ballot_once(four_outputs):
    (a, b, c, d), task_id, crit_id = four_outputs
    sid = f"g-{uuid.uuid4().hex[:16]}"
    t0 = dt.datetime(2026, 1, 1)

    def comp(minute, *, gold=False, ballot=None, pair=(a, b)):
        return Comparison(
            task_id=task_id,
            output_a_id=pair[0],
            output_b_id=pair[1],
            criterion_id=crit_id,
            session_id=sid,
            is_gold=gold,
            ballot_id=ballot,
            created=t0 + dt.timedelta(minutes=minute),
        )

    with SessionLocal() as db:
        assert integrity.ballots_since_last_gold(db, sid) == 0
        db.add_all([comp(1), comp(2)])
        db.commit()
        assert integrity.ballots_since_last_gold(db, sid) == 2  # never checked: all of them

        db.add(comp(3, gold=True))
        db.commit()
        assert integrity.ballots_since_last_gold(db, sid) == 0

        kb = KBallot(
            task_id=task_id,
            criterion_id=crit_id,
            session_id=sid,
            output_ids_json=json.dumps([a, b, c, d]),
            created=t0 + dt.timedelta(minutes=4),
        )
        db.add(kb)
        db.flush()
        # A resolved 4-up ballot: three relations, one ballot.
        db.add_all([comp(5, ballot=kb.id, pair=(a, x)) for x in (b, c, d)])
        db.add(comp(6))
        db.commit()
        assert integrity.ballots_since_last_gold(db, sid) == 2
