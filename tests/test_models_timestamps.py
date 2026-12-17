"""`models._utcnow`, the default behind every created/updated/computed column, must produce the
value the column stores: a NAIVE datetime holding UTC.

Every timestamp column is a plain `DateTime` (no timezone), and every reader treats a naive value
as UTC (`service._relative_time` says so in its docstring). `_utcnow` returned an AWARE value, so:

- a row written in this session carried an aware timestamp while the same row read back carried
  a naive one, and Python refuses to order the two: `generator_trend_series` (the leaderboard's
  sparkline) raised TypeError on a session holding one freshly written vote beside stored ones;
- on Postgres, psycopg sends an aware value as `timestamptz`, and the server casts it into the
  `timestamp` column in the SESSION's TimeZone, so on a server not set to UTC every default
  timestamp was stored as local wall time and read back hours off.

The Postgres half is pinned here by the value the ORM binds, which is exactly what psycopg
receives; it was also reproduced on a live Postgres 16 with TimeZone=America/New_York.
"""

from __future__ import annotations

import datetime as dt
import time

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from app import config, models, service
from app.models import Base, Comparison, Criterion, Generator, Rating, User, Vote
from tests._service_db import T0, cat, close_db, crit, gen, new_db, out, task, vote


def _utc_now_naive() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


@pytest.fixture
def engine(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'ts.db'}")
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture(params=["UTC", "America/New_York", "Asia/Kolkata"])
def local_tz(request, monkeypatch):
    """Run under a process timezone that is not UTC too, so a local-time `now()` cannot pass."""
    monkeypatch.setenv("TZ", request.param)
    time.tzset()
    yield request.param
    monkeypatch.undo()
    time.tzset()


def test_utcnow_is_naive_utc(local_tz):
    before = _utc_now_naive()
    value = models._utcnow()
    after = _utc_now_naive()
    assert value.tzinfo is None
    assert before <= value <= after


def test_a_default_timestamp_reads_back_as_it_was_written(engine):
    with Session(engine, expire_on_commit=False) as s:
        u = User(hf_id="u1")
        s.add(u)
        s.commit()
        written, uid = u.created, u.id
    with Session(engine) as s:
        reloaded = s.get(User, uid).created
    assert written.tzinfo is None
    assert written == reloaded


def test_an_explicit_naive_timestamp_round_trips_unchanged(engine):
    """Positive control: a caller-supplied naive UTC value is stored and read back as given."""
    when = dt.datetime(2026, 3, 4, 5, 6, 7, 891011)
    with Session(engine) as s:
        u = User(hf_id="u2", created=when)
        s.add(u)
        s.commit()
        uid = u.id
    with Session(engine) as s:
        assert s.get(User, uid).created == when


def test_the_value_bound_for_a_default_is_naive(engine):
    """What the driver receives. An aware value here is what Postgres re-reads in its own
    session TimeZone; a naive one is stored as given on every dialect."""
    bound: list[dict] = []

    @event.listens_for(engine, "before_cursor_execute")
    def _capture(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        if statement.lstrip().upper().startswith("INSERT INTO USER"):
            bound.extend(context.compiled_parameters)

    with Session(engine) as s:
        s.add(User(hf_id="u3"))
        s.commit()
    assert len(bound) == 1
    assert isinstance(bound[0]["created"], dt.datetime)
    assert bound[0]["created"].tzinfo is None


def test_onupdate_timestamp_is_naive_and_moves_forward(engine):
    with Session(engine, expire_on_commit=False) as s:
        g, c = Generator(slug="g", name="G"), Criterion(slug="overall", name="Overall")
        s.add_all([g, c])
        s.flush()
        r = Rating(generator_id=g.id, criterion_id=c.id, updated=dt.datetime(2020, 1, 1))
        s.add(r)
        s.commit()
        before = _utc_now_naive()
        r.elo = 1234.0
        s.commit()
        assert r.updated.tzinfo is None
        assert r.updated >= before


@pytest.fixture
def trend_db(monkeypatch):
    monkeypatch.setattr(config, "TRUST_THRESHOLD", 0.5)
    monkeypatch.setattr(config, "EXCLUDED_COHORTS", frozenset())
    monkeypatch.setattr(service, "mode_a_excluded_generator_ids", lambda d: set())
    s = new_db()
    yield s
    close_db(s)


def _two_generators(db):
    t = task(db, cat(db, "plants"))
    ga, gb = gen(db, "ga"), gen(db, "gb")
    return ga, gb, out(db, t, ga), out(db, t, gb), crit(db)


def test_trend_series_reads_a_vote_written_in_the_same_session(trend_db):
    """The crash: stored votes carry naive timestamps, a vote just written with the default
    carried an aware one, and `min()` over the two raised TypeError."""
    db = trend_db
    ga, gb, oa, ob, c = _two_generators(db)
    for i in range(3):
        vote(db, oa, ob, c, "a", created=T0 + dt.timedelta(hours=i))
    db.commit()
    db.expire_all()  # the stored votes now read back as the database holds them
    comp = Comparison(
        task_id=oa.task_id, output_a_id=oa.id, output_b_id=ob.id, criterion_id=c.id, session_id="s1"
    )
    db.add(comp)
    db.flush()
    # No `created`: the column default stamps it, as every real vote write does. Held, as the
    # writer holds it: the session keeps only weak references, so a dropped object is reloaded.
    fresh = Vote(comparison_id=comp.id, winner="b", session_id="s1")
    db.add(fresh)
    db.flush()

    series = service.generator_trend_series(db, c.id, n_buckets=2)
    assert fresh.created.tzinfo is None
    # Three wins for A near T0, then B's win now: A leads the first bucket, B the last.
    assert series == {ga.id: [1.0, 0.0], gb.id: [0.0, 1.0]}


def test_trend_series_over_stored_votes_only(trend_db):
    """Positive control: votes that all came from the database are ordered as before."""
    db = trend_db
    ga, gb, oa, ob, c = _two_generators(db)
    for i, w in enumerate("aaab"):
        vote(db, oa, ob, c, w, created=T0 + dt.timedelta(hours=i))
    db.commit()
    db.expire_all()
    assert service.generator_trend_series(db, c.id, n_buckets=2) == {
        ga.id: [1.0, 0.5],
        gb.id: [0.0, 0.5],
    }
