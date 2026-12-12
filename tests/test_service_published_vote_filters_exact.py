"""Exact values for `service._published_vote_filters`, the predicates every published number obeys.

It was reached only through boards on a shared database, so the trust gate's threshold and its
`>=`, the NULL arm that keeps sessionless votes, the cohort exclusion and its NULL arm, and
where the criterion filter goes could change unseen. One test compares every predicate as the
SQL it compiles to; one runs them over votes built to sit on each edge.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import sqlite

from app import config, service
from app.models import Comparison, Vote, VoterSession
from tests._service_db import cat, close_db, crit, gen, new_db, out, task, vote, voter


def _sql(filters):
    return [
        str(f.compile(dialect=sqlite.dialect(), compile_kwargs={"literal_binds": True}))
        for f in filters
    ]


def test_every_predicate_with_a_criterion_and_cohorts(monkeypatch):
    monkeypatch.setattr(config, "TRUST_THRESHOLD", 0.25)
    monkeypatch.setattr(config, "EXCLUDED_COHORTS", frozenset({"internal"}))
    assert _sql(service._published_vote_filters(3)) == [
        "comparison.criterion_id = 3",
        "comparison.is_gold IS 0",
        "voter_session.trust IS NULL OR voter_session.trust >= 0.25",
        "voter_session.cohort IS NULL OR (voter_session.cohort NOT IN ('internal'))",
    ]


def test_no_criterion_and_no_cohorts(monkeypatch):
    monkeypatch.setattr(config, "TRUST_THRESHOLD", 0.5)
    monkeypatch.setattr(config, "EXCLUDED_COHORTS", frozenset())
    assert _sql(service._published_vote_filters()) == [
        "comparison.is_gold IS 0",
        "voter_session.trust IS NULL OR voter_session.trust >= 0.5",
    ]
    assert _sql(service._published_vote_filters(None)) == _sql(service._published_vote_filters())


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_the_votes_they_admit(db, monkeypatch):
    monkeypatch.setattr(config, "TRUST_THRESHOLD", 0.5)
    monkeypatch.setattr(config, "EXCLUDED_COHORTS", frozenset({"internal", "staff"}))
    t = task(db, cat(db, "plants"))
    a, b = out(db, t, gen(db, "ga")), out(db, t, gen(db, "gb"))
    c, other = crit(db, "overall"), crit(db, "shape")
    voter(db, "at-threshold", trust=0.5)
    voter(db, "below", trust=0.49)
    voter(db, "internal", cohort="internal")
    voter(db, "staff", cohort="staff")
    voter(db, "public", cohort="public")
    admitted = {
        "no-session": vote(db, a, b, c, "a", session="no-session"),
        "at-threshold": vote(db, a, b, c, "a", session="at-threshold"),
        "public": vote(db, a, b, c, "a", session="public"),
    }
    vote(db, a, b, c, "a", session="below")
    vote(db, a, b, c, "a", session="internal")
    vote(db, a, b, c, "a", session="staff")
    vote(db, a, b, c, "a", session="gold", is_gold=True)
    other_crit = vote(db, a, b, other, "a", session="other-crit")

    def ids(criterion_id):
        stmt = (
            select(Vote.id)
            .join(Comparison, Vote.comparison_id == Comparison.id)
            .outerjoin(VoterSession, VoterSession.session_id == Vote.session_id)
            .where(*service._published_vote_filters(criterion_id))
        )
        return set(db.execute(stmt).scalars())

    assert ids(c.id) == {v.id for v in admitted.values()}
    assert ids(None) == {v.id for v in admitted.values()} | {other_crit.id}
