"""Exact values for `service.generator_trend_series`, the leaderboard's per-generator sparkline.

It was reached only through the leaderboard page on a shared database, read for a list's
length, so the bucket arithmetic (the window from the first to the last vote, the last bucket
holding the newest vote), the tie's half win, the carry-forward and the leading `None`s, the
under-4-games blank, the rounding, `n_buckets` and its default, and every vote the scan must
skip could change unseen. Each test compares the whole {generator: series} map. Every skipped
vote is placed outside the window the kept ones span, so letting one through moves buckets.
"""

from __future__ import annotations

import datetime as dt

import pytest
from sqlalchemy import text

from app import config, service
from tests._service_db import T0, cat, close_db, crit, fk_off, gen, new_db, out, task, vote, voter


def h(n):
    return T0 + dt.timedelta(hours=n)


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(config, "TRUST_THRESHOLD", 0.5)
    monkeypatch.setattr(config, "EXCLUDED_COHORTS", frozenset())
    monkeypatch.setattr(service, "mode_a_excluded_generator_ids", lambda d: set())
    s = new_db()
    yield s
    close_db(s)


def test_buckets_ties_carry_forward_and_sparse_generators(db, monkeypatch):
    t = task(db, cat(db, "plants"))
    names = "ABCDEFG"
    g = {n: gen(db, n.lower()) for n in names}
    o = {n: out(db, t, g[n]) for n in names}
    c = crit(db)
    # Window 0h..8h in 4 buckets: [0,2) [2,4) [4,6) [6,8].
    vote(db, o["A"], o["B"], c, "bad", created=h(-50))  # first, and outside: skipped
    vote(db, o["A"], o["B"], c, "a", created=h(0))
    vote(db, o["A"], o["B"], c, "tie", created=h(1))
    vote(db, o["B"], o["A"], c, "a", created=h(5))
    vote(db, o["A"], o["C"], c, "b", created=h(8))
    vote(db, o["C"], o["B"], c, "tie", created=h(8))
    vote(db, o["D"], o["E"], c, "a", created=h(4))
    vote(db, o["E"], o["D"], c, "b", created=h(5.9))
    vote(db, o["D"], o["E"], c, "a", created=h(6))
    vote(db, o["E"], o["D"], c, "tie", created=h(7.9))
    vote(db, o["F"], o["G"], c, "a", created=h(0.5))
    vote(db, o["G"], o["F"], c, "a", created=h(1.5))
    vote(db, o["G"], o["F"], c, "a", created=h(1.99))
    vote(db, o["F"], o["G"], c, "a", created=h(2))
    ids = {n: g[n].id for n in names}
    assert service.generator_trend_series(db, c.id, n_buckets=4) == {
        ids["A"]: [0.75, 0.75, 0.0, 0.0],
        ids["B"]: [0.25, 0.25, 1.0, 0.5],
        ids["C"]: [],
        ids["D"]: [None, None, 1.0, 0.75],
        ids["E"]: [None, None, 0.0, 0.25],
        ids["F"]: [0.333, 1.0, 1.0, 1.0],
        ids["G"]: [0.667, 0.0, 0.0, 0.0],
    }


def test_eight_buckets_by_default(db):
    t = task(db, cat(db, "plants"))
    ga, gb = gen(db, "ga"), gen(db, "gb")
    oa, ob = out(db, t, ga), out(db, t, gb)
    c = crit(db)
    for i, w in enumerate("aabb"):
        vote(db, oa, ob, c, w, created=h(i * 7 / 3))  # 0, 2.33, 4.67, 7 of a 7h window
    assert service.generator_trend_series(db, c.id) == {
        ga.id: [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        gb.id: [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    }


def test_votes_at_one_instant_all_fall_in_the_first_bucket(db):
    t = task(db, cat(db, "plants"))
    ga, gb = gen(db, "ga"), gen(db, "gb")
    oa, ob = out(db, t, ga), out(db, t, gb)
    c = crit(db)
    for w in "abat":
        vote(db, oa, ob, c, "tie" if w == "t" else w, created=h(3))
    assert service.generator_trend_series(db, c.id, n_buckets=3) == {
        ga.id: [0.625, 0.625, 0.625],
        gb.id: [0.375, 0.375, 0.375],
    }


def test_no_admissible_vote_is_an_empty_map_beside_one_that_counts(db):
    t = task(db, cat(db, "plants"))
    ga, gb = gen(db, "ga"), gen(db, "gb")
    oa, ob = out(db, t, ga), out(db, t, gb)
    c = crit(db)
    vote(db, oa, ob, c, "bad")
    assert service.generator_trend_series(db, c.id) == {}
    vote(db, oa, ob, c, "a")
    assert service.generator_trend_series(db, c.id) == {ga.id: [], gb.id: []}


def test_every_skipped_vote(db, monkeypatch):
    t = task(db, cat(db, "plants"))
    ga, gb, ref = gen(db, "ga"), gen(db, "gb"), gen(db, "ref")
    other = gen(db, "other", paradigm="text_native")
    oa, oa2, ob = out(db, t, ga), out(db, t, ga), out(db, t, gb)
    o_ref, o_other, gone = out(db, t, ref), out(db, t, other), out(db, t, gb)
    gone_gen = out(db, t, gen(db, "doomed"))
    c, c2 = crit(db, "overall"), crit(db, "shape")
    seen = []
    monkeypatch.setattr(
        service, "mode_a_excluded_generator_ids", lambda d: seen.append(d) or {ref.id}
    )
    voter(db, "low", trust=0.4)
    # Each skipped vote comes before the kept ones, so skipping it must not end the scan.
    vote(db, oa, ob, c, "a", created=h(-9), session="low")
    vote(db, oa, ob, c, "a", created=h(-9), is_gold=True)
    vote(db, oa, ob, c2, "a", created=h(-9))
    vote(db, oa, o_ref, c, "a", created=h(-9))
    vote(db, o_ref, ob, c, "a", created=h(-9))
    vote(db, oa, oa2, c, "a", created=h(-9))
    vote(db, oa, o_other, c, "a", created=h(-9))
    vote(db, o_other, ob, c, "a", created=h(-9))
    vote(db, gone, oa, c, "a", created=h(-9))
    vote(db, oa, gone, c, "a", created=h(-9))
    vote(db, gone_gen, oa, c, "a", created=h(-9))
    vote(db, ob, gone_gen, c, "a", created=h(-9))
    for w in "abab":
        vote(db, oa, ob, c, w, created=h(1 if w == "a" else 3))
    fk_off(db)
    db.execute(text("DELETE FROM model_output WHERE id = :i"), {"i": gone.id})
    db.execute(text("DELETE FROM generator WHERE id = :i"), {"i": gone_gen.generator_id})
    db.commit()
    assert service.generator_trend_series(db, c.id, n_buckets=2) == {
        ga.id: [1.0, 0.0],
        gb.id: [0.0, 1.0],
    }
    assert seen == [db]


def test_category_and_category_set_scopes(db):
    k1, k2, k3 = cat(db, "plants"), cat(db, "fungi"), cat(db, "animals")
    ga, gb = gen(db, "ga"), gen(db, "gb")
    c = crit(db)

    def four(k, w):
        t = task(db, k)
        oa, ob = out(db, t, ga), out(db, t, gb)
        for i in range(4):
            vote(db, oa, ob, c, w, created=h(i))

    four(k1, "a")
    four(k2, "b")
    four(k3, "tie")
    run = service.generator_trend_series
    assert run(db, c.id, k1.id, n_buckets=1) == {ga.id: [1.0], gb.id: [0.0]}
    assert run(db, c.id, category_id=k2.id, n_buckets=1) == {ga.id: [0.0], gb.id: [1.0]}
    assert run(db, c.id, category_ids={k1.id, k3.id}, n_buckets=1) == {
        ga.id: [0.75],
        gb.id: [0.25],
    }
    assert run(db, c.id, k2.id, category_ids={k3.id}, n_buckets=1) == {
        ga.id: [0.5],
        gb.id: [0.5],
    }
    assert run(db, c.id, k2.id, category_ids=set(), n_buckets=1) == {}
    assert run(db, c.id, n_buckets=1) == {ga.id: [0.5], gb.id: [0.5]}


def test_a_deleted_output_is_skipped_even_beside_an_untagged_generator(db):
    """An untagged generator's paradigm is "", so the paradigm check cannot stand in for the
    dangling-output check: a vote with one side gone must be skipped by that check itself."""
    t = task(db, cat(db, "plants"))
    ga, gb = gen(db, "ga", paradigm=""), gen(db, "gb", paradigm="")
    oa, ob, gone = out(db, t, ga), out(db, t, gb), out(db, t, gb)
    c = crit(db)
    vote(db, gone, oa, c, "a", created=h(-9))
    vote(db, oa, gone, c, "b", created=h(-9))
    for _ in range(4):
        vote(db, oa, ob, c, "a", created=h(0))
    fk_off(db)
    db.execute(text("DELETE FROM model_output WHERE id = :i"), {"i": gone.id})
    db.commit()
    assert service.generator_trend_series(db, c.id, n_buckets=1) == {ga.id: [1.0], gb.id: [0.0]}


def test_a_vote_against_a_deleted_generator_is_skipped_as_the_fit_skips_it(db):
    """Regression: a generator row that is gone was read as paradigm "", the value an untagged
    generator has, so a vote between an untagged generator and an output whose generator was
    deleted reached the sparkline (and gave the missing generator a series of its own) while
    `_scope_rows` skipped it for the fit drawn beside it. Positive control: the votes between
    the two live generators are counted, and the fit and the trend see the same ones."""
    t = task(db, cat(db, "plants"))
    ga, gb = gen(db, "ga", paradigm=""), gen(db, "gb", paradigm="")
    oa, ob = out(db, t, ga), out(db, t, gb)
    doomed = out(db, t, gen(db, "doomed", paradigm=""))
    c = crit(db)
    for _ in range(4):
        vote(db, oa, ob, c, "a", created=h(0))
    for _ in range(4):
        vote(db, oa, doomed, c, "b", created=h(0))
        vote(db, doomed, ob, c, "b", created=h(0))
    fk_off(db)
    db.execute(text("DELETE FROM generator WHERE id = :i"), {"i": doomed.generator_id})
    db.commit()
    assert service.generator_trend_series(db, c.id, n_buckets=1) == {ga.id: [1.0], gb.id: [0.0]}
    assert {(a, b) for a, b, _w, _k in service._scope_rows(db, c.id)} == {(ga.id, gb.id)}


def test_a_null_paradigm_is_a_live_generator_not_a_deleted_one(db):
    """Regression: the deleted-generator skip read a NULL paradigm as "deleted", but
    `app.database._ensure_columns` re-adds a missing `generator.paradigm` without NOT NULL, so a
    healed database can hold live generators whose paradigm is NULL. The fit counts their votes
    (`same_paradigm(None, None)`); the trend must count the same ones."""
    from app.database import _ensure_columns

    db.commit()
    db.execute(text("DROP INDEX ix_generator_paradigm"))
    db.execute(text("ALTER TABLE generator DROP COLUMN paradigm"))
    db.commit()
    _ensure_columns(db.get_bind())
    t = task(db, cat(db, "plants"))
    ga, gb = gen(db, "ga"), gen(db, "gb")
    oa, ob = out(db, t, ga), out(db, t, gb)
    c = crit(db)
    for _ in range(4):
        vote(db, oa, ob, c, "a", created=h(0))
    db.execute(text("UPDATE generator SET paradigm = NULL"))
    db.commit()
    assert {(a, b) for a, b, _w, _k in service._scope_rows(db, c.id)} == {(ga.id, gb.id)}
    assert service.generator_trend_series(db, c.id, n_buckets=1) == {ga.id: [1.0], gb.id: [0.0]}
