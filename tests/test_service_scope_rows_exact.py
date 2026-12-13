"""Exact values for `service._scope_rows`, the one scan behind every human board and head-to-head.

It was reached only through boards on a shared database, read for a rank or a count, so the
row it builds (which generator is a, which b, the winner), each skip (bad, dangling output,
dangling generator, reference generator, self-match, cross-paradigm), the scope filters
(criterion, verified, a category, a category set, an empty set), the vote-id order and both
bootstrap keys could change unseen. Each test compares the whole list of rows.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from app import config, service
from app.models import KBallot, User
from tests._service_db import (
    cat,
    close_db,
    crit,
    fk_off,
    gen,
    new_db,
    out,
    task,
    vote,
    voter,
)


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(config, "BT_CLUSTER_LEVEL", "ballot")
    monkeypatch.setattr(config, "TRUST_THRESHOLD", 0.5)
    monkeypatch.setattr(config, "EXCLUDED_COHORTS", frozenset())
    monkeypatch.setattr(service, "mode_a_excluded_generator_ids", lambda db: set())
    s = new_db()
    yield s
    close_db(s)


def _ballot(db, t, c):
    b = KBallot(task_id=t.id, criterion_id=c.id, session_id="s")
    db.add(b)
    db.flush()
    return b


def test_one_row_per_admissible_vote_in_vote_order_with_ballot_keys(db):
    k = cat(db, "plants")
    t = task(db, k)
    g1, g2, g3 = gen(db, "g1"), gen(db, "g2"), gen(db, "g3")
    o1, o2, o3 = out(db, t, g1), out(db, t, g2), out(db, t, g3)
    c = crit(db, "overall")
    b = _ballot(db, t, c)
    v1 = vote(db, o2, o1, c, "a")
    v2 = vote(db, o1, o3, c, "b", ballot_id=b.id)
    v3 = vote(db, o3, o2, c, "tie")
    vote(db, o1, o2, c, "bad")
    assert service._scope_rows(db, c.id) == [
        (g2.id, g1.id, "a", -v1.comparison_id),
        (g1.id, g3.id, "b", b.id),
        (g3.id, g2.id, "tie", -v3.comparison_id),
    ]
    assert v2.comparison_id != b.id


def test_voter_keys_are_assigned_first_seen(db, monkeypatch):
    monkeypatch.setattr(config, "BT_CLUSTER_LEVEL", "voter")
    t = task(db, cat(db, "plants"))
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    o1, o2 = out(db, t, g1), out(db, t, g2)
    c = crit(db)
    vote(db, o1, o2, c, "a", session="zed")
    vote(db, o1, o2, c, "b", session="amy")
    vote(db, o2, o1, c, "a", session="zed")
    vote(db, o2, o1, c, "tie", session="bob")
    assert service._scope_rows(db, c.id) == [
        (g1.id, g2.id, "a", 0),
        (g1.id, g2.id, "b", 1),
        (g2.id, g1.id, "a", 0),
        (g2.id, g1.id, "tie", 2),
    ]


def test_an_unknown_cluster_level_is_refused_by_name_beside_a_valid_one(db, monkeypatch):
    t = task(db, cat(db, "plants"))
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    o1, o2 = out(db, t, g1), out(db, t, g2)
    c = crit(db)
    v = vote(db, o1, o2, c, "a")
    monkeypatch.setattr(config, "BT_CLUSTER_LEVEL", "session")
    with pytest.raises(ValueError) as e:
        service._scope_rows(db, c.id)
    assert str(e.value) == (
        "BIO3D_BT_CLUSTER_LEVEL must be one of ['ballot', 'voter'], got 'session'"
    )
    monkeypatch.setattr(config, "BT_CLUSTER_LEVEL", "ballot")
    assert service._scope_rows(db, c.id) == [(g1.id, g2.id, "a", -v.comparison_id)]


def test_each_skip(db, monkeypatch):
    t = task(db, cat(db, "plants"))
    g1, g2, ref = gen(db, "g1"), gen(db, "g2"), gen(db, "ref")
    other_par = gen(db, "g4", paradigm="text_native")
    o1, o1b, o2 = out(db, t, g1), out(db, t, g1), out(db, t, g2)
    o_ref, o_other = out(db, t, ref), out(db, t, other_par)
    gone_out, gone_gen_out = out(db, t, g2), out(db, t, gen(db, "doomed"))
    c = crit(db)
    monkeypatch.setattr(service, "mode_a_excluded_generator_ids", lambda db: {ref.id})
    keep = vote(db, o1, o2, c, "a")
    vote(db, o1, o_ref, c, "a")  # reference scan as b
    vote(db, o_ref, o2, c, "b")  # reference scan as a
    vote(db, o1, o1b, c, "a")  # same generator
    vote(db, o1, o_other, c, "a")  # cross paradigm
    vote(db, o_other, o1, c, "b")  # cross paradigm, other side
    vote(db, gone_out, o1, c, "a")  # output deleted (a)
    vote(db, o2, gone_out, c, "b")  # output deleted (b)
    vote(db, gone_gen_out, o2, c, "a")  # generator deleted (a)
    vote(db, o1, gone_gen_out, c, "a")  # generator deleted (b)
    keep2 = vote(db, o2, o1, c, "tie")
    fk_off(db)
    db.execute(text("DELETE FROM model_output WHERE id = :i"), {"i": gone_out.id})
    db.execute(text("DELETE FROM generator WHERE id = :i"), {"i": gone_gen_out.generator_id})
    db.commit()
    assert service._scope_rows(db, c.id) == [
        (g1.id, g2.id, "a", -keep.comparison_id),
        (g2.id, g1.id, "tie", -keep2.comparison_id),
    ]


def test_criterion_and_published_filters_apply(db):
    t = task(db, cat(db, "plants"))
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    o1, o2 = out(db, t, g1), out(db, t, g2)
    c, other = crit(db, "overall"), crit(db, "shape")
    voter(db, "untrusted", trust=0.1)
    v = vote(db, o1, o2, c, "a")
    vote(db, o1, o2, other, "a")
    vote(db, o1, o2, c, "a", session="untrusted")
    vote(db, o1, o2, c, "a", is_gold=True)
    assert service._scope_rows(db, c.id) == [(g1.id, g2.id, "a", -v.comparison_id)]


def test_verified_only_keeps_votes_from_sessions_with_a_user(db):
    t = task(db, cat(db, "plants"))
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    o1, o2 = out(db, t, g1), out(db, t, g2)
    c = crit(db)
    u = User(hf_id="hf-1")
    db.add(u)
    db.flush()
    voter(db, "linked", user_id=u.id)
    voter(db, "anon")
    v_linked = vote(db, o1, o2, c, "a", session="linked")
    v_anon = vote(db, o2, o1, c, "b", session="anon")
    v_none = vote(db, o1, o2, c, "tie", session="no-row")
    assert service._scope_rows(db, c.id, verified_only=True) == [
        (g1.id, g2.id, "a", -v_linked.comparison_id)
    ]
    assert service._scope_rows(db, c.id) == [
        (g1.id, g2.id, "a", -v_linked.comparison_id),
        (g2.id, g1.id, "b", -v_anon.comparison_id),
        (g1.id, g2.id, "tie", -v_none.comparison_id),
    ]


def test_category_and_category_set_scopes(db):
    k1, k2, k3 = cat(db, "plants"), cat(db, "fungi"), cat(db, "animals")
    t1, t2, t3 = task(db, k1), task(db, k2), task(db, k3)
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    c = crit(db)
    v1 = vote(db, out(db, t1, g1), out(db, t1, g2), c, "a")
    v2 = vote(db, out(db, t2, g1), out(db, t2, g2), c, "b")
    v3 = vote(db, out(db, t3, g2), out(db, t3, g1), c, "a")
    r1 = (g1.id, g2.id, "a", -v1.comparison_id)
    r2 = (g1.id, g2.id, "b", -v2.comparison_id)
    r3 = (g2.id, g1.id, "a", -v3.comparison_id)
    assert service._scope_rows(db, c.id) == [r1, r2, r3]
    assert service._scope_rows(db, c.id, k2.id) == [r2]
    assert service._scope_rows(db, c.id, category_id=k3.id) == [r3]
    assert service._scope_rows(db, c.id, category_ids={k1.id, k3.id}) == [r1, r3]
    # The set wins over a single category, and an empty set is no categories, not all.
    assert service._scope_rows(db, c.id, k2.id, category_ids={k1.id}) == [r1]
    assert service._scope_rows(db, c.id, k2.id, category_ids=set()) == []


def test_reference_generators_are_read_from_the_db_given(db, monkeypatch):
    seen = []
    monkeypatch.setattr(service, "mode_a_excluded_generator_ids", lambda d: seen.append(d) or set())
    c = crit(db)
    assert service._scope_rows(db, c.id) == []
    assert seen == [db]


def test_rows_follow_vote_id_order_not_comparison_order(db):
    """Comparisons made in one order and voted in the other: the scan follows the votes."""
    from app.models import Comparison, Vote

    t = task(db, cat(db, "plants"))
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    o1, o2 = out(db, t, g1), out(db, t, g2)
    c = crit(db)
    comps = []
    for _ in range(3):
        comp = Comparison(
            task_id=t.id, output_a_id=o1.id, output_b_id=o2.id, criterion_id=c.id, session_id="s"
        )
        db.add(comp)
        db.flush()
        comps.append(comp)
    for comp, w in zip(reversed(comps), ("a", "b", "tie")):
        db.add(Vote(comparison_id=comp.id, winner=w, session_id="s"))
        db.flush()
    assert service._scope_rows(db, c.id) == [
        (g1.id, g2.id, "a", -comps[2].id),
        (g1.id, g2.id, "b", -comps[1].id),
        (g1.id, g2.id, "tie", -comps[0].id),
    ]


def test_a_bad_vote_skips_only_itself(db):
    t = task(db, cat(db, "plants"))
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    o1, o2 = out(db, t, g1), out(db, t, g2)
    c = crit(db)
    vote(db, o1, o2, c, "bad")
    v = vote(db, o1, o2, c, "a")
    assert service._scope_rows(db, c.id) == [(g1.id, g2.id, "a", -v.comparison_id)]


def test_a_one_sided_dangling_vote_is_skipped_when_the_live_side_has_a_null_paradigm(db):
    """`app.database._ensure_columns` re-adds a missing `generator.paradigm` without NOT NULL, so
    a healed database can hold live generators whose paradigm is NULL. A vote whose other output
    is gone then reads `(None, None)` for that side, which `same_paradigm` would pass against the
    live NULL side: it is the dangling-output skip alone that keeps it out of the fit."""
    from app.database import _ensure_columns

    db.commit()
    db.execute(text("DROP INDEX ix_generator_paradigm"))
    db.execute(text("ALTER TABLE generator DROP COLUMN paradigm"))
    db.commit()
    _ensure_columns(db.get_bind())
    t = task(db, cat(db, "plants"))
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    o1, o2, gone = out(db, t, g1), out(db, t, g2), out(db, t, g2)
    c = crit(db)
    keep = vote(db, o1, o2, c, "a")
    vote(db, gone, o2, c, "b")  # output deleted (a), live NULL-paradigm b
    vote(db, o1, gone, c, "a")  # output deleted (b), live NULL-paradigm a
    db.execute(text("UPDATE generator SET paradigm = NULL"))
    fk_off(db)
    db.execute(text("DELETE FROM model_output WHERE id = :i"), {"i": gone.id})
    db.commit()
    assert service._scope_rows(db, c.id) == [(g1.id, g2.id, "a", -keep.comparison_id)]
