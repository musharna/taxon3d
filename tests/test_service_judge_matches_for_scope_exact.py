"""Exact values for `service._judge_matches_for_scope`, the match list every VLM-judge board fits.

No test read the list it returns: the boards built on it were checked for a row or two, so which
criterion and view it reads, the kingdom filter, every skip (bad, dangling on either side, a
hidden generator on either side, a generator against itself, across paradigms) and the direction
of each winner could change unseen. Each test compares the whole list with a literal, on a
private in-memory database where SQLite returns the votes in insertion order.
"""

from __future__ import annotations

import pytest

from app import service
from app.models import JudgeVote
from tests._service_db import cat, close_db, crit, fk_off, gen, judge_vote, new_db, out, task
from tests._service_judge_fixtures import plain_config


@pytest.fixture
def db(monkeypatch):
    plain_config(monkeypatch)
    session = new_db()
    yield session
    close_db(session)


def _world(db):
    plants, fungi = cat(db, "plants"), cat(db, "fungi")
    t1, t2 = task(db, plants), task(db, fungi)
    g1, g2, g3 = gen(db, "g1"), gen(db, "g2"), gen(db, "g3")
    g4 = gen(db, "g4", paradigm="text_native")
    hid = gen(db, "hid")
    o1, o2, o3 = out(db, t1, g1), out(db, t1, g2), out(db, t1, g3)
    o1b, o4, oh = out(db, t1, g1), out(db, t1, g4), out(db, t1, hid)
    f1, f2 = out(db, t2, g1), out(db, t2, g2)
    return dict(plants=plants, fungi=fungi, g=(g1, g2, g3, g4), o=(o1, o2, o3, o1b, o4, oh, f1, f2))


def _seed(db, w):
    o1, o2, o3, o1b, o4, oh, f1, f2 = w["o"]
    c = crit(db, "overall")
    other = crit(db, "shape")
    judge_vote(db, o1, o2, c, "a")
    judge_vote(db, o1, o3, c, "b")
    judge_vote(db, o2, o3, c, "tie")
    judge_vote(db, o1, o2, c, "bad")
    judge_vote(db, o1, o1b, c, "a")  # same generator
    judge_vote(db, o1, o4, c, "a")  # across paradigms
    judge_vote(db, oh, o1, c, "a")  # hidden on side a
    judge_vote(db, o1, oh, c, "b")  # hidden on side b
    judge_vote(db, o1, o2, other, "a")  # other criterion
    judge_vote(db, o1, o2, c, "a", view="single")  # other view
    judge_vote(db, f1, f2, c, "b")  # fungi task
    db.commit()
    return c


def test_every_skip_and_every_winner_direction(db):
    w = _world(db)
    c = _seed(db, w)
    g1, g2, g3, _ = (g.id for g in w["g"])
    assert service._judge_matches_for_scope(db, c.id, "multi4") == [
        (g1, g2),
        (g3, g1),
        (g2, g3),
        (g3, g2),
        (g2, g1),
    ]


def test_ties_can_be_left_out(db):
    w = _world(db)
    c = _seed(db, w)
    g1, g2, g3, _ = (g.id for g in w["g"])
    assert service._judge_matches_for_scope(db, c.id, "multi4", include_ties=False) == [
        (g1, g2),
        (g3, g1),
        (g2, g1),
    ]


def test_the_view_condition_selects_its_own_votes(db):
    w = _world(db)
    c = _seed(db, w)
    g1, g2, _, _ = (g.id for g in w["g"])
    assert service._judge_matches_for_scope(db, c.id, "single") == [(g1, g2)]


def test_a_kingdom_keeps_only_its_categories(db):
    w = _world(db)
    c = _seed(db, w)
    g1, g2, g3, _ = (g.id for g in w["g"])
    assert service._judge_matches_for_scope(db, c.id, "multi4", category_ids={w["fungi"].id}) == [
        (g2, g1)
    ]
    assert service._judge_matches_for_scope(db, c.id, "multi4", category_ids={w["plants"].id}) == [
        (g1, g2),
        (g3, g1),
        (g2, g3),
        (g3, g2),
    ]
    assert service._judge_matches_for_scope(db, c.id, "multi4", category_ids=set()) == []


def test_a_vote_whose_output_is_gone_on_either_side_is_skipped(db):
    w = _world(db)
    o1, o2 = w["o"][0], w["o"][1]
    c = crit(db, "overall")
    fk_off(db)
    for a_id, b_id in ((o1.id, 9999), (9998, o2.id)):
        db.add(
            JudgeVote(
                task_id=o1.task_id,
                output_a_id=a_id,
                output_b_id=b_id,
                criterion_id=c.id,
                winner="a",
                view_condition="multi4",
                judge_model="j",
                swap_group=f"d{a_id}",
            )
        )
    judge_vote(db, o2, o1, c, "a")
    db.commit()
    g1, g2 = w["g"][0].id, w["g"][1].id
    assert service._judge_matches_for_scope(db, c.id, "multi4") == [(g2, g1)]


def test_a_vote_whose_generator_is_gone_on_either_side_is_skipped(db):
    """Regression: an output whose generator row is gone (a database written with foreign keys
    off) made the paradigm check read `.paradigm` off None and raise AttributeError, taking the
    whole judge board down with it; `_scope_rows` skips the same row on the human side. The
    live pair voted beside it is the positive control."""
    from sqlalchemy import text

    w = _world(db)
    g1, g2, g3 = (g.id for g in w["g"][:3])
    o1, o2, o3 = w["o"][0], w["o"][1], w["o"][2]
    c = crit(db, "overall")
    judge_vote(db, o3, o1, c, "a")  # g3's row will be gone: side a
    judge_vote(db, o2, o3, c, "b")  # side b
    judge_vote(db, o1, o2, c, "a")
    db.commit()
    fk_off(db)
    db.execute(text("DELETE FROM generator WHERE id = :i"), {"i": g3})
    db.commit()
    assert service._judge_matches_for_scope(db, c.id, "multi4") == [(g1, g2)]
