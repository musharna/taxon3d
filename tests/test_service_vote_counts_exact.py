"""Exact values for `service.vote_counts`, the one source of every vote count a page shows.

Pages used to add up `ModelOutput.n_comparisons`, matchmaking's exposure counter, which also moves
on votes the boards leave out: a model could read as firm on its own page and provisional on its
board. Every kind of vote a board drops is cast here beside the ones it keeps, and the per-model
count is compared with the games the board's own fit reports.
"""

from __future__ import annotations

import pytest

from app import config, ranking, service
from tests._service_db import cat, close_db, crit, gen, new_db, out, task, vote, voter


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _seed(db):
    overall, other = crit(db), crit(db, "fidelity")
    t1, t2 = task(db, cat(db, "plants")), task(db, cat(db, "fungi"))
    a, b, c = (gen(db, slug, paradigm="image_recon") for slug in "abc")
    x = gen(db, "x", paradigm="text_native")
    a1, b1, c1, x1 = (out(db, t1, g, n_comparisons=90) for g in (a, b, c, x))
    a2, a2b, b2 = out(db, t2, a), out(db, t2, a), out(db, t2, b)
    voter(db, "inside", cohort=sorted(config.EXCLUDED_COHORTS)[0])
    voter(db, "careless", trust=config.TRUST_THRESHOLD - 0.01)
    voter(db, "careful", trust=config.TRUST_THRESHOLD)
    # Counted: two decisive, one tie, one from a session exactly at the threshold.
    vote(db, a1, b1, overall, "a")
    vote(db, b1, c1, overall, "b")
    vote(db, a2, b2, overall, "tie")
    vote(db, b2, a2b, overall, "a", session="careful")
    # Left out, one of each kind.
    vote(db, a1, b1, overall, "bad")
    vote(db, a1, b1, overall, "a", is_gold=True)
    vote(db, a1, b1, overall, "a", session="inside")
    vote(db, a1, b1, overall, "a", session="careless")
    vote(db, a1, x1, overall, "a")  # different methods
    vote(db, a2, a2b, overall, "a")  # one model against itself
    vote(db, a1, b1, other, "a")
    db.commit()
    return {
        "gens": [g.id for g in (a, b, c, x)],
        "outs": [o.id for o in (a1, b1, c1, a2, a2b, b2)],
        "tasks": [t1.id, t2.id],
        "overall": overall.id,
    }


def test_only_the_votes_a_board_uses_are_counted(db):
    ids = _seed(db)
    counts = service.vote_counts(db)
    a, b, c, x = ids["gens"]
    assert counts.by_generator == {a: 3, b: 4, c: 1}
    assert counts.by_output == dict(zip(ids["outs"], (1, 2, 1, 1, 1, 2)))
    assert counts.by_task == dict(zip(ids["tasks"], (2, 2)))
    assert counts.by_generator[x] == 0  # a model with no counted vote reads as zero


def test_the_count_is_the_number_of_games_on_the_board(db):
    ids = _seed(db)
    matches, groups, ties = service._bt_matches_for_scope(db, ids["overall"])
    fit = ranking.bradley_terry(ids["gens"], matches, bootstrap=0, groups=groups, ties=ties)
    counted = service.vote_counts(db).by_generator
    assert {g: counted[g] for g in ids["gens"]} == fit.n_games
    assert sum(fit.n_games.values()) == 8  # positive control: two models per counted vote


def test_the_criterion_is_chosen_by_slug(db):
    ids = _seed(db)
    a, b, _c, _x = ids["gens"]
    assert service.vote_counts(db, "fidelity").by_generator == {a: 1, b: 1}
    assert service.vote_counts(db, "no-such-criterion") == service.VoteCounts({}, {}, {})
