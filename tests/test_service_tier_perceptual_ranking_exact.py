"""Exact values for `service.tier_perceptual_ranking`, the per-difficulty VLM-judge board on
/difficulty.

Its tests checked that three tier blocks came back, so which votes reach a tier (criterion, view,
tiered tasks only, every skip: bad, dangling, hidden on either side, across paradigms), each
winner's direction, the fit's `bootstrap=0`, the BT_BASE default and rounding, `n_games` as an
int, the sort and the rank within each paradigm, and the memo (keyed on the criterion and view,
refreshed when a vote lands) could change unseen. The fit is a recorder returning chosen
numbers, and the whole result is compared with a literal.
"""

from __future__ import annotations

import pytest

from app import service
from app.models import JudgeVote, TaskDifficulty
from tests._service_db import (
    FakeBT,
    cat,
    close_db,
    crit,
    fk_off,
    gen,
    judge_vote,
    new_db,
    out,
    record_bt,
    task,
)
from tests._service_judge_fixtures import plain_config


@pytest.fixture
def db(monkeypatch):
    plain_config(monkeypatch)
    monkeypatch.setattr(service, "_perceptual_cache", {})
    session = new_db()
    yield session
    close_db(session)


def _tier(db, t, tier):
    db.add(TaskDifficulty(task_id=t.id, tier=tier))
    db.flush()


def _seed(db):
    plants = cat(db, "plants")
    te, tm, th, tn = task(db, plants), task(db, plants), task(db, plants), task(db, plants)
    _tier(db, te, "easy")
    _tier(db, tm, "moderate")
    _tier(db, th, "hard")
    g1, g2 = gen(db, "g1", "One"), gen(db, "g2", "Two")
    g3 = gen(db, "g3", "Three (fal)")
    g4 = gen(db, "g4", "Four", paradigm="text_native")
    g5 = gen(db, "g5", "Five", paradigm="text_native")
    hid = gen(db, "hid", "Hidden")
    e1, e2, e3 = out(db, te, g1), out(db, te, g2), out(db, te, g3, source="api:fal")
    e4, e5, eh = out(db, te, g4), out(db, te, g5), out(db, te, hid)
    m1, m2 = out(db, tm, g1), out(db, tm, g2)
    n1, n2 = out(db, tn, g1), out(db, tn, g2)
    c, other = crit(db, "overall"), crit(db, "shape")
    judge_vote(db, e1, e2, c, "a")
    judge_vote(db, e3, e1, c, "b")
    judge_vote(db, e2, e3, c, "tie")
    judge_vote(db, e1, e2, c, "bad")
    judge_vote(db, e1, e4, c, "a")  # across paradigms
    judge_vote(db, eh, e1, c, "a")  # hidden, side a
    judge_vote(db, e1, eh, c, "a")  # hidden, side b
    judge_vote(db, e4, e5, c, "a")
    judge_vote(db, m1, m2, c, "b")
    judge_vote(db, n1, n2, c, "a")  # task with no tier
    judge_vote(db, e1, e2, c, "b", view="single")
    judge_vote(db, e2, e1, other, "a")
    db.commit()
    return c


_FIT = FakeBT(
    scores={1: 1010.06, 2: 990.0, 3: 1020.0, 4: 1005.0},
    n_games={1: 2.0, 2: 3.0, 3: 3.0, 4: 1.0},
)

_EXPECTED = [
    {
        "tier": "easy",
        "rows": [
            {
                "generator": "Three",
                "paradigm": "image_recon",
                "bt_score": 1020.0,
                "n_games": 3,
                "rank": 1,
            },
            {
                "generator": "One",
                "paradigm": "image_recon",
                "bt_score": 1010.1,
                "n_games": 2,
                "rank": 2,
            },
            {
                "generator": "Two",
                "paradigm": "image_recon",
                "bt_score": 990.0,
                "n_games": 3,
                "rank": 3,
            },
            {
                "generator": "Four",
                "paradigm": "text_native",
                "bt_score": 1005.0,
                "n_games": 1,
                "rank": 1,
            },
            {
                "generator": "Five",
                "paradigm": "text_native",
                "bt_score": 1000.0,
                "n_games": 0,
                "rank": 2,
            },
        ],
        "n_matches": 5,
    },
    {
        "tier": "moderate",
        "rows": [
            {
                "generator": "One",
                "paradigm": "image_recon",
                "bt_score": 1010.1,
                "n_games": 2,
                "rank": 1,
            },
            {
                "generator": "Two",
                "paradigm": "image_recon",
                "bt_score": 990.0,
                "n_games": 3,
                "rank": 2,
            },
        ],
        "n_matches": 1,
    },
    {"tier": "hard", "rows": [], "n_matches": 0},
]


def test_the_whole_ranking_per_tier(db, monkeypatch):
    _seed(db)
    calls = record_bt(monkeypatch, _FIT)
    got = service.tier_perceptual_ranking(db, "overall", "multi4")
    assert calls == [
        ([1, 2, 3, 4, 5], [(1, 2), (1, 3), (2, 3), (3, 2), (4, 5)], {"bootstrap": 0}),
        ([1, 2], [(2, 1)], {"bootstrap": 0}),
    ]
    assert got == _EXPECTED
    assert all(type(r["n_games"]) is int for b in got for r in b["rows"])


def test_defaults_are_overall_and_multi4(db, monkeypatch):
    _seed(db)
    record_bt(monkeypatch, _FIT)
    assert service.tier_perceptual_ranking(db) == _EXPECTED


def test_a_vote_whose_output_is_gone_on_either_side_is_skipped(db, monkeypatch):
    c = _seed(db)
    fk_off(db)
    for a_id, b_id in ((1, 9999), (9998, 2)):
        db.add(
            JudgeVote(
                task_id=1,
                output_a_id=a_id,
                output_b_id=b_id,
                criterion_id=c.id,
                winner="a",
                view_condition="multi4",
                judge_model="j",
                swap_group=f"d{a_id}",
            )
        )
    db.commit()
    calls = record_bt(monkeypatch, _FIT)
    assert service.tier_perceptual_ranking(db, "overall", "multi4") == _EXPECTED
    assert calls[0][1] == [(1, 2), (1, 3), (2, 3), (3, 2), (4, 5)]


def test_an_unknown_criterion_is_three_empty_tiers(db, monkeypatch):
    _seed(db)
    calls = record_bt(monkeypatch, _FIT)
    assert service.tier_perceptual_ranking(db, "nope", "multi4") == [
        {"tier": "easy", "rows": [], "n_matches": 0},
        {"tier": "moderate", "rows": [], "n_matches": 0},
        {"tier": "hard", "rows": [], "n_matches": 0},
    ]
    assert calls == []
    assert service.tier_perceptual_ranking(db, "overall", "multi4") == _EXPECTED


#: The tier map `_seed` writes, as the memo signature carries it: (task_id, tier), by task id.
_TIER_SIG = ((1, "easy"), (2, "moderate"), (3, "hard"))
_EXCLUDED_SIG = (6,)  # "hid", app-hidden by plain_config: the Mode-A exclusion set


def test_a_repeat_is_served_from_the_memo_until_a_vote_lands(db, monkeypatch):
    c = _seed(db)
    calls = record_bt(monkeypatch, _FIT)
    first = service.tier_perceptual_ranking(db, "overall", "multi4")
    assert len(calls) == 2
    assert service._perceptual_cache == {
        ("overall", "multi4"): ((10, 10, _TIER_SIG, _EXCLUDED_SIG), first)
    }
    assert service.tier_perceptual_ranking(db, "overall", "multi4") is first
    assert len(calls) == 2
    # Another view is its own entry.
    single = service.tier_perceptual_ranking(db, "overall", "single")
    assert single[0]["n_matches"] == 1
    assert len(calls) == 3
    # A new vote in the scope changes the signature and forces a refit.
    e1, e2 = db.get(service.ModelOutput, 1), db.get(service.ModelOutput, 2)
    judge_vote(db, e2, e1, c, "a")
    db.commit()
    again = service.tier_perceptual_ranking(db, "overall", "multi4")
    assert again is not first
    assert len(calls) == 5
    assert again[0]["n_matches"] == 6


def test_a_memo_entry_with_another_signature_is_not_served(db, monkeypatch):
    _seed(db)
    stale = [{"tier": "stale"}]
    service._perceptual_cache[("overall", "multi4")] = ((10, 9, _TIER_SIG, _EXCLUDED_SIG), stale)
    record_bt(monkeypatch, _FIT)
    assert service.tier_perceptual_ranking(db, "overall", "multi4") == _EXPECTED
    service._perceptual_cache[("overall", "multi4")] = ((10, 10, (), _EXCLUDED_SIG), stale)
    assert service.tier_perceptual_ranking(db, "overall", "multi4") == _EXPECTED
    service._perceptual_cache[("overall", "multi4")] = ((10, 10, _TIER_SIG, ()), stale)
    assert service.tier_perceptual_ranking(db, "overall", "multi4") == _EXPECTED
    service._perceptual_cache[("overall", "multi4")] = ((10, 10, _TIER_SIG, _EXCLUDED_SIG), stale)
    assert service.tier_perceptual_ranking(db, "overall", "multi4") is stale


def test_a_dangling_vote_ahead_of_the_others_is_passed_over(db, monkeypatch):
    plain = _seed(db)
    fk_off(db)
    for vid, a_id, b_id in ((-2, 1, 9999), (-1, 9998, 2)):
        db.add(
            JudgeVote(
                id=vid,
                task_id=1,
                output_a_id=a_id,
                output_b_id=b_id,
                criterion_id=plain.id,
                winner="a",
                view_condition="multi4",
                judge_model="j",
                swap_group=f"d{vid}",
            )
        )
    db.commit()
    calls = record_bt(monkeypatch, _FIT)
    assert service.tier_perceptual_ranking(db, "overall", "multi4") == _EXPECTED
    assert len(calls) == 2


def test_a_vote_whose_generators_are_gone_is_skipped_beside_a_live_one(db, monkeypatch):
    """Regression: a pair of outputs whose generator rows are gone (a database written with
    foreign keys off) reached the fit with paradigm None, and a tier holding it beside a live
    pair raised TypeError sorting None against a paradigm; on its own it was ranked and shown
    by id. Such a vote is dangling, as on every other board: only the live pair is fitted."""
    from sqlalchemy import delete

    from app.models import Generator

    plants = cat(db, "plants")
    t = task(db, plants)
    _tier(db, t, "hard")
    ga, gb, g1, g2 = gen(db, "ga"), gen(db, "gb"), gen(db, "g1", "One"), gen(db, "g2", "Two")
    oa, ob, o1, o2 = out(db, t, ga), out(db, t, gb), out(db, t, g1), out(db, t, g2)
    c = crit(db, "overall")
    judge_vote(db, oa, ob, c, "a")  # both gone
    judge_vote(db, oa, o1, c, "a")  # side a gone
    judge_vote(db, o2, ob, c, "b")  # side b gone
    judge_vote(db, o1, o2, c, "a")
    db.commit()
    a, b, one, two = ga.id, gb.id, g1.id, g2.id
    fk_off(db)
    db.execute(delete(Generator).where(Generator.id.in_([a, b])))
    db.commit()
    calls = record_bt(monkeypatch, FakeBT(scores={one: 1001.0}, n_games={one: 1, two: 1}))
    got = service.tier_perceptual_ranking(db, "overall", "multi4")
    assert calls == [([one, two], [(one, two)], {"bootstrap": 0})]
    assert got[2] == {
        "tier": "hard",
        "rows": [
            {
                "generator": "One",
                "paradigm": "image_recon",
                "bt_score": 1001.0,
                "n_games": 1,
                "rank": 1,
            },
            {
                "generator": "Two",
                "paradigm": "image_recon",
                "bt_score": 1000.0,
                "n_games": 1,
                "rank": 2,
            },
        ],
        "n_matches": 1,
    }


def test_a_generator_is_never_fitted_against_itself(db, monkeypatch):
    """Regression: two outputs of one generator judged against each other reached the fit as a
    (G, G) match, a model beating itself, which `_judge_matches_for_scope` and `_scope_rows`
    both skip and the fit cannot identify. The pair of different generators voted beside it
    is the positive control."""
    plants = cat(db, "plants")
    t = task(db, plants)
    _tier(db, t, "easy")
    g1, g2 = gen(db, "g1", "One"), gen(db, "g2", "Two")
    o1, o1b, o2 = out(db, t, g1), out(db, t, g1), out(db, t, g2)
    c = crit(db, "overall")
    judge_vote(db, o1, o1b, c, "a")
    judge_vote(db, o1b, o1, c, "tie")
    judge_vote(db, o2, o1, c, "b")
    db.commit()
    one, two = g1.id, g2.id
    calls = record_bt(monkeypatch, FakeBT(scores={one: 1002.0}, n_games={one: 1, two: 1}))
    got = service.tier_perceptual_ranking(db, "overall", "multi4")
    assert calls == [([one, two], [(one, two)], {"bootstrap": 0})]
    assert got[0] == {
        "tier": "easy",
        "rows": [
            {
                "generator": "One",
                "paradigm": "image_recon",
                "bt_score": 1002.0,
                "n_games": 1,
                "rank": 1,
            },
            {
                "generator": "Two",
                "paradigm": "image_recon",
                "bt_score": 1000.0,
                "n_games": 1,
                "rank": 2,
            },
        ],
        "n_matches": 1,
    }
