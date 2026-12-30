"""Exact values for `service.coverage_summary`, the data behind /coverage and /api/coverage.json.

No test compared its rows whole, so every per-generator count (gold left out, a generator with no
non-gold output dropped, the firm/provisional cut at 30 votes, the Mode-A exclusion flag, the
name fallback), every per-task column (active and kingdom filters, the tier, the Mode-A and judge
vote counts, Mode-B and rubric presence, the Mode-C mean
over non-gold scores), both sorts and the per-paradigm output count could change unseen. Each
test compares the whole returned dict on a private in-memory database, with the name, exclusion
and vote-count lookups as recorders (the counts: tests/test_service_vote_counts_exact.py).
`n_comparisons` is matchmaking's counter; its values here are ones no column may show.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter

import pytest

from app import service
from app.models import Metric, TaskDifficulty, TraitRubric, TraitScore
from tests._service_db import cat, close_db, crit, fk_off, gen, judge_vote, new_db, out, task
from tests.factories import mark_evaluated


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _seed(db):
    c = crit(db)
    plants, fungi, animals = cat(db, "plants"), cat(db, "fungi"), cat(db, "animals")
    ta, tb = task(db, plants, "A-task"), task(db, fungi, "B-task")
    tc, td = task(db, plants, "C-task"), task(db, plants, "D-task", active=False)
    te = task(db, animals, "E-task")
    # Stored first, so a skip that stopped the scan would lose every generator after it.
    g4 = gen(db, "g4", paradigm="image_recon")  # no outputs at all
    g3 = gen(db, "g3", paradigm="image_recon")  # gold outputs only
    g1 = gen(db, "g1", paradigm="image_recon")
    g2 = gen(db, "g2", paradigm="text_native", kind="baseline")
    g5 = gen(db, "g5", paradigm="")
    gold3 = out(db, ta, g3, is_gold=True, n_comparisons=100)
    o1 = out(db, ta, g1, n_comparisons=200)
    o2 = out(db, ta, g1, n_comparisons=300)
    o3 = out(db, tb, g1, n_comparisons=0)
    gold1 = out(db, tc, g1, is_gold=True, n_comparisons=50)
    o4 = out(db, tb, g2, n_comparisons=400)
    o7 = out(db, tc, g5, n_comparisons=500)
    out(db, td, g5, n_comparisons=0)  # inactive task: the output still counts for g5
    # `votable` and `withheld` are the pool's own verdicts, so the seed exercises the branches
    # rather than leaving every output unevaluated (which the gate withholds en masse, pinning
    # a column of zeros that no regression could move): o2 is hidden, o3 is never evaluated,
    # g5 carries no paradigm and is off the vote roster, and the rest are admitted.
    mark_evaluated(db, o1, o2, o4, o7)
    o2.hidden_at = dt.datetime(2026, 8, 1)
    db.add_all(
        [
            TaskDifficulty(task_id=ta.id, tier="easy"),
            TaskDifficulty(task_id=te.id, tier="hard"),
            Metric(output_id=o1.id),
            Metric(output_id=gold1.id),
            TraitRubric(taxon="Rosa", task_id=tc.id),
            TraitRubric(taxon="loose", task_id=None),
            TraitScore(output_id=o1.id, botanical_accuracy=0.5),
            TraitScore(output_id=o2.id, botanical_accuracy=0.25),
            TraitScore(output_id=gold3.id, botanical_accuracy=1.0),
            TraitScore(output_id=o3.id, botanical_accuracy=None),
            TraitScore(output_id=o7.id, botanical_accuracy=2 / 3),
        ]
    )
    judge_vote(db, o1, o2, c, "a")
    judge_vote(db, o3, o4, c, "a")
    judge_vote(db, o4, o3, c, "b")
    db.commit()
    return {
        "ta": ta.id,
        "tb": tb.id,
        "g1": g1.id,
        "g2": g2.id,
        "g3": g3.id,
        "g4": g4.id,
        "g5": g5.id,
        "plants": plants.id,
    }


def _stubs(monkeypatch, ids):
    calls = []
    names = {ids["g1"]: "Alpha", ids["g5"]: "Aardvark", ids["g3"]: "Gold"}
    monkeypatch.setattr(
        service, "generator_display_names", lambda d: calls.append("names") or dict(names)
    )
    monkeypatch.setattr(
        service, "mode_a_excluded_generator_ids", lambda d: calls.append("excl") or {ids["g2"]}
    )
    counts = service.VoteCounts(
        by_generator=Counter({ids["g1"]: 30, ids["g5"]: 29, ids["g2"]: 29, ids["g3"]: 100}),
        by_output=Counter(),
        by_task=Counter({ids["ta"]: 2, ids["tb"]: 1}),
    )
    monkeypatch.setattr(service, "vote_counts", lambda d: calls.append("votes") or counts)
    return calls


GEN_ROWS = [
    {
        "generator": "Alpha",
        "kind": "model",
        "tasks": 2,
        "outputs": 3,
        "votable": 1,
        "votes": 30,
        "excluded_from_mode_a": False,
        "in_arena": True,
        "confidence": "firm",
    },
    {
        "generator": "Aardvark",
        "kind": "model",
        "tasks": 2,
        "outputs": 2,
        "votable": 0,
        "votes": 29,
        "excluded_from_mode_a": False,
        "in_arena": False,
        "confidence": "provisional",
    },
    {
        "generator": "G2",
        "kind": "baseline",
        "tasks": 1,
        "outputs": 1,
        "votable": 1,
        "votes": 29,
        "excluded_from_mode_a": True,
        "in_arena": False,
        "confidence": "provisional",
    },
]


def _task_row(task, category, tier, gens, outs, mode_a, judge, mode_b, rubric, acc):
    return {
        "task": task,
        "category": category,
        "tier": tier,
        "generators": gens,
        "outputs": outs,
        "mode_a_votes": mode_a,
        "judge_votes": judge,
        "has_mode_b": mode_b,
        "has_rubric": rubric,
        "mode_c_accuracy": acc,
    }


ROW_A = _task_row("A-task", "Plants", "easy", 1, 2, 2, 1, True, False, 0.375)
ROW_B = _task_row("B-task", "Fungi", None, 2, 2, 1, 2, False, False, None)
ROW_C = _task_row("C-task", "Plants", None, 1, 1, 0, 0, False, True, 0.667)
ROW_E = _task_row("E-task", "Animals", "hard", 0, 0, 0, 0, False, False, None)
BY_PARADIGM = {"image_recon": 3, "text_native": 1, "": 2}

# o2 is hidden; o3, o7 and g5's inactive-task output have no admissibility verdict the gate
# accepts. The descriptions are compared against the module constant rather than retyped: what
# this file pins is that every branch the pool fired is counted and published.
WITHHELD = {
    "counts": {"hidden": 1, "not_admitted": 3},
    "descriptions": dict(service.VOTE_POOL_EXCLUSIONS),
    "hidden": 1,
    "hidden_generators": 1,
    "hidden_replaced_photo": 0,
}


def test_the_whole_summary(db, monkeypatch):
    ids = _seed(db)
    calls = _stubs(monkeypatch, ids)
    assert service.coverage_summary(db) == {
        "generators": GEN_ROWS,
        "tasks": [ROW_A, ROW_B, ROW_C, ROW_E],
        "by_paradigm": BY_PARADIGM,
        "withheld": WITHHELD,
        "entry_check": service.ENTRY_CHECK,
    }
    assert calls == ["names", "excl", "votes"]


def test_a_kingdom_scopes_the_tasks_only(db, monkeypatch):
    ids = _seed(db)
    _stubs(monkeypatch, ids)
    assert service.coverage_summary(db, category_ids={ids["plants"]}) == {
        "generators": GEN_ROWS,
        "tasks": [ROW_A, ROW_C],
        "by_paradigm": BY_PARADIGM,
        "withheld": WITHHELD,
        "entry_check": service.ENTRY_CHECK,
    }
    assert service.coverage_summary(db, category_ids=set())["tasks"] == []


def test_real_lookups_name_every_generator(db):
    _seed(db)
    summary = service.coverage_summary(db)
    assert [(r["generator"], r["excluded_from_mode_a"]) for r in summary["generators"]] == [
        ("G1", False),
        ("G2", False),
        ("G5", False),
    ]


def test_an_empty_database(db):
    assert service.coverage_summary(db) == {
        "generators": [],
        "tasks": [],
        "by_paradigm": {},
        "entry_check": service.ENTRY_CHECK,
        "withheld": {
            "counts": {},
            "descriptions": dict(service.VOTE_POOL_EXCLUSIONS),
            "hidden": 0,
            "hidden_generators": 0,
            "hidden_replaced_photo": 0,
        },
    }


def test_a_task_whose_category_row_is_gone_has_an_empty_category(db, monkeypatch):
    from app.models import Task

    ids = _seed(db)
    _stubs(monkeypatch, ids)
    fk_off(db)
    db.add(Task(category_id=9999, title="Z-task", prompt="p", active=True))
    db.commit()
    assert service.coverage_summary(db)["tasks"] == [
        ROW_A,
        ROW_B,
        ROW_C,
        ROW_E,
        _task_row("Z-task", "", None, 0, 0, 0, 0, False, False, None),
    ]
