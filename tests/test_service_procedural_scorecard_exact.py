"""Exact values for `service.procedural_scorecard`, the procedural_llm board (pass@1, pass@repair,
morphology fidelity).

No test compared a row whole, so which attempts count (the paradigm, legacy-protocol exclusion,
a model with none skipped), each rate's numerator, the repaired count and mean rounds, the vertex
median (an unreadable `mesh_stats_json` is that row's named error), which verdicts count toward
morphology (commissioned outputs, the judge model and its default, abstentions, scope) and the
three-key sort could change unseen. Each test compares the whole returned list on a private
in-memory database.
"""

from __future__ import annotations

import pytest

from app import judge, service
from app.models import CommissionAttempt, ModelScope
from tests._service_db import cat, close_db, gen, new_db, out, task
from tests._service_trait_rows import rubric, verdict


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _attempt(db, g, t, status, oneshot, rounds, stats, protocol="v2"):
    a = CommissionAttempt(
        task_id=t.id,
        model_id=g.slug,
        generator_id=g.id,
        status=status,
        status_oneshot=oneshot,
        rounds=rounds,
        mesh_stats_json=stats,
        protocol=protocol,
    )
    db.add(a)
    db.flush()
    return a


# (status, status_oneshot, rounds, mesh_stats_json)
P1_ATTEMPTS = [
    ("ok", "ok", 1, '{"vertices": 100}'),
    ("ok", "script_error", 2, '{"vertices": 301}'),
    ("ok", "timeout", 3, '{"vertices": 100}'),
    ("ok", "script_error", 2, ""),
    ("script_error", "script_error", 3, '{"vertices": 999}'),
    ("ok", "ok", 1, '{"vertices": 301}'),
]


def _seed(db):
    c = cat(db, "plants")
    tasks = [task(db, c) for _ in range(6)]
    # Stored first, so a skip that stopped the scan would lose every generator after it.
    p4 = gen(db, "p4", "P-none", paradigm="procedural_llm")
    p3 = gen(db, "p3", "P-legacy", paradigm="procedural_llm")
    # P-five is stored before P-one and ties it on both rates: only the fidelity key (None
    # read as -1) puts P-one first.
    p5 = gen(db, "p5", "P-five", paradigm="procedural_llm")
    p1 = gen(db, "p1", "P-one", paradigm="procedural_llm")
    p2 = gen(db, "p2", "P-two", paradigm="procedural_llm")
    x = gen(db, "x", "X-recon", paradigm="image_recon")
    del p4
    _attempt(db, p3, tasks[0], "ok", "ok", 1, "{}", protocol="legacy")
    for t, a in zip(tasks, P1_ATTEMPTS):
        _attempt(db, p1, t, *a)
    _attempt(db, p1, tasks[0], "ok", "ok", 1, '{"vertices": 5}', protocol="legacy")
    _attempt(db, p2, tasks[0], "ok", "ok", 1, '{"vertices": 100}')
    _attempt(db, p2, tasks[1], "ok", "ok", 1, '{"vertices": 301}')
    for t, (st, one, rounds, _s) in zip(tasks, P1_ATTEMPTS):
        _attempt(db, p5, t, st, one, rounds, "{}")
    _attempt(db, x, tasks[0], "ok", "ok", 1, "{}")

    o1 = out(db, tasks[0], p1, source="commissioned")
    o2 = out(db, tasks[1], p1, source="commissioned")
    o3 = out(db, tasks[2], p1, source="bio3d-arena")
    r = rubric(db, tasks[0])
    verdict(db, o1, r, "leaf_color", "color", "present_correct", judge="judge-a")
    verdict(db, o1, r, "habit", "habit", "not_assessable", judge="judge-a")
    # o2 shows only fruit: petal_color is not assessable on it by its KEY, and is stored before
    # the verdicts that count.
    verdict(db, o2, r, "petal_color", "color", "present_correct", judge="judge-a")
    verdict(db, o2, r, "fruit_color", "color", "present_wrong", judge="judge-a")
    verdict(db, o2, r, "fruit_shape", "organ_shape", "present_correct", judge="judge-a")
    verdict(db, o2, r, "habit", "habit", "present_correct", judge="judge-a")
    verdict(db, o1, r, "bark_color", "color", "present_correct", judge="judge-b")
    verdict(db, o3, r, "leaf_color", "color", "present_correct", judge="judge-a")
    db.add(ModelScope(output_id=o2.id, judge_model="s", is_plant=True, parts_json='["fruit"]'))
    db.commit()


def _row(model, *, attempts, valid, n_oneshot, n_repaired, mean_rounds, mc, ma, fid, verts):
    return {
        "model": model,
        "attempts": attempts,
        "valid": valid,
        "pass_at_1": n_oneshot / attempts,
        "n_oneshot": n_oneshot,
        "pass_repair": valid / attempts,
        "n_repaired": n_repaired,
        "mean_rounds": mean_rounds,
        "morph_correct": mc,
        "morph_assessable": ma,
        "morph_fidelity": fid,
        "median_verts": verts,
        "n": attempts,
    }


P2_ROW = _row(
    "P-two",
    attempts=2,
    valid=2,
    n_oneshot=2,
    n_repaired=0,
    mean_rounds=1.0,
    mc=0,
    ma=0,
    fid=None,
    verts=200,
)
P5_ROW = _row(
    "P-five",
    attempts=6,
    valid=5,
    n_oneshot=2,
    n_repaired=3,
    mean_rounds=2.0,
    mc=0,
    ma=0,
    fid=None,
    verts=0,
)


def test_the_whole_board(db):
    _seed(db)
    assert service.procedural_scorecard(db, judge_model="judge-a") == [
        P2_ROW,
        _row(
            "P-one",
            attempts=6,
            valid=5,
            n_oneshot=2,
            n_repaired=3,
            mean_rounds=2.0,
            mc=2,
            ma=3,
            fid=2 / 3,
            verts=100,
        ),
        P5_ROW,
    ]


def test_defaults_to_the_configured_judge(db, monkeypatch):
    _seed(db)
    monkeypatch.setattr(judge, "JUDGE_MODEL", "judge-b")
    assert service.procedural_scorecard(db) == [
        P2_ROW,
        _row(
            "P-one",
            attempts=6,
            valid=5,
            n_oneshot=2,
            n_repaired=3,
            mean_rounds=2.0,
            mc=1,
            ma=1,
            fid=1.0,
            verts=100,
        ),
        P5_ROW,
    ]


def test_no_procedural_generator_is_empty_beside_one_that_is_listed(db):
    t = task(db, cat(db, "plants"))
    x = gen(db, "x", paradigm="image_recon")
    _attempt(db, x, t, "ok", "ok", 1, "{}")
    db.commit()
    assert service.procedural_scorecard(db, judge_model="j") == []
    p = gen(db, "p", "P", paradigm="procedural_llm")
    _attempt(db, p, t, "ok", "", 0, '{"vertices": 7}')
    q = gen(db, "q", "Q", paradigm="procedural_llm")
    _attempt(db, q, t, "script_error", "script_error", 3, '{"vertices": 7}')
    db.commit()
    assert service.procedural_scorecard(db, judge_model="j") == [
        _row(
            "P",
            attempts=1,
            valid=1,
            n_oneshot=0,
            n_repaired=0,
            mean_rounds=0.0,
            mc=0,
            ma=0,
            fid=None,
            verts=7,
        ),
        # No valid attempt: no vertex count to take a median of.
        _row(
            "Q",
            attempts=1,
            valid=0,
            n_oneshot=0,
            n_repaired=0,
            mean_rounds=3.0,
            mc=0,
            ma=0,
            fid=None,
            verts=0,
        ),
    ]


# The last three are valid JSON that is not an object: `.get` raised an uncaught AttributeError.
@pytest.mark.parametrize("stats", ["not json", '{"vertices": "many"}', "null", "[]", "5"])
def test_an_unreadable_mesh_stats_json_is_that_rows_error(db, stats, caplog):
    """It used to be left out of the vertex median without a word, so the board's median was
    taken over fewer meshes than it said it was. Raising instead 500'd the whole board. The
    failure is now that generator's row: no median, an error naming the attempt, logged at
    ERROR; every other row is computed as before."""
    c = cat(db, "plants")
    p = gen(db, "p", "P", paradigm="procedural_llm")
    q = gen(db, "q", "Q", paradigm="procedural_llm")
    _attempt(db, p, task(db, c), "ok", "ok", 1, '{"vertices": 7}')
    bad = _attempt(db, p, task(db, c), "ok", "ok", 1, stats)
    _attempt(db, q, task(db, c), "ok", "ok", 1, '{"vertices": 9}')
    db.commit()
    with caplog.at_level("ERROR", logger="app.service"):
        rows = {r["model"]: r for r in service.procedural_scorecard(db, judge_model="j")}
    assert rows["P"]["median_verts"] is None
    assert rows["P"]["median_verts_error"].startswith(
        f"commission attempt {bad.id}: unreadable mesh_stats_json"
    )
    assert rows["Q"]["median_verts"] == 9 and "median_verts_error" not in rows["Q"]
    assert any(
        r.levelname == "ERROR" and f"commission attempt {bad.id}" in r.getMessage()
        for r in caplog.records
    )
