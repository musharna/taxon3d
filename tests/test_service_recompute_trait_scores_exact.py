"""Exact values for `service.recompute_trait_scores`, which writes each output's botanical
accuracy (Mode C).

No test read the rows it writes whole, so the judge-model filter and its default, which verdicts
are scored (an accepted class, not `not_assessable`, assessable on the model's scope), the
accuracy's numerator and denominator, `n_total`, the update of an existing row, the commit and
the returned count could change unseen. Every `TraitScore` row is compared whole on a private
in-memory database; `is_assessable` is a recorder where its arguments are pinned.
"""

from __future__ import annotations

import pytest

from app import judge, service
from app.models import ModelScope, TraitCalibration, TraitScore
from tests._service_db import cat, close_db, gen, new_db, out, task
from tests._service_trait_rows import rubric, verdict


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _rows(db):
    return sorted(
        (r.output_id, r.botanical_accuracy, r.n_scored, r.n_total, r.judge_model)
        for r in db.query(TraitScore).all()
    )


def _seed(db):
    t = task(db, cat(db, "plants"))
    g = gen(db, "g")
    o1, o2, o3, o4 = (out(db, t, g) for _ in range(4))
    r = rubric(db, t)
    for cls, ok in (("color", True), ("organ_shape", True), ("habit", False)):
        db.add(TraitCalibration(trait_class=cls, kappa=0.7, n=30, accepted=ok))
    # o1: 3 scored of 5 (one unaccepted class, one VLM abstention), 2 correct.
    verdict(db, o1, r, "petal_color", "color", "present_correct")
    verdict(db, o1, r, "leaf_shape", "organ_shape", "present_correct")
    verdict(db, o1, r, "fruit_color", "color", "absent")
    verdict(db, o1, r, "habit", "habit", "present_correct")
    verdict(db, o1, r, "bark_color", "color", "not_assessable")
    # o2: nothing scoreable -> accuracy None, n_scored 0, n_total 1.
    verdict(db, o2, r, "habit", "habit", "present_wrong")
    # o3: another judge's verdicts only -> no row for judge-a.
    verdict(db, o3, r, "petal_color", "color", "present_correct", judge="judge-b")
    # o4: one correct of one; judge-b's verdict on it must not be mixed in.
    verdict(db, o4, r, "petal_color", "color", "present_correct")
    verdict(db, o4, r, "leaf_shape", "organ_shape", "absent", judge="judge-b")
    db.commit()
    return o1.id, o2.id, o3.id, o4.id


def test_every_row_whole_and_committed(db):
    o1, o2, o3, o4 = _seed(db)
    db.add(TraitScore(output_id=o4, botanical_accuracy=0.1, n_scored=9, n_total=9, judge_model="x"))
    db.commit()
    assert service.recompute_trait_scores(db, judge_model="judge-a") == {"outputs": 3}
    db.rollback()
    assert _rows(db) == [
        (o1, 2 / 3, 3, 5, "judge-a"),
        (o2, None, 0, 1, "judge-a"),
        (o4, 1.0, 1, 1, "judge-a"),
    ]
    assert db.query(TraitScore).count() == 3


def test_defaults_to_the_configured_judge(db, monkeypatch):
    o1, o2, o3, o4 = _seed(db)
    monkeypatch.setattr(judge, "JUDGE_MODEL", "judge-b")
    assert service.recompute_trait_scores(db) == {"outputs": 2}
    assert _rows(db) == [(o3, 1.0, 1, 1, "judge-b"), (o4, 0.0, 1, 1, "judge-b")]


def test_the_scope_gate_and_its_arguments(db, monkeypatch):
    o1, o2, o3, o4 = _seed(db)
    db.add(ModelScope(output_id=o1, judge_model="s", is_plant=True, parts_json='["fruit"]'))
    db.commit()
    calls = []

    def fake(scope, trait):
        calls.append((scope, trait))
        return trait["key"] != "petal_color"

    monkeypatch.setattr(service, "is_assessable", fake)
    assert service.recompute_trait_scores(db, judge_model="judge-a") == {"outputs": 3}
    assert _rows(db) == [
        (o1, 0.5, 2, 5, "judge-a"),
        (o2, None, 0, 1, "judge-a"),
        (o4, None, 0, 1, "judge-a"),
    ]
    fruit = {"is_plant": True, "visible_parts": ["fruit"]}
    assert calls == [
        (fruit, {"key": "petal_color", "trait_class": "color"}),
        (fruit, {"key": "leaf_shape", "trait_class": "organ_shape"}),
        (fruit, {"key": "fruit_color", "trait_class": "color"}),
        (None, {"key": "petal_color", "trait_class": "color"}),
    ]


def test_real_scope_gate_on_a_non_plant(db):
    o1, o2, o3, o4 = _seed(db)
    db.add(ModelScope(output_id=o1, judge_model="s", is_plant=False, parts_json="[]"))
    db.commit()
    service.recompute_trait_scores(db, judge_model="judge-a")
    assert _rows(db)[0] == (o1, None, 0, 5, "judge-a")
