"""Exact values for `service.recompute_trait_calibration`, which writes the Mode-C kappa gate.

No test read the rows it writes at the gate's edges, so the judge-model filter and its default,
the scope map handed to the pairing, the kappa bar (0.6) and sample floor (20) with their `>=`,
the update of an existing row and the returned count could change unseen. The pairing and kappa
are recorders here where the numbers must sit exactly on an edge, and real in the last test;
every `TraitCalibration` row is compared whole on a private in-memory database.
"""

from __future__ import annotations

import pytest

from app import judge, service
from app.models import ModelScope, TraitCalibration
from tests._service_db import cat, close_db, gen, new_db, out, task
from tests._service_trait_rows import rubric, verdict


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _rows(db):
    return sorted(
        (r.trait_class, r.kappa, r.n, r.accepted) for r in db.query(TraitCalibration).all()
    )


def _seed(db):
    t = task(db, cat(db, "plants"))
    g = gen(db, "g")
    o1, o2 = out(db, t, g), out(db, t, g)
    r = rubric(db, t)
    verdict(db, o1, r, "leaf", "color", "present_correct", judge="judge-a")
    verdict(db, o1, r, "leaf", "color", "absent", judge="judge-b")
    verdict(db, o2, r, "habit", "habit", "present_wrong", judge="judge-a")
    db.commit()
    return o1.id, o2.id


def test_the_gate_edges_and_what_the_pairing_receives(db, monkeypatch):
    o1, o2 = _seed(db)
    db.add(TraitCalibration(trait_class="presence", kappa=0.1, n=3, accepted=True))
    db.commit()
    pair_calls = []
    by_class = {
        "color": (["x"] * 20, ["y"] * 20),  # k == 0.6, n == 20: accepted
        "habit": (["x"] * 20, ["y"] * 20),  # k just under the bar
        "organ_shape": (["x"] * 19, ["y"] * 19),  # n just under the floor
        "presence": (["x"] * 25, ["y"] * 25),  # k None; existing row rewritten
    }

    def fake_pairs(labels, stored, scope_by_output=None):
        pair_calls.append((list(labels), stored, scope_by_output))
        return by_class, {"ignored": 1}

    kappas = {"color": 0.6, "habit": 0.5999, "organ_shape": 0.9, "presence": None}
    kappa_calls = []

    def fake_kappa(h, m):
        cls = next(c for c, (hh, _mm) in by_class.items() if hh is h)
        kappa_calls.append((cls, len(h), len(m)))
        return kappas[cls]

    monkeypatch.setattr(service, "calibration_pairs_by_class", fake_pairs)
    monkeypatch.setattr(service, "cohens_kappa", fake_kappa)
    labels = iter([(o1, "leaf", "color", "absent")])
    assert service.recompute_trait_calibration(db, labels, judge_model="judge-a") == {"classes": 4}
    assert pair_calls == [
        (
            [(o1, "leaf", "color", "absent")],
            {(o1, "leaf"): "present_correct", (o2, "habit"): "present_wrong"},
            None,
        )
    ]
    assert kappa_calls == [
        ("color", 20, 20),
        ("habit", 20, 20),
        ("organ_shape", 19, 19),
        ("presence", 25, 25),
    ]
    db.rollback()  # what was written must have been committed
    assert _rows(db) == [
        ("color", 0.6, 20, True),
        ("habit", 0.5999, 20, False),
        ("organ_shape", 0.9, 19, False),
        ("presence", None, 25, False),
    ]
    assert db.query(TraitCalibration).count() == 4


def test_defaults_to_the_configured_judge_and_passes_scopes(db, monkeypatch):
    o1, o2 = _seed(db)
    db.add(ModelScope(output_id=o1, judge_model="any", is_plant=True, parts_json='["fruit"]'))
    db.commit()
    monkeypatch.setattr(judge, "JUDGE_MODEL", "judge-b")
    seen = []

    def fake_pairs(labels, stored, scope_by_output=None):
        seen.append((stored, scope_by_output))
        return {}, {}

    monkeypatch.setattr(service, "calibration_pairs_by_class", fake_pairs)
    assert service.recompute_trait_calibration(db, []) == {"classes": 0}
    assert seen == [
        ({(o1, "leaf"): "absent"}, {o1: {"is_plant": True, "visible_parts": ["fruit"]}})
    ]
    assert _rows(db) == []


def test_real_pairing_and_kappa(db):
    o1, o2 = _seed(db)
    labels = [(o1, "leaf", "color", "present_correct"), (o2, "habit", "habit", "present_wrong")]
    assert service.recompute_trait_calibration(db, labels, judge_model="judge-a") == {"classes": 2}
    # One agreeing pair per class: single-category perfect agreement is kappa 1.0, n=1.
    assert _rows(db) == [("color", 1.0, 1, False), ("habit", 1.0, 1, False)]
