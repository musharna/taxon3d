"""Exact values for `service.untextured_generator_ids`, the geometry-only half of the Mode-A
exclusion.

Nothing read the set it returns, so the all-outputs rule (one textured output keeps a generator
in), the gold-output filter and the flag it reads could change unseen. Each test compares the
whole set on a private in-memory database.
"""

from __future__ import annotations

import json

import pytest

from app import service
from tests._service_db import cat, close_db, gen, new_db, out, task

FLAT = json.dumps({"untextured": True})


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_only_generators_whose_every_non_gold_output_is_flagged(db):
    t = task(db, cat(db, "plants"))
    all_flat = gen(db, "all-flat")
    one_textured = gen(db, "one-textured")
    gold_textured = gen(db, "gold-textured")
    textured = gen(db, "textured")
    gold_only = gen(db, "gold-only")
    out(db, t, all_flat, meta_json=FLAT)
    out(db, t, all_flat, meta_json=FLAT)
    out(db, t, one_textured, meta_json=FLAT)
    out(db, t, one_textured, meta_json="{}")
    # The textured output first: a tally that kept only the last output would drop it.
    textured_first = gen(db, "textured-first")
    out(db, t, textured_first, meta_json="{}")
    out(db, t, textured_first, meta_json=FLAT)
    # A textured gold output does not count: the votable outputs are all flat.
    out(db, t, gold_textured, meta_json=FLAT)
    out(db, t, gold_textured, meta_json="{}", is_gold=True)
    out(db, t, textured, meta_json=json.dumps({"untextured": False}))
    out(db, t, gold_only, meta_json=FLAT, is_gold=True)
    db.commit()
    assert service.untextured_generator_ids(db) == {all_flat.id, gold_textured.id}


def test_no_outputs_is_the_empty_set(db):
    gen(db, "empty")
    db.commit()
    assert service.untextured_generator_ids(db) == set()
