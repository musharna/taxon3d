"""Exact values for `service.reference_scan_generator_ids`, the GT-scan half of the Mode-A
exclusion.

Nothing read the set it returns on a database of known rows, so which column is read and which
generators land in the set could change unseen. Each test builds its rows on a private in-memory
database and compares the whole set.
"""

from __future__ import annotations

import pytest

from app import service
from tests._service_db import cat, close_db, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_only_generators_with_a_reference_scan_output(db):
    t = task(db, cat(db, "plants"))
    scan = gen(db, "scan")
    mixed = gen(db, "mixed")
    model = gen(db, "model")
    out(db, t, scan, source="Plant3D-salk")
    out(db, t, mixed, source="api:fal")
    out(db, t, mixed, source="crops3d")
    out(db, t, model, source="api:fal")
    out(db, t, model, source="bio3d-arena")
    db.commit()
    assert service.reference_scan_generator_ids(db) == {scan.id, mixed.id}


def test_no_scan_outputs_is_the_empty_set(db):
    t = task(db, cat(db, "plants"))
    out(db, t, gen(db, "model"), source="api:fal")
    db.commit()
    assert service.reference_scan_generator_ids(db) == set()
