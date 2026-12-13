"""Exact values for `service._representative_source_by_generator`.

Nothing read the map on known rows, so which output's source wins (the first non-empty one) and
the skip of an empty source could change unseen. The whole map is compared on a private
database.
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


def test_the_first_non_empty_source_per_generator(db):
    t = task(db, cat(db, "plants"))
    a = gen(db, "a")
    b = gen(db, "b")
    c = gen(db, "c")
    gen(db, "no-outputs")
    out(db, t, a, source="")
    out(db, t, a, source="api:first")
    out(db, t, a, source="api:second")
    out(db, t, b, source="recon:only")
    out(db, t, c, source="")
    db.commit()
    assert service._representative_source_by_generator(db) == {
        a.id: "api:first",
        b.id: "recon:only",
    }
