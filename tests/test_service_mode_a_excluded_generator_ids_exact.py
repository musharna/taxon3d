"""Exact values for `service.mode_a_excluded_generator_ids`, the union of the three Mode-A
exclusions.

Nothing compared the set with its three parts on rows where each part holds a different
generator, so an intersection or a dropped part could pass. This does, on a private database.
"""

from __future__ import annotations

import json

import pytest

from app import config, service
from tests._service_db import cat, close_db, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_the_union_of_scans_untextured_and_hidden(db, monkeypatch):
    t = task(db, cat(db, "plants"))
    scan = gen(db, "scan")
    flat = gen(db, "flat")
    hidden = gen(db, "hidden")
    shown = gen(db, "shown")
    out(db, t, scan, source="crops3d")
    out(db, t, flat, meta_json=json.dumps({"untextured": True}))
    out(db, t, hidden)
    out(db, t, shown)
    db.commit()
    monkeypatch.setattr(config, "APP_HIDDEN_GENERATOR_SLUGS", frozenset({"hidden"}))
    monkeypatch.setattr(config, "APP_HIDDEN_SOURCES", frozenset())
    monkeypatch.setattr(config, "APP_HIDDEN_PARADIGMS", frozenset())
    assert service.mode_a_excluded_generator_ids(db) == {scan.id, flat.id, hidden.id}
