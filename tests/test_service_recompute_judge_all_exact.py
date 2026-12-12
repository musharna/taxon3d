"""Exact values for `service.recompute_judge_all`, the admin refit of every VLM-judge board.

Its tests read a board after a real refit, so which scopes it refits (each criterion's global
board, then each kingdom that has categories, in order), the view and category set handed to
each, the `commit=False` on every inner call with one commit at the end, the default view and
the returned summary could change unseen. Both inner refits are recorders here, and the call log
is compared whole.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import service
from app.models import Category
from tests._service_db import cat, close_db, crit, new_db


@pytest.fixture
def db():
    session = new_db()
    yield session
    close_db(session)


def _record(monkeypatch, db):
    log = []

    def scope(db_, criterion, view_condition, commit=True):
        assert db_ is db
        log.append(("global", criterion.slug, view_condition, commit))
        db.add(Category(slug=f"made-{len(log)}", name="x"))  # uncommitted work for the commit

    def kingdom_scope(db_, criterion, kingdom, view_condition, category_ids, *, commit=False):
        assert db_ is db
        log.append(("kingdom", criterion.slug, kingdom, view_condition, category_ids, commit))

    monkeypatch.setattr(service, "recompute_judge_scope", scope)
    monkeypatch.setattr(service, "recompute_kingdom_judge_scope", kingdom_scope)
    return log


def test_refits_every_criterion_and_every_mapped_kingdom_then_commits(db, monkeypatch):
    plants, synth, animals = cat(db, "plants"), cat(db, "synthetic-plants"), cat(db, "animals")
    cat(db, "other")
    crit(db, "overall")
    crit(db, "shape")
    db.commit()
    log = _record(monkeypatch, db)
    assert service.recompute_judge_all(db, "single") == {
        "status": "ok",
        "view_condition": "single",
        "criteria": 2,
    }
    assert log == [
        ("global", "overall", "single", False),
        ("kingdom", "overall", "plants", "single", {plants.id, synth.id}, False),
        ("kingdom", "overall", "animals", "single", {animals.id}, False),
        ("global", "shape", "single", False),
        ("kingdom", "shape", "plants", "single", {plants.id, synth.id}, False),
        ("kingdom", "shape", "animals", "single", {animals.id}, False),
    ]
    db.rollback()
    assert sorted(db.execute(select(Category.slug)).scalars()) == [
        "animals",
        "made-1",
        "made-4",
        "other",
        "plants",
        "synthetic-plants",
    ]


def test_the_default_view_is_multi4_and_no_criteria_is_zero(db, monkeypatch):
    log = _record(monkeypatch, db)
    assert service.recompute_judge_all(db) == {
        "status": "ok",
        "view_condition": "multi4",
        "criteria": 0,
    }
    assert log == []
    crit(db, "overall")
    db.commit()
    assert service.recompute_judge_all(db) == {
        "status": "ok",
        "view_condition": "multi4",
        "criteria": 1,
    }
    assert log == [("global", "overall", "multi4", False)]
