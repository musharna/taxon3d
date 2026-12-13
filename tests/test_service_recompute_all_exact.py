"""Exact values for `service.recompute_all`, the `/admin/recompute` sweep.

Its tests read `status` and a score after a run on the shared database, so the scopes it
refits (global plus each category per criterion, plus each kingdom that has categories), the
`commit=False` each refit is told, the one commit at the end and the counts returned could
change unseen. Both refits are recorders here; the call log and the result are compared whole.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import service
from app.models import Generator
from tests._service_db import cat, close_db, crit, gen, new_db


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _recorders(monkeypatch):
    log = []

    def fake_scope(db, criterion, category_id, commit=True):
        log.append(("scope", db, criterion.slug, category_id, commit))
        if len(log) == 1:
            gen(db, "written-during-the-sweep")  # left for the sweep's own commit
        return {}

    def fake_kingdom(db, criterion, kingdom, category_ids, *, commit=False):
        log.append(("kingdom", db, criterion.slug, kingdom, category_ids, commit))
        return {}

    monkeypatch.setattr(service, "recompute_scope", fake_scope)
    monkeypatch.setattr(service, "recompute_kingdom_scope", fake_kingdom)
    return log


def test_every_scope_once_then_one_commit(db, monkeypatch):
    crit(db, "overall")
    crit(db, "realism")
    plants = cat(db, "plants")
    synth = cat(db, "synthetic-plants")
    animals = cat(db, "animals")
    db.commit()
    log = _recorders(monkeypatch)

    assert service.recompute_all(db) == {
        "status": "ok",
        "scopes": 12,
        "criteria": 2,
        "categories": 3,
    }
    k_plants = {plants.id, synth.id}
    assert log == [
        ("scope", db, "overall", None, False),
        ("scope", db, "overall", plants.id, False),
        ("scope", db, "overall", synth.id, False),
        ("scope", db, "overall", animals.id, False),
        ("kingdom", db, "overall", "plants", k_plants, False),
        # fungi has no category here, so it is skipped
        ("kingdom", db, "overall", "animals", {animals.id}, False),
        ("scope", db, "realism", None, False),
        ("scope", db, "realism", plants.id, False),
        ("scope", db, "realism", synth.id, False),
        ("scope", db, "realism", animals.id, False),
        ("kingdom", db, "realism", "plants", k_plants, False),
        ("kingdom", db, "realism", "animals", {animals.id}, False),
    ]
    db.rollback()
    assert db.execute(select(Generator.slug)).scalars().all() == ["written-during-the-sweep"]


def test_no_criteria_refits_nothing_and_still_commits(db, monkeypatch):
    cat(db, "plants")
    db.commit()
    log = _recorders(monkeypatch)
    gen(db, "pending")
    assert service.recompute_all(db) == {
        "status": "ok",
        "scopes": 0,
        "criteria": 0,
        "categories": 1,
    }
    assert log == []
    db.rollback()
    assert db.execute(select(Generator.slug)).scalars().all() == ["pending"]
