"""`difficulty.materialize_task_difficulty`, pinned to exact values (nightly mutation survivors,
#195).

test_difficulty_materialize.py runs on the shared database, so it can only say the count is
`>= 3` and that one skipped pair is *in* the list; it never reads the stored rationale, the
`taxa` count, or whether anything was committed. Here a private in-memory database holds only
what the test made, so the whole returned dict and every stored row are compared, and commits
are counted. The uncovered task is made FIRST, so a skip that ended the loop instead of moving
past it would drop the covered tasks after it.
"""

from __future__ import annotations

import pytest
from sqlalchemy import event, select

from app.difficulty import materialize_task_difficulty
from app.models import Category, Task, TaskDifficulty, TaxonDifficulty
from tests._service_db import close_db, new_db


@pytest.fixture
def db():
    session = new_db()
    session.autoflush = False  # as app.database.SessionLocal: only an explicit flush shows rows
    session.commits = 0

    @event.listens_for(session, "after_commit")
    def _count(_s):
        session.commits += 1

    try:
        yield session
    finally:
        close_db(session)


def _seed(db) -> dict[str, int]:
    cat = Category(slug="c", name="C")
    db.add(cat)
    db.flush()
    ids = {}
    for key, title in [
        ("cucumis", "Cucumis sativus — single-image → 3D reconstruction"),  # no taxon row
        ("rosa_recon", "Rosa — single-image → 3D reconstruction"),
        ("zea", "Zea mays — botanical plausibility"),
        ("rosa_bot", "Rosa — botanical plausibility"),
    ]:
        t = Task(category_id=cat.id, title=title, prompt="p")
        db.add(t)
        db.flush()
        ids[key] = t.id
    db.add_all(
        [
            TaxonDifficulty(species_slug="rosa", tier="hard"),
            TaxonDifficulty(species_slug="zea_mays", tier="moderate"),
            TaxonDifficulty(species_slug="unused", tier="easy"),  # counts in taxa, no task
        ]
    )
    db.commit()
    db.commits = 0
    return ids


def _stored(db) -> list[tuple[int, str, str]]:
    rows = db.execute(select(TaskDifficulty).order_by(TaskDifficulty.task_id)).scalars()
    return [(r.task_id, r.tier, r.rationale) for r in rows]


def _expected_rows(ids):
    return [
        (ids["rosa_recon"], "hard", "taxon rosa: hard (see TaxonDifficulty)"),
        (ids["zea"], "moderate", "taxon zea_mays: moderate (see TaxonDifficulty)"),
        (ids["rosa_bot"], "hard", "taxon rosa: hard (see TaxonDifficulty)"),
    ]


def test_projects_each_taxon_onto_its_tasks_and_commits_once(db):
    ids = _seed(db)
    res = materialize_task_difficulty(db)
    assert res == {
        "materialized": 3,
        "skipped": [(ids["cucumis"], "cucumis_sativus")],
        "taxa": 3,
    }
    assert db.commits == 1
    db.expire_all()
    assert _stored(db) == _expected_rows(ids)


def test_commit_false_flushes_without_committing(db):
    ids = _seed(db)
    res = materialize_task_difficulty(db, commit=False)
    assert res["materialized"] == 3
    assert db.commits == 0
    assert _stored(db) == _expected_rows(ids)  # visible in this session: flushed
    db.rollback()
    assert _stored(db) == []  # and not committed


def test_rerun_is_idempotent(db):
    ids = _seed(db)
    first = materialize_task_difficulty(db)
    second = materialize_task_difficulty(db)
    assert second == first
    assert db.commits == 2
    db.expire_all()
    assert _stored(db) == _expected_rows(ids)


def test_an_empty_database_materializes_nothing(db):
    assert materialize_task_difficulty(db) == {"materialized": 0, "skipped": [], "taxa": 0}
    assert db.commits == 1
    assert _stored(db) == []
