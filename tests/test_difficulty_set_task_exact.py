"""`difficulty.set_task_difficulty`, pinned to exact values (nightly mutation survivors, #195).

test_difficulty_assign.py reads back only `row.tier`, so the stored rationale (passed, or left
to its "" default) was never compared, and its refusals were matched by type alone. This file
reads every column back from the database, counts commits, and compares each refusal's full
message beside a call that succeeds.

A private in-memory database per test, so the database holds only what the test made.
"""

from __future__ import annotations

import pytest
from sqlalchemy import event, select

from app.difficulty import set_task_difficulty
from app.models import Category, Task, TaskDifficulty
from tests._service_db import close_db, new_db


@pytest.fixture
def db():
    session = new_db()
    session.autoflush = False  # as app.database.SessionLocal
    session.commits = 0

    @event.listens_for(session, "after_commit")
    def _count(_s):
        session.commits += 1

    try:
        yield session
    finally:
        close_db(session)


def _task(db) -> int:
    cat = Category(slug="c", name="C")
    db.add(cat)
    db.flush()
    t = Task(category_id=cat.id, title="Rosa — t", prompt="p")
    db.add(t)
    db.flush()
    db.commit()
    db.commits = 0
    return t.id


def _stored(db) -> list[tuple[int, str, str]]:
    db.expire_all()
    rows = db.execute(select(TaskDifficulty).order_by(TaskDifficulty.id)).scalars()
    return [(r.task_id, r.tier, r.rationale) for r in rows]


def test_insert_stores_tier_and_rationale_and_commits_once(db):
    tid = _task(db)
    row = set_task_difficulty(db, tid, "moderate", "dense whorls")
    assert (row.task_id, row.tier, row.rationale) == (tid, "moderate", "dense whorls")
    assert db.commits == 1
    assert _stored(db) == [(tid, "moderate", "dense whorls")]


def test_rationale_defaults_to_empty(db):
    tid = _task(db)
    row = set_task_difficulty(db, tid, "easy")
    assert row.rationale == ""
    assert _stored(db) == [(tid, "easy", "")]


def test_reassigning_updates_the_one_row_in_place(db):
    tid = _task(db)
    first = set_task_difficulty(db, tid, "easy", "open canopy")
    first_id = first.id
    second = set_task_difficulty(db, tid, "hard", "occlusion")
    assert second.id == first_id
    assert db.commits == 2
    assert _stored(db) == [(tid, "hard", "occlusion")]
    # re-assigning with no rationale clears the old one rather than keeping it
    set_task_difficulty(db, tid, "moderate")
    assert _stored(db) == [(tid, "moderate", "")]


def test_commit_false_leaves_the_row_pending(db):
    tid = _task(db)
    row = set_task_difficulty(db, tid, "hard", "why", commit=False)
    assert db.commits == 0
    assert row in db.new  # added, not yet flushed or committed
    db.rollback()
    assert _stored(db) == []
    # and with the default, the same call is committed
    set_task_difficulty(db, tid, "hard", "why")
    assert db.commits == 1
    assert _stored(db) == [(tid, "hard", "why")]


def test_an_unknown_tier_is_refused_with_the_valid_set(db):
    tid = _task(db)
    with pytest.raises(ValueError) as exc:
        set_task_difficulty(db, tid, "extreme", "")
    assert str(exc.value) == "tier must be one of ('easy', 'moderate', 'hard'), got 'extreme'"
    assert _stored(db) == []
    assert db.commits == 0
    # positive control: a valid tier for the same task is stored
    set_task_difficulty(db, tid, "hard", "")
    assert _stored(db) == [(tid, "hard", "")]


def test_an_unknown_task_is_refused_by_id(db):
    tid = _task(db)
    missing = tid + 1000
    with pytest.raises(ValueError) as exc:
        set_task_difficulty(db, missing, "easy", "")
    assert str(exc.value) == f"no task with id {missing}"
    assert _stored(db) == []
    # positive control: the existing task is accepted
    set_task_difficulty(db, tid, "easy", "")
    assert _stored(db) == [(tid, "easy", "")]
