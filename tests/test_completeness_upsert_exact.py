"""`completeness.upsert_completeness`, pinned to exact values (nightly mutation survivors, #195).

test_completeness_persistence.py reads back a category and a score through service rows. This
reads every column the function writes, the row it returns, and that a second call rewrites the
same row rather than adding one. Each test gets a private in-memory database so the row count is
exact.
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.completeness import upsert_completeness
from app.models import Base, Category, Completeness, Generator, ModelOutput, Task


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = Session(engine)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _output(db, n=1) -> list[int]:
    cat = Category(slug="c", name="C")
    gen = Generator(slug="g", name="G", paradigm="")
    db.add_all([cat, gen])
    db.flush()
    task = Task(category_id=cat.id, title="t", prompt="p")
    db.add(task)
    db.flush()
    ids = []
    for i in range(n):
        out = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"{i}.glb")
        db.add(out)
        db.flush()
        ids.append(out.id)
    return ids


def _cols(row):
    return (
        row.output_id,
        row.category,
        row.score,
        row.checklist_json,
        row.judge_model,
        row.scorer_version,
    )


def test_the_first_call_adds_a_row_with_every_field_and_returns_it(db):
    (oid,) = _output(db)
    checklist = {"organs_present": [{"key": "axis", "status": "present"}], "note": "ok"}
    row = upsert_completeness(
        db,
        oid,
        category="partial-organism",
        score=0.5,
        checklist=checklist,
        judge_model="judge-x",
        scorer_version="v7",
    )
    db.commit()
    stored = db.query(Completeness).all()
    assert stored == [row]
    assert _cols(row) == (oid, "partial-organism", 0.5, json.dumps(checklist), "judge-x", "v7")
    assert json.loads(row.checklist_json) == checklist


def test_a_second_call_rewrites_the_same_row(db):
    a, b = _output(db, 2)
    first = upsert_completeness(
        db,
        a,
        category="fragment",
        score=0.0,
        checklist={"note": "blob"},
        judge_model="m1",
        scorer_version="v1",
    )
    other = upsert_completeness(
        db,
        b,
        category="complete",
        score=1.0,
        checklist={"note": "b"},
        judge_model="m1",
        scorer_version="v1",
    )
    db.commit()
    first_id = first.id
    again = upsert_completeness(
        db,
        a,
        category="complete",
        score=None,
        checklist={"note": "redo"},
        judge_model="m2",
        scorer_version="v2",
    )
    db.commit()
    assert again is first
    assert again.id == first_id
    assert db.query(Completeness).count() == 2
    assert _cols(again) == (a, "complete", None, '{"note": "redo"}', "m2", "v2")
    # the other output's row is untouched
    assert _cols(other) == (b, "complete", 1.0, '{"note": "b"}', "m1", "v1")
