"""app.spotlight.model_counts, pinned to the exact badge counts it returns (#195).

The spotlight index's "N models" badge was reached only through page tests that checked the
index rendered, so a mutmut run found 10 of the function's 32 mutants alive: the join
condition, the gold filter (dropped, flipped or turned into IS NULL), the GROUP BY and the
counted column could all change with no test failing. Every assertion here compares the
whole returned dict with a literal, on a private in-memory database and a registry of three
subjects built in the test.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import spotlight
from app.models import Base, Category, Generator, ModelOutput, Task

SPOTS = [
    {"slug": "alpha", "task_title": "Alpha plant"},
    {"slug": "beta", "task_title": "Beta plant"},
    {"slug": "gamma", "task_title": "Gamma plant"},
]


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    monkeypatch.setattr(spotlight, "SPOTLIGHTS", SPOTS)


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


def _seed(db, per_task: dict[str, tuple[int, int]]) -> None:
    """per_task: task title -> (non-gold outputs, gold outputs)."""
    cat = Category(slug="plants", name="Plants")
    gen = Generator(slug="g", name="G")
    db.add_all([cat, gen])
    db.flush()
    for title, (plain, gold) in per_task.items():
        task = Task(category_id=cat.id, title=title, prompt="p")
        db.add(task)
        db.flush()
        for i in range(plain + gold):
            db.add(
                ModelOutput(
                    task_id=task.id,
                    generator_id=gen.id,
                    asset_path=f"outputs/{task.id}-{i}.glb",
                    is_gold=i >= plain,
                )
            )
    db.flush()


def test_each_subject_counts_its_own_non_gold_outputs(db):
    """An unlisted task comes first with the most outputs, so a join that matched outputs to
    the wrong task, or a query that lost a filter, changes a count; gamma has only a gold
    output and is left out, as a subject with no outputs is."""
    _seed(
        db,
        {
            "Another subject": (5, 0),
            "Alpha plant": (3, 1),
            "Beta plant": (1, 2),
            "Gamma plant": (0, 1),
        },
    )
    assert spotlight.model_counts(db) == {"alpha": 3, "beta": 1}


def test_a_subject_with_only_gold_outputs_or_none_has_no_badge(db):
    _seed(db, {"Alpha plant": (0, 2), "Gamma plant": (2, 0)})
    assert spotlight.model_counts(db) == {"gamma": 2}


def test_an_empty_database_has_no_badges(db):
    assert spotlight.model_counts(db) == {}
    # positive control: one output gives one badge
    _seed(db, {"Beta plant": (1, 0)})
    assert spotlight.model_counts(db) == {"beta": 1}
