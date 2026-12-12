"""`commission.existing_pairs` and `commission.failed_pairs`: which (model, task) cells a commission
run has already measured under a protocol, and which of those it should measure again.

`existing_pairs`'s tests always named a protocol, so mutmut (#195) left its default unchecked (2 of
its 5 mutants survived), and `failed_pairs`'s one test had rows under a single protocol, so dropping
its protocol filter survived too. Each test gets a private in-memory database (the suite's shared
one holds commission rows other modules commit) and compares the whole returned set with a
literal. Attempt rows are written directly, with task ids that need no task row: no foreign-key
pragma is set on this engine.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import commission
from app.models import Base, CommissionAttempt


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def _attempt(db, model_id, task_id, *, protocol="repair", status="ok"):
    db.add(CommissionAttempt(model_id=model_id, task_id=task_id, protocol=protocol, status=status))
    db.flush()


# --- existing_pairs --------------------------------------------------------------------------


def test_existing_pairs_are_the_cells_measured_under_the_protocol_whatever_their_status(db):
    _attempt(db, "a/m", 1, status="ok")
    _attempt(db, "a/m", 2, status="script_error")
    _attempt(db, "b/m", 1, protocol="legacy", status="error")
    _attempt(db, "c/m", 3, protocol="lift", status="ok")

    assert commission.existing_pairs(db) == {("a/m", 1), ("a/m", 2)}  # default: "repair"
    assert commission.existing_pairs(db, "legacy") == {("b/m", 1)}
    assert commission.existing_pairs(db, protocol="lift") == {("c/m", 3)}
    assert commission.existing_pairs(db, "none-such") == set()


# --- failed_pairs ----------------------------------------------------------------------------


def test_failed_pairs_are_the_cells_under_the_protocol_that_did_not_end_ok(db):
    _attempt(db, "a/m", 1, status="ok")
    _attempt(db, "a/m", 2, status="script_error")
    _attempt(db, "b/m", 1, status="invalid_mesh")
    _attempt(db, "b/m", 2, status="timeout")
    _attempt(db, "c/m", 1, protocol="legacy", status="error")
    _attempt(db, "c/m", 2, protocol="legacy", status="ok")

    assert commission.failed_pairs(db, "repair") == {("a/m", 2), ("b/m", 1), ("b/m", 2)}
    assert commission.failed_pairs(db, "legacy") == {("c/m", 1)}
    assert commission.failed_pairs(db, "lift") == set()
