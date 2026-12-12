"""`completeness.applicable_output_ids`, pinned to exact values (nightly mutation survivors, #195).

No test called it directly; it was reached only through the admission gate's tests, which assert
on the gate's verdicts rather than on this set. It reads every task in the database and returns
the output ids `enumerate_completeness_work` would score, so it runs here on a private in-memory
database with the seed of test_completeness_enumerate_exact, where every task, kept output and
skipped output is known, and the whole set is compared.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.completeness import applicable_output_ids
from app.models import Base
from tests.test_completeness_enumerate_exact import _seed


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


def test_applicable_output_ids_is_every_task_s_work(db):
    ids, (k1, k2, k3) = _seed(db)
    assert applicable_output_ids(db) == {k1, k2, k3}


def test_applicable_output_ids_of_an_empty_database_is_empty(db):
    assert applicable_output_ids(db) == set()
