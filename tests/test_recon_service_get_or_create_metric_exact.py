"""Exact values for `recon_service._get_or_create_metric`, the Metric upsert's lookup half.

An output that already has a Metric gets that row back (no second row); one that has none gets a
new row for its own output id, already flushed so it has a primary key before any commit.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import recon_service
from app.models import Metric
from tests._recon_db import metric
from tests._service_db import cat, close_db, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_existing_row_is_returned_and_a_missing_one_is_created_and_flushed(db):
    t = task(db, cat(db, "plants"))
    g = gen(db, "g1")
    o1, o2, o3 = out(db, t, g), out(db, t, g), out(db, t, g)
    m2 = metric(db, o2, chamfer=0.5)
    m3 = metric(db, o3, chamfer=0.7)
    db.commit()

    assert recon_service._get_or_create_metric(db, o3.id) is m3
    assert recon_service._get_or_create_metric(db, o2.id) is m2

    new = recon_service._get_or_create_metric(db, o1.id)
    assert new.id is not None  # flushed: it has a key before any commit
    assert new.output_id == o1.id
    assert new.chamfer is None
    assert new in db
    rows = db.execute(select(Metric.output_id, Metric.chamfer).order_by(Metric.output_id)).all()
    assert rows == [(o1.id, None), (o2.id, 0.5), (o3.id, 0.7)]

    # Asked again, the new row is found, not duplicated.
    assert recon_service._get_or_create_metric(db, o1.id) is new
    assert db.execute(select(Metric.id)).all().__len__() == 3
