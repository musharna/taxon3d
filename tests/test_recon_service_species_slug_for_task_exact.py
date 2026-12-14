"""Exact values for `recon_service.species_slug_for_task`, the GT-bundle key a recon task scores by.

A task with a ReconTask row returns that row's slug, and only its own: another task's binding
beside it must not be read. A task with no row returns None (it is not a Mode-B benchmark).
"""

from __future__ import annotations

import pytest

from app import recon_service
from tests._recon_db import recon
from tests._service_db import cat, close_db, new_db, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_each_task_reads_its_own_slug_and_an_unbound_task_reads_none(db):
    c = cat(db, "plants")
    ta, tb, tc = task(db, c, "A"), task(db, c, "B"), task(db, c, "C")
    # Stored in reverse task order, so a lookup that ignored task_id would read tb's row first.
    recon(db, tb, "zea_mays")
    recon(db, ta, "arabidopsis")
    db.commit()

    assert recon_service.species_slug_for_task(db, ta.id) == "arabidopsis"
    assert recon_service.species_slug_for_task(db, tb.id) == "zea_mays"
    assert recon_service.species_slug_for_task(db, tc.id) is None
    assert recon_service.species_slug_for_task(db, 9999) is None
