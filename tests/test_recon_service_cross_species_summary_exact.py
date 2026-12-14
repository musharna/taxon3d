"""Exact values for `recon_service.cross_species_summary`, the /benchmark cross-species table.

One row per ReconTask whose task exists, in ReconTask order, carrying the task's title and the
four agreement fields under their table names; a binding whose task is gone is skipped and its
agreement never computed. `agreement` is a recorder returning distinct values per task, so each
field must come from its own key of its own task's result.
"""

from __future__ import annotations

import pytest

from app import recon_service
from app.models import ReconTask
from tests._recon_db import recon
from tests._service_db import cat, close_db, fk_off, new_db, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_one_row_per_bound_existing_task_with_its_own_agreement(db, monkeypatch):
    asked = []

    def fake_agreement(session, task_id):
        asked.append((session, task_id))
        return {
            "status": f"s{task_id}",
            "spearman": task_id / 10,
            "n": task_id + 100,
            "n_methods": task_id + 200,
            "rows": ["unused"],
        }

    monkeypatch.setattr(recon_service, "agreement", fake_agreement)
    c = cat(db, "plants")
    ta, tb = task(db, c, "Zea mays"), task(db, c, "Arabidopsis")
    task(db, c, "Demo")  # unbound
    recon(db, tb, "arabidopsis")
    fk_off(db)
    db.add(ReconTask(task_id=4242, species_slug="gone"))  # its task is gone; stored mid-list
    db.flush()
    recon(db, ta, "zea_mays")
    db.commit()

    assert recon_service.cross_species_summary(db) == [
        {
            "task_id": tb.id,
            "species": "Arabidopsis",
            "spearman": tb.id / 10,
            "n_common": tb.id + 100,
            "n_methods": tb.id + 200,
            "status": f"s{tb.id}",
        },
        {
            "task_id": ta.id,
            "species": "Zea mays",
            "spearman": ta.id / 10,
            "n_common": ta.id + 100,
            "n_methods": ta.id + 200,
            "status": f"s{ta.id}",
        },
    ]
    assert asked == [(db, tb.id), (db, ta.id)]  # never for the unbound task or the gone one


def test_no_bindings_is_an_empty_table(db):
    task(db, cat(db, "plants"))
    db.commit()
    assert recon_service.cross_species_summary(db) == []
