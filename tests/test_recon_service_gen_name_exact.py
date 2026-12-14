"""Exact values for `recon_service._gen_name`, the generator label on every recon board.

A name in the passed map wins (even an empty one) and the full-table name scan is not run again;
a generator the map does not hold falls back to its row's own name, and a generator with no row
to its id as text. With no map passed, the scan runs once. `generator_display_names` is a
recorder here so its calls can be counted.
"""

from __future__ import annotations

import pytest

from app import recon_service
from tests._service_db import close_db, gen, new_db


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


@pytest.fixture
def scans(monkeypatch):
    log = []

    def fake(db):
        log.append(db)
        return {1: "Scanned One"}

    monkeypatch.setattr(recon_service, "generator_display_names", fake)
    return log


def test_passed_map_wins_then_the_row_name_then_the_id(db, scans):
    g1 = gen(db, "g1", "Row One")
    g2 = gen(db, "g2", "Row Two")
    db.commit()
    names = {g1.id: "Mapped One", 77: ""}

    assert recon_service._gen_name(db, g1.id, names) == "Mapped One"
    assert recon_service._gen_name(db, 77, names) == ""  # empty is a name, not a miss
    assert recon_service._gen_name(db, g2.id, names) == "Row Two"
    assert recon_service._gen_name(db, 4242, names) == "4242"
    assert scans == []


def test_without_a_map_the_names_are_scanned(db, scans):
    g1 = gen(db, "g1", "Row One")
    g2 = gen(db, "g2", "Row Two")
    db.commit()
    assert g1.id == 1
    assert recon_service._gen_name(db, g1.id) == "Scanned One"
    assert scans == [db]
    assert recon_service._gen_name(db, g2.id) == "Row Two"
    assert recon_service._gen_name(db, 999) == "999"
    assert scans == [db, db, db]
