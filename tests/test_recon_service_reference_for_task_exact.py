"""Exact values for `recon_service.reference_for_task`, the panel shown beside a reconstruction.

An explicit exemplar output wins over the baked GT scan; a dangling exemplar id falls through to
the GT; the GT is shown only when its species slug is set and the baked GLB exists; anything else
(including a task that does not exist) is None. Each test compares the whole returned dict.
Storage is a fake whose URL is `/u/<path>`, and `gt_render.find_gt_glb` is a recorder, so no
asset directory or bucket is read.
"""

from __future__ import annotations

import pytest

from app import gt_render, recon_service
from tests._recon_db import FakeStorage, recon
from tests._service_db import cat, close_db, fk_off, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


@pytest.fixture
def gt(monkeypatch):
    """`find_gt_glb` with a baked GLB for arabidopsis only; returns the slugs it was asked for."""
    asked = []

    def fake(slug):
        asked.append(slug)
        return f"gt/{slug}.glb" if slug == "arabidopsis" else None

    monkeypatch.setattr(gt_render, "find_gt_glb", fake)
    monkeypatch.setattr(recon_service, "get_storage", lambda: FakeStorage())
    return asked


def test_an_exemplar_wins_over_the_gt_scan(db, gt):
    c = cat(db, "plants")
    t = task(db, c)
    recon(db, t, "arabidopsis")
    ex = out(db, t, gen(db, "g1"), asset_path="ex/rose.gltf", asset_format="gltf")
    t.reference_asset_id = ex.id
    db.commit()
    assert recon_service.reference_for_task(db, t.id) == {
        "url": "/u/ex/rose.gltf",
        "format": "gltf",
        "is_gt": False,
    }
    assert gt == []


def test_the_gt_scan_when_there_is_no_exemplar(db, gt):
    c = cat(db, "plants")
    ta, tb = task(db, c, "A"), task(db, c, "B")
    recon(db, tb, "zea_mays")  # another task's binding, stored first
    recon(db, ta, "arabidopsis")
    db.commit()
    assert recon_service.reference_for_task(db, ta.id) == {
        "url": "/u/gt/arabidopsis.glb",
        "format": "glb",
        "is_gt": True,
    }
    assert gt == ["arabidopsis"]
    # B's species has no baked GLB: nothing to show.
    assert recon_service.reference_for_task(db, tb.id) is None
    assert gt == ["arabidopsis", "zea_mays"]


def test_a_dangling_exemplar_falls_through_to_the_gt(db, gt):
    c = cat(db, "plants")
    t = task(db, c)
    recon(db, t, "arabidopsis")
    fk_off(db)
    t.reference_asset_id = 4242  # an output that is gone
    db.commit()
    assert recon_service.reference_for_task(db, t.id) == {
        "url": "/u/gt/arabidopsis.glb",
        "format": "glb",
        "is_gt": True,
    }


def test_an_empty_slug_is_not_looked_up_and_missing_tasks_are_none(db, gt):
    c = cat(db, "plants")
    t_empty, t_plain, t_ok = task(db, c), task(db, c), task(db, c)
    recon(db, t_empty, "")
    recon(db, t_ok, "arabidopsis")
    db.commit()
    assert recon_service.reference_for_task(db, t_empty.id) is None
    assert recon_service.reference_for_task(db, t_plain.id) is None
    assert recon_service.reference_for_task(db, 9999) is None
    assert gt == []
    # Positive control: a bound task with a baked scan is shown.
    assert recon_service.reference_for_task(db, t_ok.id)["is_gt"] is True
