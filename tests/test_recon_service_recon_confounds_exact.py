"""Exact values for `recon_service.recon_confounds`, the pinned scoring confounds of a task.

The first ok Metric among this task's non-gold outputs gives all four confounds; gold, errored
and unscored outputs and other tasks' outputs are passed over, and a task with no ok Metric (or
no outputs) is None. The whole returned dict is compared with a literal.
"""

from __future__ import annotations

import pytest

from app import recon_service
from tests._recon_db import metric
from tests._service_db import cat, close_db, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _pins(n, tau, version, gt_hash):
    return dict(point_count=n, tau=tau, scorer_version=version, gt_version_hash=gt_hash)


def test_first_ok_metric_of_this_tasks_non_gold_outputs(db):
    c = cat(db, "plants")
    other, t = task(db, c, "Other"), task(db, c, "T")
    g = gen(db, "g1")
    metric(db, out(db, other, g), status="ok", **_pins(1, 0.1, "other", "sha:other"))
    metric(db, out(db, t, g, is_gold=True), status="ok", **_pins(2, 0.2, "gold", "sha:gold"))
    out(db, t, g)  # unscored
    metric(db, out(db, t, g), status="error", **_pins(3, 0.3, "err", "sha:err"))
    metric(db, out(db, t, g), status="ok", **_pins(30000, 0.05, "unit_bbox_chamfer", "sha:ok"))
    metric(db, out(db, t, g), status="ok", **_pins(5, 0.5, "later", "sha:later"))
    db.commit()

    assert recon_service.recon_confounds(db, t.id) == {
        "point_count": 30000,
        "tau": 0.05,
        "scorer_version": "unit_bbox_chamfer",
        "gt_version_hash": "sha:ok",
    }


def test_no_ok_metric_is_none(db):
    c = cat(db, "plants")
    t, empty = task(db, c, "T"), task(db, c, "Empty")
    g = gen(db, "g1")
    out(db, t, g)
    metric(db, out(db, t, g), status="error", **_pins(3, 0.3, "err", "sha:err"))
    metric(db, out(db, t, g, is_gold=True), status="ok", **_pins(2, 0.2, "gold", "sha:gold"))
    db.commit()
    assert recon_service.recon_confounds(db, t.id) is None
    assert recon_service.recon_confounds(db, empty.id) is None
    # Positive control: one ok non-gold metric on the same task is read.
    metric(db, out(db, t, g), status="ok", **_pins(9, 0.9, "v", "sha:v"))
    db.commit()
    assert recon_service.recon_confounds(db, t.id) == {
        "point_count": 9,
        "tau": 0.9,
        "scorer_version": "v",
        "gt_version_hash": "sha:v",
    }
