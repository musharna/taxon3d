"""Exact values for `recon_service.rescore_all`, the /admin/rescore batch.

One database holds every case the loop separates: gold outputs (never counted), non-mesh outputs
and mesh outputs of a task with no GT binding (skipped), an upper-case GLTF (a mesh), and recon
outputs whose scorer card is good or fails. The returned tally, the scorer's calls and the stored
rows are compared whole, and a rollback after the call shows each row was committed. The live
`score_output` is replaced by a recorder that fails, so a path that fell back to the default
scorer would show as a call there and never reach the network.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import recon_service
from app.models import Metric
from tests._recon_db import FakeStorage, recon
from tests._service_db import cat, close_db, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


@pytest.fixture
def live_calls(monkeypatch):
    log = []

    def no_network(*args, **kwargs):
        log.append(args)
        raise AssertionError("the live scorer was reached")

    monkeypatch.setattr(recon_service, "score_output", no_network)
    return log


def test_tally_calls_and_committed_rows_over_every_kind_of_output(db, monkeypatch, live_calls):
    paths = {f"o/{n}.glb": n.encode() for n in ("good", "bad", "upper", "gold", "demo")}
    monkeypatch.setattr(recon_service, "get_storage", lambda: FakeStorage(blobs=paths))
    c = cat(db, "plants")
    t_recon, t_demo = task(db, c, "recon"), task(db, c, "demo")
    recon(db, t_recon, "arabidopsis")
    g = gen(db, "g1")
    gold = out(db, t_recon, g, asset_path="o/gold.glb", is_gold=True)
    pdb = out(db, t_recon, g, asset_path="o/x.pdb", asset_format="pdb")
    good = out(db, t_recon, g, asset_path="o/good.glb")
    demo = out(db, t_demo, g, asset_path="o/demo.glb")  # a mesh with no GT binding
    bad = out(db, t_recon, g, asset_path="o/bad.glb")
    sdf = out(db, t_recon, g, asset_path="o/x.sdf", asset_format="sdf")
    upper = out(db, t_recon, g, asset_path="o/upper.glb", asset_format="GLTF")
    db.commit()

    calls = []

    def scorer(glb, slug):
        calls.append((glb, slug))
        if glb == b"bad":
            raise RuntimeError("bad mesh")
        return {"metrics": {"chamfer": len(calls) / 10}}

    result = recon_service.rescore_all(db, scorer=scorer)

    assert result == {"outputs": 6, "scored": 2, "errors": 1, "skipped": 3}
    assert calls == [(b"good", "arabidopsis"), (b"bad", "arabidopsis"), (b"upper", "arabidopsis")]
    assert live_calls == []
    db.rollback()  # every row was committed as it was written
    rows = db.execute(
        select(Metric.output_id, Metric.status, Metric.chamfer, Metric.detail).order_by(
            Metric.output_id
        )
    ).all()
    assert rows == [
        (good.id, "ok", 0.1, ""),
        (bad.id, "error", None, "bad mesh"),
        (upper.id, "ok", 0.3, ""),
    ]
    assert {gold.id, pdb.id, demo.id, sdf.id}.isdisjoint(r[0] for r in rows)


def test_two_errors_and_no_successes_count_each_error(db, monkeypatch, live_calls):
    monkeypatch.setattr(recon_service, "get_storage", lambda: FakeStorage())  # every read fails
    c = cat(db, "plants")
    t = task(db, c)
    recon(db, t, "zea_mays")
    g = gen(db, "g1")
    a, b = out(db, t, g, asset_path="o/a.glb"), out(db, t, g, asset_path="o/b.glb")
    db.commit()
    result = recon_service.rescore_all(db, scorer=lambda glb, slug: {})
    assert result == {"outputs": 2, "scored": 0, "errors": 2, "skipped": 0}
    db.rollback()
    assert db.execute(select(Metric.output_id, Metric.status).order_by(Metric.output_id)).all() == [
        (a.id, "error"),
        (b.id, "error"),
    ]
    assert live_calls == []


def test_an_empty_database_tallies_zero(db, live_calls):
    assert recon_service.rescore_all(db, scorer=lambda glb, slug: {}) == {
        "outputs": 0,
        "scored": 0,
        "errors": 0,
        "skipped": 0,
    }
