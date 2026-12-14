"""Exact values for `recon_service.recon_method_leaderboard`, the per-method Mode-B board.

Each method's ok, chamfer-bearing recons on this task collapse to one row: n, mean, population
std (two or more recons only), best, the fscore and coverage means over the values present, the
band of the best recon, a verdict on the mean against that band's P75 (equal passes), and the
organ cell built from every non-gold output's OrganMetric. Rows run by mean chamfer. The values
are chosen so each rounding place shows, and the whole board is compared with a literal.
"""

from __future__ import annotations

import pytest

from app import recon_service
from app.models import Generator
from tests._recon_db import count_name_scans, metric, organ
from tests._service_db import cat, close_db, fk_off, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


NA = {"organ_fidelity": None, "organ_note": "", "organ_attributes": {}}


def test_whole_board(db, monkeypatch):
    scans = count_name_scans(monkeypatch)
    c = cat(db, "plants")
    t, other = task(db, c, "T"), task(db, c, "Other")
    g3, g2, g1, g0, gx = (
        gen(db, "g3", "Three"),
        gen(db, "g2", "Two"),
        gen(db, "g1", "One"),
        gen(db, "g0", "Organ only"),
        gen(db, "gx", "Equal"),
    )
    # Three: three recons, the middle one is best and carries its own band.
    metric(
        db,
        out(db, t, g3),
        status="ok",
        chamfer=0.2,
        fscore=0.81234,
        coverage=0.123456,
        gt_band_lo=0.01,
        gt_band_hi=0.02,
    )
    metric(
        db,
        out(db, t, g3),
        status="ok",
        chamfer=0.111111,
        fscore=None,
        coverage=0.3,
        gt_band_lo=0.05,
        gt_band_hi=0.3,
    )
    o3c = out(db, t, g3)
    metric(db, o3c, status="ok", chamfer=0.4, fscore=0.7, gt_band_lo=0.01, gt_band_hi=0.02)
    organ(db, o3c, status="scored", botanical_fidelity=0.6, attributes='{"leaf": 1}')
    # Not part of Three's row: an error, an ok row with no chamfer, gold, another task.
    metric(db, out(db, t, g3), status="error", chamfer=0.0001)
    metric(db, out(db, t, g3), status="ok", chamfer=None)
    metric(db, out(db, t, g3, is_gold=True), status="ok", chamfer=0.0002)
    metric(db, out(db, other, g3), status="ok", chamfer=0.0003)
    # Two: two recons, mean above the band -> FAIL; std is shown for exactly two.
    o2a = out(db, t, g2)
    metric(db, o2a, status="ok", chamfer=0.5, gt_band_lo=0.1, gt_band_hi=0.2)
    metric(db, out(db, t, g2), status="ok", chamfer=0.7, gt_band_lo=0.1, gt_band_hi=0.2)
    organ(db, o2a, status="no_reference", note="not modeled")
    # One: a single recon, no band -> no verdict, no std, no fscore or coverage.
    metric(db, out(db, t, g1), status="ok", chamfer=0.9)
    # Equal: mean exactly at the band's P75 passes.
    metric(db, out(db, t, gx), status="ok", chamfer=0.25, gt_band_lo=0.1, gt_band_hi=0.25)
    # Organ only: an organ row but no ok metric -> no row at all.
    organ(db, out(db, t, g0), status="scored", botanical_fidelity=0.9)
    # A method whose generator row is gone is listed under its id.
    fk_off(db)
    metric(db, out(db, t, Generator(id=4242)), status="ok", chamfer=1.5)
    db.commit()

    assert recon_service.recon_method_leaderboard(db, t.id) == [
        {
            "generator": "Three",
            "n": 3,
            "chamfer_mean": 0.237,  # 0.2370370
            "chamfer_std": 0.1208,  # pstdev; the sample std would be 0.1479
            "chamfer_best": 0.1111,
            "fscore_mean": 0.756,  # 0.75617
            "coverage_mean": 0.2117,  # 0.211728
            "species_verdict": "PASS",  # 0.237 <= the best recon's P75 0.3
            "gt_band": [0.05, 0.3],
            "organ_fidelity": 0.6,
            "organ_note": "",
            "organ_attributes": {"leaf": 1},
        },
        {
            "generator": "Equal",
            "n": 1,
            "chamfer_mean": 0.25,
            "chamfer_std": None,
            "chamfer_best": 0.25,
            "fscore_mean": None,
            "coverage_mean": None,
            "species_verdict": "PASS",
            "gt_band": [0.1, 0.25],
            **NA,
        },
        {
            "generator": "Two",
            "n": 2,
            "chamfer_mean": 0.6,
            "chamfer_std": 0.1,
            "chamfer_best": 0.5,
            "fscore_mean": None,
            "coverage_mean": None,
            "species_verdict": "FAIL",
            "gt_band": [0.1, 0.2],
            "organ_fidelity": None,
            "organ_note": "not modeled",
            "organ_attributes": {},
        },
        {
            "generator": "One",
            "n": 1,
            "chamfer_mean": 0.9,
            "chamfer_std": None,
            "chamfer_best": 0.9,
            "fscore_mean": None,
            "coverage_mean": None,
            "species_verdict": None,
            "gt_band": [None, None],
            **NA,
        },
        {
            "generator": "4242",
            "n": 1,
            "chamfer_mean": 1.5,
            "chamfer_std": None,
            "chamfer_best": 1.5,
            "fscore_mean": None,
            "coverage_mean": None,
            "species_verdict": None,
            "gt_band": [None, None],
            **NA,
        },
    ]
    assert scans == [db]  # one name scan for the whole board, not one per method
    assert recon_service.recon_method_leaderboard(db, 9999) == []
