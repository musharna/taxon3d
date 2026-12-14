"""Exact values for `recon_service.recon_leaderboard`, the per-output Mode-B board of a task.

Only this task's non-gold outputs with an ok Metric are rows; each row carries the generator's
display label and every score column; the list runs best (lowest) chamfer first with an ok row
that has no chamfer last. The whole list is compared with a literal.
"""

from __future__ import annotations

import pytest

from app import recon_service
from app.models import Generator
from tests._recon_db import count_name_scans, metric
from tests._service_db import cat, close_db, fk_off, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _row(gen_name, chamfer, *, fscore=None, cov=None, verdict=None, band=(None, None)):
    return {
        "generator": gen_name,
        "chamfer": chamfer,
        "fscore": fscore,
        "coverage": cov,
        "species_verdict": verdict,
        "gt_band": list(band),
    }


def test_whole_board_filters_maps_and_sorts(db, monkeypatch):
    scans = count_name_scans(monkeypatch)
    c = cat(db, "plants")
    t, other = task(db, c, "T"), task(db, c, "Other")
    ga, gb, gc, gd = gen(db, "ga", "GA"), gen(db, "gb", "GB"), gen(db, "gc", "GC"), gen(db, "gd")
    # Not rows, stored first so a skip that ended the scan would lose every row: an error, an
    # unscored output, gold, and another task's output.
    metric(db, out(db, t, ga), status="error", chamfer=0.01)
    out(db, t, gb)
    metric(db, out(db, t, gc, is_gold=True), status="ok", chamfer=0.001)
    metric(db, out(db, other, ga), status="ok", chamfer=0.002)
    # Rows, stored worst first so an unsorted board would differ.
    o_none = out(db, t, gd)
    o_slow = out(db, t, ga)
    o_fast = out(db, t, gb)
    o_mid = out(db, t, gc)
    metric(db, o_none, status="ok", chamfer=None, fscore=0.5)
    metric(
        db,
        o_slow,
        status="ok",
        chamfer=0.3,
        fscore=0.6,
        coverage=0.7,
        species_verdict="FAIL",
        gt_band_lo=0.1,
        gt_band_hi=0.2,
    )
    metric(db, o_fast, status="ok", chamfer=0.1, fscore=0.9, coverage=0.95, species_verdict="PASS")
    metric(db, o_mid, status="ok", chamfer=0.2)
    db.commit()

    assert recon_service.recon_leaderboard(db, t.id) == [
        _row("GB", 0.1, fscore=0.9, cov=0.95, verdict="PASS"),
        _row("GC", 0.2),
        _row("GA", 0.3, fscore=0.6, cov=0.7, verdict="FAIL", band=(0.1, 0.2)),
        _row("GD", None, fscore=0.5),
    ]
    assert scans == [db]  # one name scan for the whole board, not one per row
    assert recon_service.recon_leaderboard(db, 9999) == []


def test_rows_without_chamfer_tie_last_and_a_gone_generator_shows_its_id(db, monkeypatch):
    scans = count_name_scans(monkeypatch)
    c = cat(db, "plants")
    t = task(db, c)
    ga, gb = gen(db, "ga", "GA"), gen(db, "gb", "GB")
    metric(db, out(db, t, ga), status="ok", chamfer=None, fscore=0.1)
    metric(db, out(db, t, gb), status="ok", chamfer=0.4)
    metric(db, out(db, t, gb), status="ok", chamfer=None, fscore=0.2)
    fk_off(db)
    metric(db, out(db, t, Generator(id=4242)), status="ok", chamfer=0.3)  # its generator is gone
    db.commit()

    board = recon_service.recon_leaderboard(db, t.id)
    assert board[:2] == [_row("4242", 0.3), _row("GB", 0.4)]
    # The two rows with no chamfer tie; the board keeps them after every scored row.
    assert sorted(board[2:], key=lambda r: r["generator"]) == [
        _row("GA", None, fscore=0.1),
        _row("GB", None, fscore=0.2),
    ]
    assert scans == [db]
