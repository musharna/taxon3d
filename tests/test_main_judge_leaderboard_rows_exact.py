"""`app.main._judge_leaderboard_rows`: the exact rows of the global VLM-judge board (#195 sweep).

Built on a private in-memory database (tests/_service_db.py) so the whole returned list can be
compared with a literal. The service lookups it calls are replaced with fixed answers, and the
per-paradigm ranking it hands its rows to (`_group_rank_judge_rows`, tested on its own) with a
recorder, so what is checked here is exactly which ratings become rows and what each row holds.
Every stored number has more than one decimal, so each row shows its rounding.
"""

from __future__ import annotations

import pytest

from app import main, service
from app.models import JudgeRating
from tests._service_db import cat, close_db, crit, fk_off, gen, new_db


def _jr(db, g_id, c, *, view="multi4", category_id=None, **nums):
    r = JudgeRating(
        generator_id=g_id, criterion_id=c.id, view_condition=view, category_id=category_id, **nums
    )
    db.add(r)
    db.flush()
    return r


@pytest.fixture
def board(monkeypatch):
    db = new_db()
    overall, shape = crit(db, "overall"), crit(db, "shape")
    alpha = gen(db, "alpha", "Alpha", paradigm="image_recon")
    beta = gen(db, "beta", "Beta", paradigm="text_native", kind="decoy")
    scan = gen(db, "scan", "Scan", paradigm="capture_scan")
    plants = cat(db, "plants")

    nums = dict(elo=1012.345, bt_score=1050.26, bt_lower=1010.24, bt_upper=1090.74, n_games=7)
    fk_off(db)  # so a rating can name a generator row that is gone, as another tool can leave
    # Stored in this order on purpose: the two skipped ratings sit BETWEEN two kept ones, so a
    # skip that ended the scan instead of moving on would lose Beta.
    _jr(db, alpha.id, overall, **nums)
    _jr(db, scan.id, overall, **nums)  # a reference scan: excluded from the board
    _jr(db, 999, overall, **nums)  # its generator row is gone
    _jr(db, beta.id, overall, elo=998.76, bt_score=990.44, bt_lower=950.06, bt_upper=1030.92)
    # Never on the default board: another view, another criterion, a category scope.
    _jr(db, alpha.id, overall, view="single", **nums)
    _jr(db, alpha.id, shape, **nums)
    _jr(db, alpha.id, overall, category_id=plants.id, **nums)

    def excluded(d):
        assert d is db
        return {scan.id}

    def names(d):
        assert d is db
        # Alpha has a display name; Beta has none, so its own name is used.
        return {alpha.id: "Alpha (disp)"}

    monkeypatch.setattr(service, "mode_a_excluded_generator_ids", excluded)
    monkeypatch.setattr(service, "generator_display_names", names)
    grouped = []

    def record(rows):
        grouped.append(rows)
        return ["grouped"]

    monkeypatch.setattr(main, "_group_rank_judge_rows", record)
    yield db, grouped
    close_db(db)


ALPHA_ROW = {
    "generator": "Alpha (disp)",
    "kind": "model",
    "paradigm": "image_recon",
    "elo": 1012.3,
    "bt_score": 1050.3,
    "bt_lower": 1010.2,
    "bt_upper": 1090.7,
    "n_games": 7,
}
BETA_ROW = {
    "generator": "Beta",
    "kind": "decoy",
    "paradigm": "text_native",
    "elo": 998.8,
    "bt_score": 990.4,
    "bt_lower": 950.1,
    "bt_upper": 1030.9,
    "n_games": 0,
}


def test_the_default_board_is_overall_multi4_global_with_rounded_numbers(board):
    db, grouped = board
    # No criterion or view given: the defaults are the "overall" criterion and "multi4".
    assert main._judge_leaderboard_rows(db) == ["grouped"]
    assert grouped == [[ALPHA_ROW, BETA_ROW]]


def test_the_criterion_and_view_select_their_own_ratings(board):
    db, grouped = board
    assert main._judge_leaderboard_rows(db, "shape", "multi4") == ["grouped"]
    assert main._judge_leaderboard_rows(db, "overall", "single") == ["grouped"]
    assert grouped == [
        [ALPHA_ROW],
        [ALPHA_ROW],
    ]


def test_an_unknown_criterion_is_an_empty_board_and_a_known_one_is_not(board):
    db, grouped = board
    assert main._judge_leaderboard_rows(db, "no-such-criterion") == []
    assert grouped == []
    # Positive control: the same call with a real criterion reaches the ranking.
    assert main._judge_leaderboard_rows(db, "overall") == ["grouped"]
    assert grouped == [[ALPHA_ROW, BETA_ROW]]
