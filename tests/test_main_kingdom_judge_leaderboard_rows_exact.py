"""`app.main._kingdom_judge_leaderboard_rows`: which source a kingdom judge board reads (#195).

Cache first for a whole kingdom, live BT on a cache miss or a narrower `?category=`. The service
calls are replaced with recorders, so each test sees exactly which was called with what, and
which rows reached the per-paradigm ranking.
"""

from __future__ import annotations

import pytest

from app import main, service

DB = object()  # stands in for the session: only passed through
CACHED = [{"generator": "cached"}]
LIVE = [{"generator": "live"}]


@pytest.fixture
def calls(monkeypatch):
    log = []
    cache = {"rows": CACHED}

    def cached(db, criterion, view, kingdom):
        log.append(("cached", db, criterion, view, kingdom))
        return cache["rows"]

    def live(db, criterion, view, category_ids):
        log.append(("live", db, criterion, view, category_ids))
        return LIVE

    def group(rows):
        log.append(("group", rows))
        return ["ranked"]

    monkeypatch.setattr(service, "cached_kingdom_judge_leaderboard_rows", cached)
    monkeypatch.setattr(service, "kingdom_judge_leaderboard_rows", live)
    monkeypatch.setattr(main, "_group_rank_judge_rows", group)
    return log, cache


def test_a_whole_kingdom_reads_the_cache_and_never_fits_live(calls):
    log, _ = calls
    assert main._kingdom_judge_leaderboard_rows(DB, "shape", "multi4", "fungi", {3, 4}) == [
        "ranked"
    ]
    assert log == [("cached", DB, "shape", "multi4", "fungi"), ("group", CACHED)]


def test_an_empty_cache_is_a_hit_but_a_missing_one_falls_back_to_live(calls):
    log, cache = calls
    # [] is a cached board with no rows: still a hit.
    cache["rows"] = []
    main._kingdom_judge_leaderboard_rows(DB, "overall", "single", "plants", {1})
    # None is "nothing cached yet": fit live over the kingdom's categories.
    cache["rows"] = None
    main._kingdom_judge_leaderboard_rows(DB, "overall", "single", "plants", {1})
    assert log == [
        ("cached", DB, "overall", "single", "plants"),
        ("group", []),
        ("cached", DB, "overall", "single", "plants"),
        ("live", DB, "overall", "single", {1}),
        ("group", LIVE),
    ]


def test_a_category_inside_the_kingdom_skips_the_cache(calls):
    log, _ = calls
    main._kingdom_judge_leaderboard_rows(DB, "overall", "multi4", "plants", {2}, category_id=2)
    assert log == [("live", DB, "overall", "multi4", {2}), ("group", LIVE)]
