"""Exact values for `service.verified_leaderboard_rows`, the memo in front of the verified board.

Its tests read a board once, so the memo key (criterion, category, the sorted kingdom set, the
vote watermark, BT_BOOTSTRAP), the deep copy handed out on a hit and stored on a miss, and the
clear at 64 entries could change unseen. The uncached fit and the watermark are recorders here.
"""

from __future__ import annotations

import pytest

from app import config, service


@pytest.fixture
def memo(monkeypatch):
    m = {}
    monkeypatch.setattr(service, "_VERIFIED_BOARD_MEMO", m)
    monkeypatch.setattr(config, "BT_BOOTSTRAP", 13)
    return m


def _stubs(monkeypatch, watermark=(5, 9, "t")):
    calls, marks = [], []

    def uncached(db, criterion_slug, category, *, category_ids):
        calls.append((db, criterion_slug, category, category_ids))
        return [{"generator": f"g{len(calls)}", "nested": {"n": len(calls)}}]

    def wm(db):
        marks.append(db)
        return watermark

    monkeypatch.setattr(service, "_verified_leaderboard_rows_uncached", uncached)
    monkeypatch.setattr(service, "_vote_watermark", wm)
    return calls, marks


def test_a_miss_fits_and_stores_a_copy_under_the_whole_key(memo, monkeypatch):
    calls, marks = _stubs(monkeypatch)
    rows = service.verified_leaderboard_rows("DB", "shape", "fungi", category_ids={3, 1, 2})
    assert rows == [{"generator": "g1", "nested": {"n": 1}}]
    assert calls == [("DB", "shape", "fungi", {1, 2, 3})]
    assert marks == ["DB"]
    assert memo == {("shape", "fungi", (1, 2, 3), (5, 9, "t"), 13): rows}
    stored = memo[("shape", "fungi", (1, 2, 3), (5, 9, "t"), 13)]
    assert stored is not rows and stored[0]["nested"] is not rows[0]["nested"]


def test_defaults_and_no_kingdom(memo, monkeypatch):
    calls, _ = _stubs(monkeypatch)
    service.verified_leaderboard_rows("DB")
    assert calls == [("DB", "overall", "all", None)]
    assert list(memo) == [("overall", "all", None, (5, 9, "t"), 13)]


def test_a_hit_returns_a_deep_copy_without_refitting(memo, monkeypatch):
    calls, _ = _stubs(monkeypatch)
    first = service.verified_leaderboard_rows("DB", "overall", "all")
    first[0]["nested"]["n"] = 99  # a caller mutating its rows (finalize_rows does)
    second = service.verified_leaderboard_rows("DB", "overall", "all")
    assert second == [{"generator": "g1", "nested": {"n": 1}}]
    second[0]["nested"]["n"] = 77
    assert service.verified_leaderboard_rows("DB", "overall", "all") == [
        {"generator": "g1", "nested": {"n": 1}}
    ]
    assert len(calls) == 1


def test_a_new_vote_or_bootstrap_count_is_a_miss(memo, monkeypatch):
    _stubs(monkeypatch)
    service.verified_leaderboard_rows("DB")
    calls2, _ = _stubs(monkeypatch, watermark=(6, 10, "u"))
    assert service.verified_leaderboard_rows("DB") == [{"generator": "g1", "nested": {"n": 1}}]
    assert len(calls2) == 1
    monkeypatch.setattr(config, "BT_BOOTSTRAP", 14)
    service.verified_leaderboard_rows("DB")
    assert len(calls2) == 2
    assert len(memo) == 3


def test_the_memo_is_cleared_when_it_reaches_64(memo, monkeypatch):
    _stubs(monkeypatch)
    for i in range(63):
        memo[("pad", i)] = []
    service.verified_leaderboard_rows("DB")
    assert len(memo) == 64
    service.verified_leaderboard_rows("DB", "shape")
    assert list(memo) == [("shape", "all", None, (5, 9, "t"), 13)]
