"""Exact values for `service._matches_for_scope`, the match list every human Bradley-Terry fit reads.

Reached only through fitted boards, its tie split (one win each way, both on the tie's group
key), `include_ties=False`, the winner/loser order for 'a' and 'b', the parallel group list and
the scope arguments it forwards to `_scope_rows` could change unseen. `_scope_rows` is a
recorder here, and the whole (matches, groups) pair is compared.
"""

from __future__ import annotations

from app import service

ROWS = [
    (1, 2, "a", 10),
    (3, 4, "b", 11),
    (5, 6, "tie", -7),
    (7, 8, "unknown", 12),
    (2, 9, "a", 10),
]


def _record(monkeypatch, rows=ROWS):
    calls = []

    def fake(db, criterion_id, category_id=None, **kw):
        calls.append((db, criterion_id, category_id, kw))
        return list(rows)

    monkeypatch.setattr(service, "_scope_rows", fake)
    return calls


def test_ties_split_both_ways_on_their_group(monkeypatch):
    calls = _record(monkeypatch)
    assert service._matches_for_scope("DB", 4) == (
        [(1, 2), (4, 3), (5, 6), (6, 5), (2, 9)],
        [10, 11, -7, -7, 10],
    )
    assert calls == [("DB", 4, None, {"verified_only": False, "category_ids": None})]


def test_without_ties(monkeypatch):
    _record(monkeypatch)
    assert service._matches_for_scope("DB", 4, include_ties=False) == (
        [(1, 2), (4, 3), (2, 9)],
        [10, 11, 10],
    )


def test_scope_arguments_are_forwarded(monkeypatch):
    calls = _record(monkeypatch, rows=[])
    assert service._matches_for_scope("DB", 2, 5, True, True, category_ids={1, 3}) == ([], [])
    assert calls == [("DB", 2, 5, {"verified_only": True, "category_ids": {1, 3}})]
