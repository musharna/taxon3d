"""Exact values for `service.modality_hub_cards`, the per-modality cards of the /leaderboard hub.

No test compared a card whole, so the registry order, the skip of a hidden or unlisted modality,
which entrants count as rated, the copies handed to `finalize_rows` and the top-3 cut, the firm
count and the all-firm rule, the display/what fallbacks and the next-firm gap could change
unseen. The registry and `finalize_rows` are stand-ins here; the last test runs the real one.
"""

from __future__ import annotations

import pytest

from app import config, paradigms, service


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(paradigms, "PARADIGMS", ("p1", "p2", "p3", "p4", "p5"))
    monkeypatch.setattr(paradigms, "DISPLAY_NAMES", {"p1": "One", "p2": "Two"})
    monkeypatch.setattr(paradigms, "WHAT_THIS_MEASURES", {"p1": "shape", "p4": "fit"})
    monkeypatch.setattr(config, "APP_HIDDEN_PARADIGMS", frozenset({"p3"}))


ROWS = {
    "p1": [
        {"generator": "a", "n_games": 40},
        {"generator": "b", "n_games": 30},
        {"generator": "c", "n_games": 10},
        {"generator": "d", "n_games": 5},
        {"generator": "k", "n_games": 1},
        {"generator": "e", "n_games": 0},
        {"generator": "f"},
    ],
    "p2": [{"generator": "g", "n_games": 0}, {"generator": "h"}],
    "p3": [{"generator": "hidden", "n_games": 50}],
    "p4": [{"generator": "i", "n_games": 30}, {"generator": "j", "n_games": 35}],
}


def test_every_card_whole(registry, monkeypatch):
    asked = []
    handed = []

    def rows_fn(p):
        asked.append(p)
        return ROWS[p]

    def fake_finalize(rows):
        handed.append([dict(r) for r in rows])
        for r in rows:
            r["touched"] = True  # finalize_rows writes in place: must not reach the caller
        return sorted(rows, key=lambda r: -r["n_games"])

    monkeypatch.setattr(service, "finalize_rows", fake_finalize)
    cards = service.modality_hub_cards(rows_fn, ["p4", "p3", "p1", "p2", "zz"])
    assert asked == ["p1", "p2", "p4"]
    assert handed == [
        [
            {"generator": "a", "n_games": 40},
            {"generator": "b", "n_games": 30},
            {"generator": "c", "n_games": 10},
            {"generator": "d", "n_games": 5},
            {"generator": "k", "n_games": 1},
        ],
        [],
        [{"generator": "i", "n_games": 30}, {"generator": "j", "n_games": 35}],
    ]
    assert all("touched" not in r for rows in ROWS.values() for r in rows)
    assert cards == [
        {
            "paradigm": "p1",
            "display": "One",
            "what": "shape",
            "top": [
                {"generator": "a", "n_games": 40, "touched": True},
                {"generator": "b", "n_games": 30, "touched": True},
                {"generator": "c", "n_games": 10, "touched": True},
            ],
            "model_count": 7,
            "rated_count": 5,
            "firm_count": 2,
            "firm": False,
            "next_firm_gap": 20,
        },
        {
            "paradigm": "p2",
            "display": "Two",
            "what": "",
            "top": [],
            "model_count": 2,
            "rated_count": 0,
            "firm_count": 0,
            "firm": False,
            "next_firm_gap": None,
        },
        {
            "paradigm": "p4",
            "display": "p4",
            "what": "fit",
            "top": [
                {"generator": "j", "n_games": 35, "touched": True},
                {"generator": "i", "n_games": 30, "touched": True},
            ],
            "model_count": 2,
            "rated_count": 2,
            "firm_count": 2,
            "firm": True,
            "next_firm_gap": None,
        },
    ]


def test_no_modalities_is_no_cards(registry):
    assert service.modality_hub_cards(lambda p: ROWS[p], []) == []


def test_real_finalize_ranks_only_the_rated(registry):
    rows = [
        {
            "generator": "a",
            "n_games": 29,
            "bt_score": 1100.0,
            "bt_lower": 1050.0,
            "bt_upper": 1150.0,
        },
        {
            "generator": "b",
            "n_games": 0,
            "bt_score": 1500.0,
            "bt_lower": 1500.0,
            "bt_upper": 1500.0,
        },
        {"generator": "c", "n_games": 3, "bt_score": 900.0, "bt_lower": 850.0, "bt_upper": 950.0},
    ]
    (card,) = service.modality_hub_cards(lambda p: rows, ["p5"])
    assert [(r["generator"], r["rank"]) for r in card["top"]] == [("a", 1), ("c", 2)]
    assert card["next_firm_gap"] == 1
    assert "rank" not in rows[0]
