"""`app.main._leaderboard_card_facts`: the exact numbers on a leaderboard's share card (#195).

No test read this function's result: the card is a PNG and its route caches the bytes. The
board rows and the vote total are replaced with recorders, so each fact is seen to come from
the right source with the right scope.
"""

from __future__ import annotations

import pytest

from app import config, main, matchmaking


@pytest.fixture
def calls(monkeypatch):
    monkeypatch.setattr(config, "SITE_NAME", "Taxon Test")
    log = []

    def rows(db, *args):
        log.append(("rows", db, args))
        return [
            {"paradigm": "image_recon"},
            {"paradigm": "image_recon"},
            {"paradigm": "agentic"},
            {"paradigm": ""},  # un-backfilled: a row, but not a method
            {"paradigm": None},
            {},  # no paradigm key at all
        ]

    def total_votes(db):
        log.append(("votes", db))
        return 1234

    monkeypatch.setattr(main, "_leaderboard_rows", rows)
    monkeypatch.setattr(matchmaking, "total_votes", total_votes)
    return log


def test_a_kingdom_card_counts_its_rows_and_methods_and_the_site_wide_votes(calls):
    assert main._leaderboard_card_facts("DB", "fungi") == ("Fungi", 6, 2, 1234)
    assert calls == [("rows", "DB", ("overall", "all", None, "fungi")), ("votes", "DB")]


@pytest.mark.parametrize(
    ("kingdom", "label"),
    [
        ("all", "Taxon Test"),  # the all-kingdoms card is the site's own board
        ("plants", "Plants"),
        ("not-a-kingdom", "Taxon Test"),
    ],
)
def test_the_scope_label(calls, kingdom, label):
    assert main._leaderboard_card_facts("DB", kingdom)[0] == label
