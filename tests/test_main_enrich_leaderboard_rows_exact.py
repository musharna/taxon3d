"""`app.main._enrich_leaderboard_rows`: every display field of a ranked board row, exactly (#195).

The rows here have the shape `service.finalize_rows` hands the function on /leaderboard: every
row carries its rank, vote count, kind, paradigm, generator id and slug. Each output row is
compared whole, so a field that is renamed, dropped or computed from the wrong key shows.

Hues are `_avatar_hue` of the key named beside them (pinned in
tests/test_main_avatar_hue_exact.py); a row with no slug takes its hue from its name.
"""

from __future__ import annotations

from app.main import _enrich_leaderboard_rows

FLAT = "0,10.0 64,10.0"  # the sparkline of a row with no vote history
NO_HISTORY = "No vote history yet"


def _row(generator, slug, paradigm, kind, gid, n_games, rank):
    return {
        "generator": generator,
        "slug": slug,
        "paradigm": paradigm,
        "kind": kind,
        "generator_id": gid,
        "n_games": n_games,
        "rank": rank,
    }


def test_a_board_gets_medals_avatars_chips_trends_and_status():
    rows = [
        _row("Alpha One (fal)", "alpha", "image_recon", "model", 1, 30, 1),
        _row("Beta", "beta", "capture_scan", "baseline", 2, 1, 3),
        # Gamma and Delta share rank 2 (their CIs overlap), so neither gets a medal.
        _row("Gamma", "", None, "model", None, 12, 2),
        _row("Delta", "delta", "agentic", "decoy", 4, 7, 2),
        _row("Epsilon", "eps", "text_native", "model", 5, 50, 4),
    ]
    trends = {1: [0.2, None, 0.6], 4: [0.5], 99: [1.0]}

    out = _enrich_leaderboard_rows(rows, trends)

    assert out is rows  # enriched in place, and the same list handed back
    assert out == [
        {
            **_row("Alpha One (fal)", "alpha", "image_recon", "model", 1, 30, 1),
            # Rank 1, held alone, with votes: a medal.
            "podium": True,
            "avatar": "AO",
            "avatar_hue": 267,  # "alpha": the slug, not the display name
            "provenance": ["paper", "code"],
            "trend": [0.2, None, 0.6],
            "trend_points": "0.0,14.8 32.0,14.8 64.0,8.4",
            "trend_title": "Win-rate by period: 20% → 60%",
            "momentum": "up",
            # Exactly the threshold is firm.
            "provisional": False,
            "status": {"firm": True, "label": "firm"},
            "detail_url": "/models/alpha",
        },
        {
            **_row("Beta", "beta", "capture_scan", "baseline", 2, 1, 3),
            # Rank 3 still earns a medal, and one vote is enough.
            "podium": True,
            "avatar": "BE",
            "avatar_hue": 8,  # "beta"
            "provenance": [],  # a baseline carries no chips
            "trend": [],  # its generator has no series
            "trend_points": FLAT,
            "trend_title": NO_HISTORY,
            "momentum": "flat",
            "provisional": True,
            "status": {"firm": False, "label": "29 more votes → firm"},
            "detail_url": "/models/beta",
        },
        {
            **_row("Gamma", "", None, "model", None, 12, 2),
            "podium": False,
            "avatar": "GA",
            "avatar_hue": 334,  # "Gamma": no slug, so the name
            "provenance": ["code"],
            "trend": [],  # no generator id, so no series
            "trend_points": FLAT,
            "trend_title": NO_HISTORY,
            "momentum": "flat",
            "provisional": True,
            "status": {"firm": False, "label": "18 more votes → firm"},
            "detail_url": "#",  # no slug, no detail page
        },
        {
            **_row("Delta", "delta", "agentic", "decoy", 4, 7, 2),
            "podium": False,
            "avatar": "DE",
            "avatar_hue": 16,  # "delta"
            "provenance": ["code"],
            "trend": [0.5],
            "trend_points": "0.0,10.0",
            "trend_title": "Win-rate by period: 50%",
            "momentum": "flat",
            "provisional": True,
            "status": {"firm": False, "label": "23 more votes → firm"},
            "detail_url": "/models/delta",
        },
        {
            **_row("Epsilon", "eps", "text_native", "model", 5, 50, 4),
            # Rank 4 is off the podium even when held alone and well voted.
            "podium": False,
            "avatar": "EP",
            "avatar_hue": 296,  # "eps"
            "provenance": ["paper", "code"],
            "trend": [],
            "trend_points": FLAT,
            "trend_title": NO_HISTORY,
            "momentum": "flat",
            "provisional": False,
            "status": {"firm": True, "label": "firm"},
            "detail_url": "/models/eps",
        },
    ]


def test_an_unvoted_rank_one_gets_no_medal_and_a_missing_count_reads_as_unvoted():
    """A lone rank 1 with no votes is not a winner. A row with no `n_games` at all is read as
    unvoted: no medal, provisional, a full countdown. Positive control: the same row with one
    vote gets the medal, so the refusal comes from the vote count alone."""
    unvoted = _row("Solo", "solo", "image_recon", "model", 6, 0, 1)
    uncounted = _row("Zeta", "zeta", "image_recon", "model", 7, 0, 1)
    del uncounted["n_games"]
    voted = _row("Solo", "solo", "image_recon", "model", 6, 1, 1)

    for row in (unvoted, uncounted):
        (out,) = _enrich_leaderboard_rows([row], {})
        assert (out["podium"], out["provisional"], out["status"]) == (
            False,
            True,
            {"firm": False, "label": "30 more votes → firm"},
        )
    (out,) = _enrich_leaderboard_rows([voted], {})
    assert (out["podium"], out["provisional"], out["status"]) == (
        True,
        True,
        {"firm": False, "label": "29 more votes → firm"},
    )
