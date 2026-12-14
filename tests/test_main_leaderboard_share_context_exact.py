"""`app.main._leaderboard_share_context`: the exact share links of a leaderboard (#195 sweep).

The site's base URL and name are set to values of the test's own, so every URL below also shows
it is read from config when the context is built. Each URL is written out percent-encoded.
"""

from __future__ import annotations

import pytest

from app import config
from app.main import _leaderboard_share_context


@pytest.fixture(autouse=True)
def _site(monkeypatch):
    monkeypatch.setattr(config, "PUBLIC_BASE_URL", "https://t3d.example")
    monkeypatch.setattr(config, "SITE_NAME", "Taxon Test")


def test_the_share_context_of_a_kingdom_board():
    assert _leaderboard_share_context("Fungi", "fungi") == {
        "scope_label": "Fungi",
        # The page every viewer keeps their own kingdom on: the bare board.
        "page_url": "https://t3d.example/leaderboard",
        # The card is the sharer's kingdom.
        "og_image_url": "https://t3d.example/og/leaderboard.png?scope=fungi",
        "x_intent_url": (
            "https://x.com/intent/post?text="
            "Fungi%20%E2%80%94%20Bradley%E2%80%93Terry%203D-generation%20rankings%20from%20blind"
            "%20human%20votes%20on%20Taxon%20Test."
            "&url=https%3A//t3d.example/leaderboard"
        ),
    }


def test_the_kingdom_is_quoted_into_the_card_url():
    ctx = _leaderboard_share_context("Fungi", "a b&c")
    assert ctx["og_image_url"] == "https://t3d.example/og/leaderboard.png?scope=a%20b%26c"
