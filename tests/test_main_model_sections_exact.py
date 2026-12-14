"""`app.main._model_sections`: the exact /models sections, in order (#195 sweep).

Only `paradigm` and `votes` are read off a card; each card here also carries an `id` so the
expected sections can name exactly which cards they hold. The cards are handed over out of
registry order, so the order shown comes from the sort. App-hidden paradigms are fixed for the
test, so a change to the live list does not move it.
"""

from __future__ import annotations

import pytest

from app import config, main
from app.paradigms import WHAT_THIS_MEASURES as WHAT


@pytest.fixture(autouse=True)
def _hidden(monkeypatch):
    monkeypatch.setattr(config, "APP_HIDDEN_PARADIGMS", frozenset({"retrieval"}))


AGENTIC = {"id": "ag", "paradigm": "agentic", "votes": 3}
RECON_UNVOTED = {"id": "r0", "paradigm": "image_recon", "votes": 0}
RECON_ONE_VOTE = {"id": "r1", "paradigm": "image_recon", "votes": 1}
RECON_UNCOUNTED = {"id": "rx", "paradigm": "image_recon"}  # no vote count: unrated
CUSTOM = {"id": "cx", "paradigm": "custom_x", "votes": 2}  # a paradigm the registry lacks
RETRIEVAL = {"id": "rt", "paradigm": "retrieval", "votes": 4}  # app-hidden
BLANK = {"id": "bl", "paradigm": "", "votes": 5}  # un-backfilled
NULL = {"id": "nu", "paradigm": None, "votes": 0}
CARDS = [AGENTIC, RECON_UNVOTED, CUSTOM, BLANK, RECON_ONE_VOTE, RETRIEVAL, NULL, RECON_UNCOUNTED]


def _sections(show_all):
    shown = (lambda group, rated: group) if show_all else (lambda group, rated: rated)
    recon = [RECON_UNVOTED, RECON_ONE_VOTE, RECON_UNCOUNTED]
    return [
        {
            "paradigm": "image_recon",
            "display": "Image→3D reconstruction",
            "what": WHAT["image_recon"],
            "cards": shown(recon, [RECON_ONE_VOTE]),
            "model_count": 3,
            "rated_count": 1,  # one vote is enough to count as rated
            "board_url": "/leaderboard/image_recon",
        },
        {
            # An app-hidden paradigm keeps its section but has no public board.
            "paradigm": "retrieval",
            "display": "Retrieved asset",
            "what": WHAT["retrieval"],
            "cards": [RETRIEVAL],
            "model_count": 1,
            "rated_count": 1,
            "board_url": None,
        },
        {
            # Stored first, but agentic comes after image_recon and retrieval in the registry.
            "paradigm": "agentic",
            "display": "Agentic 3D",
            "what": WHAT["agentic"],
            "cards": [AGENTIC],
            "model_count": 1,
            "rated_count": 1,
            "board_url": "/leaderboard/agentic",
        },
        {
            # After every registered paradigm: shown by its own name, no blurb, no board.
            "paradigm": "custom_x",
            "display": "custom_x",
            "what": "",
            "cards": [CUSTOM],
            "model_count": 1,
            "rated_count": 1,
            "board_url": None,
        },
        {
            # "" and None are one trailing "Unclassified" section.
            "paradigm": None,
            "display": "Unclassified",
            "what": "",
            "cards": shown([BLANK, NULL], [BLANK]),
            "model_count": 2,
            "rated_count": 1,
            "board_url": None,
        },
    ]


def test_rated_cards_only_by_default():
    assert main._model_sections(CARDS, show_all=False) == _sections(show_all=False)


def test_show_all_reveals_the_unrated_cards():
    assert main._model_sections(CARDS, show_all=True) == _sections(show_all=True)


def test_no_cards_no_sections():
    assert main._model_sections([], show_all=True) == []
