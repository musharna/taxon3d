"""A /models section links to its method's board only when that board exists (#195).

`_model_sections` linked every non-empty, non-hidden paradigm to `/leaderboard/<paradigm>`, but
that route 404s any paradigm the registry does not know (`paradigms.is_valid_paradigm`), and
nothing on the ingest path checks a paradigm against the registry. A generator carrying an
unregistered paradigm therefore put a "view the ... board" link on /models that led to a 404.
The link now follows the same rule as the route it points at.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import main


def test_only_a_registered_paradigm_links_to_a_board_and_that_board_is_served():
    sections = main._model_sections(
        [{"paradigm": "custom_x", "votes": 1}, {"paradigm": "image_recon", "votes": 1}], False
    )
    assert [(s["paradigm"], s["board_url"]) for s in sections] == [
        ("image_recon", "/leaderboard/image_recon"),
        ("custom_x", None),
    ]
    client = TestClient(main.app)
    # Positive control: the link that is offered leads to a real board ...
    assert client.get("/leaderboard/image_recon").status_code == 200
    # ... and the one withheld would have led to a 404.
    assert client.get("/leaderboard/custom_x").status_code == 404
