"""`app.main._model_cards`: the exact /models directory cards (#195 sweep).

Generators live in a private in-memory database (tests/_service_db.py), healed the way
`app.database._ensure_columns` heals a missing `generator.paradigm` column, so one of them can
hold a NULL paradigm as a real database can. The three inputs the function joins are fixed
recorders: display names, the coverage summary and the BT universe (`_leaderboard_rows`). The
ranking inside is the real `service.finalize_rows`, run per paradigm over the rated rows.

The cards are compared whole, in order. Each generator is there for one reason, named beside it.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from app import main, service
from app.database import _ensure_columns
from tests._service_db import close_db, gen, new_db


def _bt(name, paradigm, score, lower, upper, n_games=None):
    row = {
        "generator": name,
        "paradigm": paradigm,
        "bt_score": score,
        "bt_lower": lower,
        "bt_upper": upper,
    }
    if n_games is not None:
        row["n_games"] = n_games
    return row


def _cov(name, votes, tasks, confidence):
    return {"generator": name, "votes": votes, "tasks": tasks, "confidence": confidence}


@pytest.fixture
def directory(monkeypatch):
    db = new_db()
    db.commit()
    db.execute(text("DROP INDEX ix_generator_paradigm"))
    db.execute(text("ALTER TABLE generator DROP COLUMN paradigm"))
    db.commit()
    _ensure_columns(db.get_bind())

    # Stored in this order on purpose: the two skipped generators come first, so a skip that
    # ended the scan instead of moving on would lose every card.
    hidden = gen(db, "hid", "Hidden", paradigm="image_recon")  # app-hidden
    gen(db, "nocov", "No Coverage", paradigm="image_recon")  # no coverage row
    # agentic is stored before image_recon but sorts after it (paradigm registry order).
    gen(db, "kappa", "Kappa", paradigm="agentic")
    alpha = gen(db, "alpha", "Alpha", paradigm="image_recon", kind="decoy")
    alpha.description = "The first."
    gen(db, "beta", "Beta", paradigm="image_recon")  # no display name: its own name is used
    gen(db, "gamma", "Gamma", paradigm="image_recon")  # top BT score, but never voted on
    gen(db, "eps", "Eps", paradigm="text_native")  # covered, but not in the BT universe
    gen(db, "zeta", "Zeta", paradigm="text_native")
    gen(db, "eta", "Eta", paradigm="text_native")  # a BT score of exactly 0.0
    gen(db, "weird", "Weird", paradigm="custom_x")  # a paradigm the registry does not know
    gen(db, "blank", "Blank", paradigm="")  # un-backfilled: no paradigm yet
    nullp = gen(db, "nullp", "Nullp", paradigm="image_recon")
    db.execute(text("UPDATE generator SET paradigm = NULL WHERE id = :i"), {"i": nullp.id})
    db.commit()
    db.expire_all()

    calls = []

    def names(d):
        assert d is db
        return {alpha.id: "Alpha (disp)"}

    def coverage(d, category_ids):
        calls.append(("coverage", category_ids))
        assert d is db
        rows = [
            _cov("Hidden", 9, 9, "firm"),
            _cov("Kappa", 2, 1, "provisional"),
            _cov("Alpha (disp)", 8, 3, "provisional"),
            _cov("Beta", 1, 1, "provisional"),
            _cov("Gamma", 0, 2, "provisional"),
            _cov("Eps", 4, 4, "provisional"),
            _cov("Zeta", 5, 2, "provisional"),
            _cov("Eta", 5, 2, "provisional"),
            _cov("Weird", 0, 1, "provisional"),
            _cov("Blank", 0, 1, "provisional"),
            _cov("Nullp", 40, 6, "firm"),
        ]
        return {"generators": rows, "tasks": []}

    def universe(d, *args):
        calls.append(("universe", args))
        assert d is db
        return [
            _bt("Kappa", "agentic", 700.0, 690.0, 710.0, 2),
            _bt("Alpha (disp)", "image_recon", 1100.0, 1080.0, 1120.0, 8),
            # One vote is enough to be ranked; Alpha's CI clears Beta's, so Beta is rank 2.
            _bt("Beta", "image_recon", 1000.0, 990.0, 1010.0, 1),
            _bt("Gamma", "image_recon", 1200.0, 1150.0, 1250.0, 0),
            _bt("Zeta", "text_native", 0.4, 0.2, 0.6, 5),
            _bt("Eta", "text_native", 0.0, -0.2, 0.2, 5),
            # No vote count at all: unranked, like a never-voted row.
            _bt("Blank", "", 50.0, 40.0, 60.0),
            _bt("Nullp", None, 300.0, 290.0, 310.0, 4),
        ]

    def hidden_ids(d):
        assert d is db
        return {hidden.id}

    monkeypatch.setattr(service, "generator_display_names", names)
    monkeypatch.setattr(service, "coverage_summary", coverage)
    monkeypatch.setattr(main, "_leaderboard_rows", universe)
    monkeypatch.setattr(service, "app_hidden_generator_ids", hidden_ids)
    yield db, calls
    close_db(db)


FIELDS = ("slug", "name", "kind", "avatar", "avatar_hue", "paradigm", "paradigm_display",
          "bt_score", "rank", "votes", "tasks", "confidence")  # fmt: skip
RECON, TEXT = "Image→3D reconstruction", "Text→3D (native)"
PROV = "provisional"


def test_cards_are_joined_ranked_within_their_method_and_sorted(directory):
    db, calls = directory
    k_ids = {3, 4}

    cards = main._model_cards(db, k_ids)

    # Coverage is scoped to the kingdom; the BT universe is always the global overall board.
    assert calls == [("coverage", k_ids), ("universe", ("overall", "all", None))]
    # Hues are _avatar_hue(slug); only Alpha has a description.
    assert [c.pop("description") for c in cards] == [""] + ["The first."] + [""] * 8
    assert [dict(zip(FIELDS, row)) for row in [
        # image_recon, BT descending: an unvoted Gamma keeps its score but has no rank.
        ("gamma", "Gamma", "model", "GA", 183, "image_recon", RECON, 1200.0, None, 0, 2, PROV),
        ("alpha", "Alpha (disp)", "decoy", "AL", 267, "image_recon", RECON, 1100.0, 1, 8, 3, PROV),
        ("beta", "Beta", "model", "BE", 8, "image_recon", RECON, 1000.0, 2, 1, 1, PROV),
        # text_native: 0.4 before 0.0 (a zero score is a score), the unscored Eps last.
        ("zeta", "Zeta", "model", "ZE", 63, "text_native", TEXT, 0.4, 1, 5, 2, PROV),
        ("eta", "Eta", "model", "ET", 345, "text_native", TEXT, 0.0, 1, 5, 2, PROV),
        ("eps", "Eps", "model", "EP", 296, "text_native", TEXT, None, None, 4, 4, PROV),
        # agentic comes after text_native in the paradigm registry.
        ("kappa", "Kappa", "model", "KA", 207, "agentic", "Agentic 3D", 700.0, 1, 2, 1, PROV),
        # An empty or unknown paradigm sorts after every known one, a NULL one last; an unknown
        # paradigm is shown by its own name, an empty or NULL one as "".
        ("blank", "Blank", "model", "BL", 189, "", "", 50.0, None, 0, 1, PROV),
        ("weird", "Weird", "model", "WE", 251, "custom_x", "custom_x", None, None, 0, 1, PROV),
        ("nullp", "Nullp", "model", "NU", 239, None, "", 300.0, 1, 40, 6, "firm"),
    ]] == cards  # fmt: skip


def test_the_global_scope_passes_no_kingdom_to_coverage(directory):
    db, calls = directory
    assert [c["slug"] for c in main._model_cards(db, None)][:3] == ["gamma", "alpha", "beta"]
    assert calls[0] == ("coverage", None)
