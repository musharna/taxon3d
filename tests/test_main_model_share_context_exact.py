"""`app.main._model_share_context`: the exact facts behind a model's share card (#195 sweep).

`og.model_standing` and `og.share_description` own the wording and are replaced with recorders,
so what is checked here is what this function feeds them and how it assembles the result: the
card it picks, the modality label, the within-method rank and its denominator, the vote count,
and the share URLs. Base URL and site name are the test's own.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import config, main, og


def _card(slug, name, paradigm, rank, votes=5, bt=1000.0):
    return {
        "slug": slug,
        "name": name,
        "paradigm": paradigm,
        "rank": rank,
        "votes": votes,
        "bt_score": bt,
    }


# Two models ranked in image_recon and one unranked; one ranked in another method.
CARDS = [
    _card("alpha", "Alpha (disp)", "image_recon", 2, votes=31, bt=1100.5),
    _card("beta", "Beta", "image_recon", 1),
    _card("gamma", "Gamma", "image_recon", None, votes=0),
    _card("zeta", "Zeta", "text_native", 1),
]


@pytest.fixture
def calls(monkeypatch):
    monkeypatch.setattr(config, "PUBLIC_BASE_URL", "https://t3d.example")
    monkeypatch.setattr(config, "SITE_NAME", "Taxon Test")
    log = []

    def standing(**kw):
        log.append(("standing", kw))
        return {"headline": "#2 of 3 in Image→3D"}

    def description(**kw):
        log.append(("description", kw))
        return "DESCRIPTION"

    def cards(db, k_ids):
        log.append(("cards", db, k_ids))
        return CARDS

    monkeypatch.setattr(og, "model_standing", standing)
    monkeypatch.setattr(og, "share_description", description)
    monkeypatch.setattr(main, "_model_cards", cards)
    return log


def _gen(slug, name, paradigm):
    return SimpleNamespace(slug=slug, name=name, paradigm=paradigm)


def test_a_ranked_model_reports_its_rank_within_its_own_method(calls):
    ctx = main._model_share_context("DB", _gen("alpha", "alpha-raw", "image_recon"), cards=CARDS)

    standing_kw = {
        "modality": "Image→3D reconstruction",
        "rank": 2,
        "rank_of": 2,  # Alpha and Beta: Gamma is unranked, Zeta is another method
        "bt_score": 1100.5,
        "votes": 31,
        "firm": True,
        "firm_label": "firm",
    }
    assert calls == [
        ("standing", standing_kw),
        (
            "description",
            {
                "name": "Alpha (disp)",
                "modality": "Image→3D reconstruction",
                "standing": {"headline": "#2 of 3 in Image→3D"},
                "bt_score": 1100.5,
                "votes": 31,
                "site_name": "Taxon Test",
            },
        ),
    ]
    assert ctx == {
        "name": "Alpha (disp)",  # the card's display name, not the generator row's
        **standing_kw,
        "standing": {"headline": "#2 of 3 in Image→3D"},
        "description": "DESCRIPTION",
        "page_url": "https://t3d.example/models/alpha",
        "og_image_url": "https://t3d.example/og/models/alpha.png",
        "x_intent_url": (
            "https://x.com/intent/post?text="
            "Alpha%20%28disp%29%20%E2%80%94%20%232%20of%203%20in%20Image%E2%86%923D%20on%20Taxon"
            "%20Test.&url=https%3A//t3d.example/models/alpha"
        ),
    }


def test_an_unranked_model_has_no_denominator_even_beside_ranked_ones(calls):
    ctx = main._model_share_context("DB", _gen("gamma", "gamma-raw", "image_recon"), cards=CARDS)
    assert (ctx["rank"], ctx["rank_of"], ctx["votes"]) == (None, 0, 0)
    assert calls[0][1]["firm_label"] == "30 more votes → firm"


def test_a_model_with_no_card_uses_its_own_row_and_zero_votes(calls):
    ctx = main._model_share_context("DB", _gen("ghost", "Ghost Raw", "text_native"), cards=CARDS)
    assert {k: ctx[k] for k in ("name", "modality", "rank", "rank_of", "votes", "bt_score")} == {
        "name": "Ghost Raw",
        "modality": "Text→3D (native)",
        "rank": None,
        "rank_of": 0,
        "votes": 0,
        "bt_score": None,
    }


@pytest.mark.parametrize(
    ("paradigm", "modality"),
    [
        ("custom_x", "custom_x"),  # not in the registry: its own name
        ("", "an unclassified method"),
        (None, "an unclassified method"),
    ],
)
def test_the_modality_label_of_an_unregistered_or_missing_paradigm(calls, paradigm, modality):
    ctx = main._model_share_context("DB", _gen("ghost", "Ghost", paradigm), cards=CARDS)
    assert ctx["modality"] == modality


def test_without_cards_the_global_directory_is_read(calls):
    main._model_share_context("DB", _gen("alpha", "alpha-raw", "image_recon"))
    assert calls[0] == ("cards", "DB", None)
