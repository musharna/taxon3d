"""input_verify.candidate_panel and verify_input_subject, pinned to the exact call they make (#195).

The existing tests stubbed `species_matches` with a lambda that ignored the panel and the
margin, so the default panel, the claimed taxon being put first when the panel lacks it, the
default margin of 0.0 and which arguments reach the classifier could all change unseen. The
stub here records every call and the tests compare it whole. No model is loaded."""

from __future__ import annotations

import pytest

from app import input_verify
from app.organ_inventory import ORGAN_INVENTORY

_BUNDLE = object()
_PNG = b"\x89PNG\r\n\x1a\n-input-photo"
_VERDICT = {"ok": True, "top": "Zea mays", "prob": 0.81, "margin": 0.4}


@pytest.fixture
def calls(monkeypatch):
    log = []

    def fake(bundle, png, *, claimed_taxon, panel, min_margin):
        log.append(
            {
                "bundle": bundle,
                "png": png,
                "claimed_taxon": claimed_taxon,
                "panel": list(panel),
                "min_margin": min_margin,
            }
        )
        return _VERDICT

    monkeypatch.setattr("app.reference_qa.species_matches", fake)
    return log


def test_candidate_panel_is_every_inventoried_taxon_in_order():
    panel = input_verify.candidate_panel()
    assert panel == list(ORGAN_INVENTORY.keys())
    assert panel[:2] == ["Solanum lycopersicum", "Zea mays"]
    # a fresh list: a caller extending it does not grow the inventory
    panel.append("Homo sapiens")
    assert "Homo sapiens" not in input_verify.candidate_panel()


def test_a_panel_holding_the_claim_is_sent_unchanged_with_a_zero_margin(calls):
    panel = ["Pinus sylvestris", "Zea mays", "Rosa"]
    r = input_verify.verify_input_subject(_BUNDLE, _PNG, claimed_taxon="Zea mays", panel=panel)
    assert r is _VERDICT
    assert calls == [
        {
            "bundle": _BUNDLE,
            "png": _PNG,
            "claimed_taxon": "Zea mays",
            "panel": ["Pinus sylvestris", "Zea mays", "Rosa"],
            "min_margin": 0.0,
        }
    ]
    assert calls[0]["bundle"] is _BUNDLE and calls[0]["png"] is _PNG
    assert panel == ["Pinus sylvestris", "Zea mays", "Rosa"]


def test_a_panel_without_the_claim_gets_it_first_and_the_callers_list_is_untouched(calls):
    panel = ["Pinus sylvestris", "Rosa"]
    input_verify.verify_input_subject(
        _BUNDLE, _PNG, claimed_taxon="Zea mays", panel=panel, min_margin=0.25
    )
    assert calls == [
        {
            "bundle": _BUNDLE,
            "png": _PNG,
            "claimed_taxon": "Zea mays",
            "panel": ["Zea mays", "Pinus sylvestris", "Rosa"],
            "min_margin": 0.25,
        }
    ]
    assert panel == ["Pinus sylvestris", "Rosa"]


def test_no_panel_uses_the_whole_inventory(calls):
    input_verify.verify_input_subject(_BUNDLE, _PNG, claimed_taxon="Zea mays")
    assert calls[0]["panel"] == list(ORGAN_INVENTORY.keys())
    assert calls[0]["min_margin"] == 0.0


def test_an_empty_panel_also_uses_the_whole_inventory(calls):
    input_verify.verify_input_subject(_BUNDLE, _PNG, claimed_taxon="Zea mays", panel=[])
    assert calls[0]["panel"] == list(ORGAN_INVENTORY.keys())


def test_a_claim_outside_the_inventory_is_put_first_in_the_default_panel(calls):
    input_verify.verify_input_subject(_BUNDLE, _PNG, claimed_taxon="Quercus robur")
    assert calls[0]["panel"] == ["Quercus robur", *ORGAN_INVENTORY.keys()]
    assert calls[0]["claimed_taxon"] == "Quercus robur"
