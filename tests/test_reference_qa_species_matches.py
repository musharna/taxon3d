"""`reference_qa.species_matches`, pinned to its call and whole result (#195).

Its tests in `test_reference_qa.py` stubbed `classify_species` with a lambda that ignored its
arguments and read `ok` and `top`, so the nightly left 9 of the function's 32 mutants alive:
the panel BioCLIP is asked to rank (the claim prepended when missing, left alone when present),
the bundle and panel actually passed, the margin at exactly `min_margin`, and the `prob` and
`margin` the function returns could change with no test failing. Each test here records the
call and compares the whole result. BioCLIP itself is never loaded.
"""

from __future__ import annotations

import pytest

from app.reference_qa import species_matches

_PNG = b"\x89PNG photo"
_TOMATO = "Solanum lycopersicum"


@pytest.fixture
def classify(monkeypatch):
    """Stand-in for `species_id.classify_species`: records each call, answers `answer`."""
    calls: list[tuple] = []
    answer: dict = {}

    def fake(bundle, png, panel):
        calls.append((bundle, png, list(panel)))
        return dict(answer)

    monkeypatch.setattr("app.species_id.classify_species", fake)
    return calls, answer


def test_a_claim_in_the_panel_is_ranked_against_the_panel_as_given(classify):
    calls, answer = classify
    answer.update(top=_TOMATO, prob=0.91, margin=0.7)
    bundle = object()
    panel = ["Zea mays", _TOMATO, "Rosa"]
    assert species_matches(bundle, _PNG, claimed_taxon=_TOMATO, panel=panel) == {
        "ok": True,
        "top": _TOMATO,
        "prob": 0.91,
        "margin": 0.7,
    }
    assert calls == [(bundle, _PNG, ["Zea mays", _TOMATO, "Rosa"])]


def test_a_claim_missing_from_the_panel_is_put_first(classify):
    calls, answer = classify
    answer.update(top="Zea mays", prob=0.6, margin=0.25)
    bundle = object()
    panel = ["Zea mays", "Rosa"]
    assert species_matches(bundle, _PNG, claimed_taxon=_TOMATO, panel=panel) == {
        "ok": False,
        "top": "Zea mays",
        "prob": 0.6,
        "margin": 0.25,
    }
    assert calls == [(bundle, _PNG, [_TOMATO, "Zea mays", "Rosa"])]
    assert panel == ["Zea mays", "Rosa"], "the caller's panel is not changed"


@pytest.mark.parametrize(
    "margin, min_margin, ok",
    [
        (0.0, 0.0, True),  # the default: any win is enough
        (0.2, 0.2, True),  # exactly the margin asked for
        (0.19, 0.2, False),
        (0.5, 0.2, True),
    ],
)
def test_the_claim_must_win_by_at_least_min_margin(classify, margin, min_margin, ok):
    _, answer = classify
    answer.update(top=_TOMATO, prob=0.5, margin=margin)
    assert species_matches(
        None, _PNG, claimed_taxon=_TOMATO, panel=[_TOMATO], min_margin=min_margin
    ) == {"ok": ok, "top": _TOMATO, "prob": 0.5, "margin": margin}


def test_a_wide_margin_for_another_taxon_is_still_a_mismatch(classify):
    _, answer = classify
    answer.update(top="Zea mays", prob=0.99, margin=0.98)
    assert species_matches(None, _PNG, claimed_taxon=_TOMATO, panel=["Zea mays"])["ok"] is False
    # control: the same margin for the claimed taxon matches
    answer.update(top=_TOMATO)
    assert species_matches(None, _PNG, claimed_taxon=_TOMATO, panel=["Zea mays"])["ok"] is True
