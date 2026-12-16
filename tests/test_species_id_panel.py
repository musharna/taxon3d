"""Panel and label edge cases of `species_id.zero_shot` / `classify_species`.

`_logits` is replaced by a stand-in that scores each label by its TEXT (as a real model does:
the same label always gets the same logit), so a duplicate label scores like its first copy.
No torch, weights or network.
"""

from __future__ import annotations

import numpy as np
import pytest

from app import species_id


def _approx(x):
    return pytest.approx(x, rel=1e-12, abs=0)


def _logits_by_label(monkeypatch, scores: dict[str, float]):
    """Replace _logits with one that looks each label's logit up by its text; returns the
    list of label lists it was called with."""
    calls: list[list[str]] = []

    def fake(bundle, png, labels):
        calls.append(list(labels))
        return np.array([scores[lab] for lab in labels], dtype=np.float64)

    monkeypatch.setattr(species_id, "_logits", fake)
    return calls


# --- duplicates ---------------------------------------------------------------------------


def test_a_taxon_listed_twice_is_classified_once(monkeypatch):
    """A duplicate entered the softmax twice, so the duplicated taxon's mass was split across
    two copies (prob 3/7 instead of 3/4) and it was its own runner-up: margin 0, which fails
    `species_matches(min_margin=...)` for a photo the model reads as that taxon by 3:1."""
    calls = _logits_by_label(
        monkeypatch, {"a photo of Rosa canina.": np.log(3.0), "a photo of Zea mays.": 0.0}
    )
    out = species_id.classify_species(object(), b"png", ["Rosa canina", "Zea mays", "Rosa canina"])
    assert out == {
        "top": "Rosa canina",
        "prob": _approx(0.75),
        "margin": _approx(0.5),
        "ranked": [("Rosa canina", _approx(0.75)), ("Zea mays", _approx(0.25))],
    }
    assert calls == [["a photo of Rosa canina.", "a photo of Zea mays."]]


def test_a_panel_without_duplicates_is_unchanged(monkeypatch):
    """Positive control: the same scores over a panel with each taxon once."""
    calls = _logits_by_label(
        monkeypatch, {"a photo of Rosa canina.": np.log(3.0), "a photo of Zea mays.": 0.0}
    )
    out = species_id.classify_species(object(), b"png", ["Rosa canina", "Zea mays"])
    assert out == {
        "top": "Rosa canina",
        "prob": _approx(0.75),
        "margin": _approx(0.5),
        "ranked": [("Rosa canina", _approx(0.75)), ("Zea mays", _approx(0.25))],
    }
    assert calls == [["a photo of Rosa canina.", "a photo of Zea mays."]]


def test_zero_shot_scores_a_repeated_label_once(monkeypatch):
    """The returned dict holds each label once, so its values must sum to 1 over those labels;
    with the repeat in the softmax they summed to 4/7."""
    calls = _logits_by_label(monkeypatch, {"a": np.log(3.0), "b": 0.0})
    out = species_id.zero_shot(object(), b"png", ["a", "b", "a"])
    assert list(out) == ["a", "b"]
    assert out == {"a": _approx(0.75), "b": _approx(0.25)}
    assert calls == [["a", "b"]]


# --- labels that collide --------------------------------------------------------------------


@pytest.mark.parametrize(
    "template, collide",
    [
        ("a photo.", ("Rosa canina", "Zea mays")),  # no placeholder: every taxon one label
        ("a photo of {:.4}.", ("Rosa canina", "Rosa gallica")),  # truncated to "Rosa"
    ],
)
def test_two_taxa_that_read_as_one_label_are_refused(monkeypatch, template, collide):
    """Two different taxa with the same prompt score the same, so the result was a tie broken
    by panel order: with a template that has no placeholder, the first taxon of any panel was
    "top" with margin 0, and `species_matches` (which puts the claim first when it adds it)
    then passed every photo. Nothing is sent to the model."""
    calls = _logits_by_label(monkeypatch, {})
    with pytest.raises(ValueError) as e:
        species_id.classify_species(
            object(), b"png", [collide[0], collide[1], "Pinus sylvestris"], template=template
        )
    label = template.format(collide[0])
    assert str(e.value) == (
        f"classify_species: taxa {collide[0]!r} and {collide[1]!r} both read as {label!r}"
    )
    assert calls == []


# --- empty input ----------------------------------------------------------------------------


def test_an_empty_panel_is_refused_before_the_model_runs(monkeypatch):
    calls = _logits_by_label(monkeypatch, {})
    with pytest.raises(ValueError) as e:
        species_id.classify_species(object(), b"png", [])
    assert str(e.value) == "classify_species: the panel is empty"
    assert calls == []


def test_zero_shot_of_no_labels_is_refused_before_the_model_runs(monkeypatch):
    calls = _logits_by_label(monkeypatch, {})
    with pytest.raises(ValueError) as e:
        species_id.zero_shot(object(), b"png", [])
    assert str(e.value) == "zero_shot: no labels"
    assert calls == []
