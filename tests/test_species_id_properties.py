"""Property tests for `species_id.zero_shot` and `classify_species` (derandomized hypothesis).

`_logits` is replaced by a stand-in that scores each label by its text, as a real model does,
so the properties hold for any panel, duplicates and unicode included. No torch or network.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import species_id

SETTINGS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

#: CLIP logits are 100 x a cosine, so [-100, 100]; the wider range checks the softmax's
#: overflow guard too.
LOGIT = st.floats(min_value=-1000.0, max_value=1000.0, allow_nan=False, allow_infinity=False)
#: Taxon names: any text (unicode, braces, empty), drawn from a small pool so that duplicates
#: are common.
TAXON = st.text(max_size=12)


@pytest.fixture
def score_by_label(monkeypatch):
    """Install a label-keyed _logits; returns the dict to fill and the list of calls."""
    scores: dict[str, float] = {}
    calls: list[list[str]] = []

    def fake(bundle, png, labels):
        calls.append(list(labels))
        return np.array([scores[lab] for lab in labels], dtype=np.float64)

    monkeypatch.setattr(species_id, "_logits", fake)
    return scores, calls


def _fill(scores, data, labels):
    scores.clear()
    for lab in dict.fromkeys(labels):
        scores[lab] = data.draw(LOGIT, label=f"logit[{lab!r}]")


# --- zero_shot ------------------------------------------------------------------------------


@SETTINGS
@given(data=st.data(), labels=st.lists(TAXON, min_size=1, max_size=8))
def test_zero_shot_is_a_distribution_over_the_distinct_labels(score_by_label, data, labels):
    scores, calls = score_by_label
    calls.clear()
    _fill(scores, data, labels)
    out = species_id.zero_shot(object(), b"png", labels)
    distinct = list(dict.fromkeys(labels))
    assert list(out) == distinct  # each label once, first-seen order
    assert calls == [distinct]  # the model sees each label once
    assert all(type(p) is float and 0.0 <= p <= 1.0 for p in out.values())
    assert math.fsum(out.values()) == pytest.approx(1.0, abs=1e-9)
    top = max(distinct, key=scores.__getitem__)
    assert out[top] == max(out.values()) and out[top] > 0.0


@SETTINGS
@given(data=st.data(), labels=st.lists(TAXON, min_size=1, max_size=8, unique=True))
def test_zero_shot_preserves_the_order_of_the_logits(score_by_label, data, labels):
    scores, _ = score_by_label
    _fill(scores, data, labels)
    out = species_id.zero_shot(object(), b"png", labels)
    for a in labels:
        for b in labels:
            if scores[a] > scores[b]:
                assert out[a] >= out[b]
            if scores[a] == scores[b]:
                assert out[a] == out[b]


@SETTINGS
@given(
    data=st.data(),
    labels=st.lists(TAXON, min_size=1, max_size=8, unique=True),
    shift=st.floats(min_value=-100.0, max_value=100.0),
)
def test_zero_shot_ignores_a_constant_added_to_every_logit(score_by_label, data, labels, shift):
    scores, _ = score_by_label
    _fill(scores, data, labels)
    before = species_id.zero_shot(object(), b"png", labels)
    for lab in labels:
        scores[lab] += shift
    after = species_id.zero_shot(object(), b"png", labels)
    assert after == {lab: pytest.approx(p, abs=1e-9) for lab, p in before.items()}


# --- classify_species -----------------------------------------------------------------------


def _first_index(panel):
    return {t: i for i, t in reversed(list(enumerate(panel)))}


@SETTINGS
@given(data=st.data(), panel=st.lists(TAXON, min_size=1, max_size=8))
def test_classify_species_ranks_each_taxon_once(score_by_label, data, panel):
    scores, _ = score_by_label
    _fill(scores, data, [f"a photo of {t}." for t in panel])
    out = species_id.classify_species(object(), b"png", panel)
    ranked = out["ranked"]
    distinct = list(dict.fromkeys(panel))
    assert sorted(t for t, _ in ranked) == sorted(distinct)  # a permutation, each once
    probs = [p for _, p in ranked]
    assert probs == sorted(probs, reverse=True)
    assert math.fsum(probs) == pytest.approx(1.0, abs=1e-9)
    # ties keep the panel's order (first occurrence)
    first = _first_index(panel)
    for (ta, pa), (tb, pb) in zip(ranked, ranked[1:]):
        if pa == pb:
            assert first[ta] < first[tb]
    assert (out["top"], out["prob"]) == ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else 0.0
    assert out["margin"] == out["prob"] - runner
    assert 0.0 <= out["margin"] <= 1.0


@SETTINGS
@given(data=st.data(), panel=st.lists(TAXON, min_size=1, max_size=6), dup=st.data())
def test_repeating_taxa_does_not_change_the_result(score_by_label, data, panel, dup):
    scores, _ = score_by_label
    _fill(scores, data, [f"a photo of {t}." for t in panel])
    once = species_id.classify_species(object(), b"png", panel)
    repeated = panel + dup.draw(st.lists(st.sampled_from(panel), max_size=6), label="repeats")
    assert species_id.classify_species(object(), b"png", repeated) == once


@SETTINGS
@given(panel=st.lists(TAXON, min_size=2, max_size=6, unique=True))
def test_a_template_without_a_placeholder_is_refused_for_two_taxa(score_by_label, panel):
    _, calls = score_by_label
    calls.clear()
    with pytest.raises(ValueError, match=r"\Aclassify_species: taxa .* both read as 'a photo\.'\Z"):
        species_id.classify_species(object(), b"png", panel, template="a photo.")
    assert calls == []
