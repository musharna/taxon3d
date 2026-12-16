# tests/test_difficulty_rubric_properties.py
"""Property tests for app.difficulty_rubric: the tier is a pure function of the axis-score
sum, monotone in every axis, and every malformed score map fails loud with ValueError.
Derandomized so a PR run is reproducible."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app import difficulty_rubric as dr
from app.difficulty import TIER_ORDER, TIERS

SETTINGS = settings(derandomize=True, max_examples=200, deadline=None)

valid_scores = st.fixed_dictionaries({a: st.integers(0, 2) for a in dr.AXES})


def _expected_tier(total: int) -> str:
    # Independent oracle for the documented cut points: 0..3 easy, 4..6 moderate, 7..10 hard.
    return "easy" if total <= 3 else "moderate" if total <= 6 else "hard"


@SETTINGS
@given(valid_scores)
def test_tier_is_a_function_of_the_sum(scores):
    tier = dr.tier_for_scores(scores)
    assert tier in TIERS
    assert tier == _expected_tier(sum(scores.values()))


@SETTINGS
@given(valid_scores, st.permutations(dr.AXES))
def test_tier_ignores_key_order(scores, order):
    assert dr.tier_for_scores({a: scores[a] for a in order}) == dr.tier_for_scores(scores)


@SETTINGS
@given(valid_scores, st.sampled_from(dr.AXES))
def test_raising_one_axis_never_lowers_the_tier(scores, axis):
    if scores[axis] == 2:
        return
    bumped = {**scores, axis: scores[axis] + 1}
    assert TIER_ORDER[dr.tier_for_scores(bumped)] >= TIER_ORDER[dr.tier_for_scores(scores)]


@SETTINGS
@given(valid_scores)
def test_input_is_not_mutated(scores):
    before = dict(scores)
    dr.tier_for_scores(scores)
    assert scores == before


bad_values = st.one_of(
    st.integers(max_value=-1),
    st.integers(min_value=3),
    st.booleans(),
    st.floats(allow_nan=True),
    st.text(max_size=3),
    st.none(),
    st.lists(st.integers(0, 2), max_size=2),
    st.decimals(allow_nan=False),
)


@SETTINGS
@given(valid_scores, st.sampled_from(dr.AXES), bad_values)
def test_any_bad_value_on_any_axis_fails_loud_naming_it(scores, axis, bad):
    with pytest.raises(ValueError, match=repr(axis)):
        dr.tier_for_scores({**scores, axis: bad})


@SETTINGS
@given(valid_scores, st.sets(st.sampled_from(dr.AXES), min_size=1))
def test_any_missing_axis_fails_loud(scores, dropped):
    partial = {a: v for a, v in scores.items() if a not in dropped}
    with pytest.raises(ValueError, match="missing axis scores"):
        dr.tier_for_scores(partial)


@SETTINGS
@given(valid_scores, st.text(max_size=20).filter(lambda k: k not in dr.AXES), st.integers(0, 2))
def test_any_unknown_key_fails_loud(scores, key, v):
    # Includes unicode, empty and near-miss keys ("Topology", "topology ").
    with pytest.raises(ValueError, match="unknown axis keys"):
        dr.tier_for_scores({**scores, key: v})


@pytest.mark.parametrize("key", ["Topology", "topology ", "fine-detail", ""])
def test_near_miss_axis_names_are_unknown_not_aliased(key):
    with pytest.raises(ValueError, match="unknown axis keys"):
        dr.tier_for_scores({**{a: 0 for a in dr.AXES}, key: 0})


@pytest.mark.parametrize("slug", sorted(dr.RUBRIC))
def test_every_rubric_taxon_tiers_from_its_own_axes(slug):
    axes = dr.taxon_axes(slug)
    assert axes == dr.RUBRIC[slug]["scores"]
    assert dr.taxon_tier(slug) == dr.tier_for_scores(axes) == _expected_tier(sum(axes.values()))
    assert set(dr.RUBRIC[slug]["rationale"]) == set(dr.AXES)
    assert all(isinstance(r, str) and r.strip() for r in dr.RUBRIC[slug]["rationale"].values())


@pytest.mark.parametrize("slug", sorted(dr.RUBRIC))
def test_taxon_axes_returns_a_copy(slug):
    original = dict(dr.RUBRIC[slug]["scores"])
    got = dr.taxon_axes(slug)
    got["topology"] = 99
    got.pop("fine_detail")
    assert dr.RUBRIC[slug]["scores"] == original
    assert dr.taxon_axes(slug) == original


@SETTINGS
@given(st.text(max_size=40).filter(lambda s: s not in dr.RUBRIC))
def test_unknown_taxon_fails_loud(slug):
    # Unicode, empty, and case/space variants of real slugs are not silently matched.
    for fn in (dr.taxon_axes, dr.taxon_tier):
        with pytest.raises(ValueError, match="no rubric entry"):
            fn(slug)


@pytest.mark.parametrize("slug", ["Zea_mays", " zea_mays", "zea mays", "zea_mays\n"])
def test_slug_lookup_is_exact(slug):
    assert dr.taxon_tier("zea_mays") == "moderate"  # positive control
    with pytest.raises(ValueError, match="no rubric entry"):
        dr.taxon_tier(slug)
