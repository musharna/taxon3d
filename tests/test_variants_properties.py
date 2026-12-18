# tests/test_variants_properties.py
"""Property tests for app/variants.py: the invariants `nest_variants` documents, over arbitrary
boards.

tests/test_variants.py pins the hand-picked cases (TRELLIS's three hosts, the GPT-5.6 Sol effort
tiers, the slugless-row regression). This file lets Hypothesis build boards out of known family
members, unrelated slugs, missing/empty slugs, unicode, duplicates, zero-vote rows and tied scores,
and checks what the module promises about every one of them:

  * no row is dropped or duplicated — grouping is presentational;
  * a variant sits under the highest-BT member of ITS OWN family, holds no rank and no medal;
  * two top-level rows never belong to the same family, and a row with no slug never folds;
  * ranks and medals are recomputed over the top level with the same rules as the board;
  * the result does not depend on input order, and nesting the result again changes nothing.

Pure functions only: no database, network, subprocess or GPU. Derandomized and bounded with no
example database, like tests/test_property_fuzz.py, so every run is the same run.
"""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import ranking
from app.variants import FAMILY_OF, family_of, has_family, nest_variants

PROPS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# Slugs a board can carry: every known family member, a few unrelated real-looking slugs, near
# misses of known members (case, whitespace, prefix), unicode, and the two "no slug" values.
_KNOWN = sorted(FAMILY_OF)
_OTHER = ["fal:hyper3d", "fal:triposr", "hunyuan3d-2", "hunyuan3d-3", "trellis-2", "Ünïcødé:模型"]
_NEAR = ["TRELLIS", " trellis", "trellis ", "fal:trellis2", "openrouter-openai-gpt-5-6"]
_SLUGS = st.one_of(
    st.sampled_from(_KNOWN),
    st.sampled_from(_OTHER + _NEAR),
    st.none(),
    st.just(""),
    st.text(min_size=1, max_size=12),
)

# Scores on the board are rounded to 0.1 (finalize_rows), and ties are common on thin boards, so
# draw from a coarse grid that makes equal scores and overlapping CIs likely.
_SCORE = st.integers(min_value=8000, max_value=12000).map(lambda x: x / 10)
_HALF_WIDTH = st.integers(min_value=0, max_value=1500).map(lambda x: x / 10)


@st.composite
def _boards(draw):
    n = draw(st.integers(min_value=0, max_value=12))
    rows = []
    for uid in range(n):
        bt = draw(_SCORE)
        lo_w, hi_w = draw(_HALF_WIDTH), draw(_HALF_WIDTH)
        rows.append(
            {
                "uid": uid,
                "slug": draw(_SLUGS),
                "generator": f"gen-{uid}",
                "bt_score": bt,
                "bt_lower": round(bt - lo_w, 1),
                "bt_upper": round(bt + hi_w, 1),
                "n_games": draw(st.integers(min_value=0, max_value=50)),
            }
        )
    return rows


def _copy(rows):
    return [dict(r) for r in rows]


def _flatten(top):
    out = []
    for r in top:
        out.append(r)
        out.extend(r.get("children", []))
    return out


@PROPS
@given(_boards())
def test_no_row_is_dropped_or_duplicated(rows):
    """Grouping is presentational: every input row is shown exactly once, top-level or nested."""
    top = nest_variants(_copy(rows))

    assert sorted(r["uid"] for r in _flatten(top)) == [r["uid"] for r in rows]
    # Nesting is one level deep: a variant never carries variants of its own.
    assert all(not c.get("children") for r in top for c in r.get("children", []))


@PROPS
@given(_boards())
def test_variants_sit_under_the_best_member_of_their_own_family(rows):
    top = nest_variants(_copy(rows))

    for rep in top:
        assert rep["variant_of"] is None
        for child in rep.get("children", []):
            assert child["slug"], "a row with no slug has no known siblings and never folds"
            assert family_of(child["slug"]) == family_of(rep["slug"])
            assert child["variant_of"] == rep["slug"]
            assert child["podium"] is False
            assert rep["bt_score"] >= child["bt_score"]


@PROPS
@given(_boards())
def test_top_level_rows_are_distinct_families(rows):
    """Two top-level rows never belong to one family, so the top level is exactly one row per
    family present plus one row per slugless entrant."""
    top = nest_variants(_copy(rows))

    keys = [family_of(r["slug"]) for r in top if r.get("slug")]
    assert len(keys) == len(set(keys))
    families_present = {family_of(r["slug"]) for r in rows if r.get("slug")}
    slugless = sum(1 for r in rows if not r.get("slug"))
    assert len(top) == len(families_present) + slugless


@PROPS
@given(_boards())
def test_ranks_and_medals_are_recomputed_over_the_top_level(rows):
    top = nest_variants(_copy(rows))

    scores = [r["bt_score"] for r in top]
    assert scores == sorted(scores, reverse=True)
    ranks = [r["rank"] for r in top]
    assert ranks == ranking.rank_by_ci([(r["bt_lower"], r["bt_upper"]) for r in top])
    if top:
        assert min(ranks) == 1 and max(ranks) <= len(top)

    counts = {k: ranks.count(k) for k in ranks}
    for r in top:
        separated = r["rank"] <= 3 and counts[r["rank"]] == 1
        assert r["podium"] == (r["n_games"] > 0 and separated)
    assert sum(r["podium"] for r in top) <= 3


@PROPS
@given(_boards(), st.randoms(use_true_random=False))
def test_input_order_does_not_change_which_families_are_shown(rows, rnd):
    """The board reaches nest_variants already sorted, but the grouping itself must not depend on
    order: the same families (and the same number of top-level rows) come out either way, and
    when no two members of a family tie on score, the same representative is elected."""
    shuffled = _copy(rows)
    rnd.shuffle(shuffled)

    a = nest_variants(_copy(rows))
    b = nest_variants(shuffled)

    def fams(top):
        return sorted(family_of(r["slug"]) for r in top if r.get("slug"))

    assert fams(a) == fams(b)
    assert len(a) == len(b)

    def reps(top):
        return {family_of(r["slug"]): r["uid"] for r in top if r.get("slug")}

    def tie_free(fam):
        members = [r["bt_score"] for r in rows if r.get("slug") and family_of(r["slug"]) == fam]
        return len(members) == len(set(members))

    ra, rb = reps(a), reps(b)
    for fam in ra:
        if tie_free(fam):
            assert ra[fam] == rb[fam]


@PROPS
@given(_boards())
def test_nesting_is_idempotent(rows):
    """Nesting an already-nested board changes nothing: no new children, same order, same ranks."""
    once = nest_variants(_copy(rows))
    snapshot = [
        (r["uid"], r["rank"], r["podium"], [c["uid"] for c in r.get("children", [])]) for r in once
    ]

    twice = nest_variants(once)

    assert [
        (r["uid"], r["rank"], r["podium"], [c["uid"] for c in r.get("children", [])]) for r in twice
    ] == snapshot


@PROPS
@given(st.one_of(st.text(max_size=40), st.sampled_from(_KNOWN + _OTHER + _NEAR)))
def test_family_of_is_identity_outside_the_map(slug):
    """Matching is exact: an unknown slug (a near miss in case or whitespace included) is its own
    family, and family_of always lands on a key that maps to itself (a fixpoint)."""
    fam = family_of(slug)
    assert has_family(slug) == (slug in FAMILY_OF)
    if not has_family(slug):
        assert fam == slug
    assert family_of(fam) == fam


@pytest.mark.parametrize(
    ("slug", "family", "known"),
    [
        ("trellis", "trellis", True),
        ("fal:trellis", "trellis", True),
        ("replicate:trellis", "trellis", True),
        ("openrouter-openai-gpt-5-6-sol-pro", "openrouter-openai-gpt-5-6-sol", True),
        ("TRELLIS", "TRELLIS", False),  # slugs are canonical lowercase; no case folding
        (" fal:trellis", " fal:trellis", False),
        ("trellis-2", "trellis-2", False),  # TRELLIS 2 is a different model, not a variant
        ("", "", False),
        ("Ünïcødé:模型", "Ünïcødé:模型", False),
    ],
)
def test_family_lookup_table(slug, family, known):
    assert family_of(slug) == family
    assert has_family(slug) is known


def test_an_empty_board_is_empty():
    assert nest_variants([]) == []
