"""Property tests over `app/main.py`'s pure helpers: the invariants each one documents.

Derandomized, as in tests/test_property_fuzz.py, so a run is reproducible and a failure
reproduces from the test name alone.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import config, main, paradigms, service

FAST = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_rate = st.floats(0.0, 1.0, allow_nan=False)
_series = st.lists(st.one_of(st.none(), _rate), max_size=24)


# ------------------------------------------------------------------ avatar tile


# Plain st.text() rarely draws a letter that upper-cases to more than one character, which is the
# case the tile got wrong, so those letters are mixed in on purpose.
_EXPANDING = "ßﬁﬂŉǰΐ"
_names = st.one_of(st.text(), st.text(alphabet="ab1é" + _EXPANDING + " /_-(·", max_size=8))


@FAST
@given(_names)
def test_avatar_initials_are_always_two_upper_case_characters(name):
    initials = main._avatar_initials(name)
    assert len(initials) == 2, (name, initials)
    assert initials == initials.upper()


@FAST
@given(_names)
def test_avatar_initials_ignore_everything_from_the_first_parenthesis(name):
    assert main._avatar_initials(name) == main._avatar_initials(name + " (host)")


@FAST
@given(st.text())
def test_avatar_hue_is_a_stable_degree(key):
    hue = main._avatar_hue(key)
    assert 0 <= hue < 360
    assert hue == main._avatar_hue(key)


# ------------------------------------------------------------------ trend sparkline


def _points(polyline: str) -> list[tuple[float, float]]:
    return [tuple(map(float, p.split(","))) for p in polyline.split()]


@FAST
@given(_series, st.integers(1, 400), st.integers(8, 200))
def test_trend_polyline_spans_the_box_and_never_leaves_it(values, width, height):
    pts = _points(main._trend_polyline(values, width, height))
    if all(v is None for v in values):
        assert pts == [(0.0, round(height / 2, 1)), (float(width), round(height / 2, 1))]
        return
    assert len(pts) == len(values)
    xs = [x for x, _ in pts]
    assert xs == sorted(xs) and xs[0] == 0.0
    if len(values) > 1:
        assert xs[-1] == pytest.approx(width, abs=0.051)
    for _, y in pts:
        assert 2.0 - 0.051 <= y <= height - 2.0 + 0.051


@FAST
@given(_series)
def test_trend_polyline_carries_the_last_value_across_gaps(values):
    """A None period repeats the previous point's height (or the midline before any value): it
    never invents a dip to 0%."""
    pts = _points(main._trend_polyline(values))
    if all(v is None for v in values):
        return
    for i, v in enumerate(values):
        if v is None:
            expected = pts[i - 1][1] if i else 10.0
            assert pts[i][1] == expected


@FAST
@given(_series)
def test_trend_title_lists_exactly_the_periods_with_votes(values):
    title = main._trend_title(values)
    known = [v for v in values if v is not None]
    if not known:
        assert title == "No vote history yet"
    else:
        assert title.count("%") == len(known)
        assert title.startswith("Win-rate by period: ")


@FAST
@given(_series)
def test_momentum_is_antisymmetric_in_time(values):
    flip = {"up": "down", "down": "up", "flat": "flat"}
    assert main._momentum(values) in flip
    assert main._momentum(values[::-1]) == flip[main._momentum(values)]


# ------------------------------------------------------------------ board enrichment + ranking

_paradigm = st.sampled_from(["image_recon", "text_native", "agentic", "procedural_llm"])


@st.composite
def _rated_rows(draw):
    n = draw(st.integers(0, 12))
    rows = []
    for i in range(n):
        lo = draw(st.floats(-500, 500, allow_nan=False))
        width = draw(st.floats(0, 300, allow_nan=False))
        score = draw(st.floats(lo, lo + width, allow_nan=False))
        rows.append(
            {
                "generator": f"g{i}",
                "slug": draw(st.one_of(st.none(), st.just(f"g{i}"))),
                "generator_id": i,
                "kind": draw(st.sampled_from(["model", "baseline"])),
                "paradigm": draw(_paradigm),
                "bt_lower": lo,
                "bt_upper": lo + width,
                "bt_score": score,
                "n_games": draw(st.integers(0, 40)),
            }
        )
    return rows


@FAST
@given(_rated_rows())
def test_group_rank_judge_rows_ranks_within_each_paradigm(rows):
    ids_in = sorted(r["generator_id"] for r in rows)
    out = main._group_rank_judge_rows([dict(r) for r in rows])
    assert sorted(r["generator_id"] for r in out) == ids_in
    order = [r["paradigm"] for r in out]
    assert order == sorted(order)  # grouped, groups in name order
    for p in set(order):
        grp = [r for r in out if r["paradigm"] == p]
        assert [r["bt_score"] for r in grp] == sorted((r["bt_score"] for r in grp), reverse=True)
        # The rank is CI-grouped ("Rank (UB)"), not the position: a wide-interval row can share
        # rank 1 below a narrower row ranked 2 (see the PR's "Needs owner decision"). What holds
        # is the definition itself, and that the top point score is never outranked.
        assert grp[0]["rank"] == 1
        for r in grp:
            assert r["rank"] == 1 + sum(1 for o in grp if o["bt_lower"] > r["bt_upper"])
            assert -0.051 <= r["ci_left"] <= 100.051
            assert -0.051 <= r["ci_point"] <= 100.051
            assert r["ci_left"] + r["ci_width"] <= 100.11


@FAST
@given(_rated_rows())
def test_enrich_awards_a_medal_only_for_a_rated_unshared_top_three_rank(rows):
    ranked = service.finalize_rows([dict(r) for r in rows])
    out = main._enrich_leaderboard_rows(ranked, {})
    medals = [r for r in out if r["podium"]]
    assert len(medals) <= 3
    assert len({r["rank"] for r in medals}) == len(medals)
    for r in medals:
        assert r["n_games"] > 0 and r["rank"] <= 3
    for r in out:
        assert r["provisional"] is (r["n_games"] < service.FIRM_VOTE_THRESHOLD)
        assert r["detail_url"] == (f"/models/{r['slug']}" if r["slug"] else "#")
        assert r["provenance"] == ([] if r["kind"] == "baseline" else r["provenance"])


# ------------------------------------------------------------------ /models sections


@st.composite
def _cards(draw):
    names = draw(st.lists(st.text(min_size=1, max_size=5), unique=True, max_size=10))
    pool = list(paradigms.PARADIGMS) + ["", None, "not-registered"]
    return [
        {"name": n, "paradigm": draw(st.sampled_from(pool)), "votes": draw(st.integers(0, 3))}
        for n in names
    ]


@FAST
@given(_cards(), st.booleans())
def test_model_sections_partition_the_cards_by_modality(cards, show_all):
    sections = main._model_sections(cards, show_all)
    assert sum(s["model_count"] for s in sections) == len(cards)
    shown = [c["name"] for s in sections for c in s["cards"]]
    expect = [c["name"] for c in cards if show_all or c["votes"] > 0]
    assert sorted(shown) == sorted(expect)
    keys = [s["paradigm"] for s in sections]
    assert len(keys) == len(set(keys))
    assert None not in keys[:-1]  # "Unclassified" is last when present
    for s in sections:
        public = paradigms.is_valid_paradigm(s["paradigm"]) and (
            s["paradigm"] not in config.APP_HIDDEN_PARADIGMS
        )
        assert s["board_url"] == (f"/leaderboard/{s['paradigm']}" if public else None)
        assert s["rated_count"] <= s["model_count"]


# ------------------------------------------------------------------ path predicates + JSON-LD


@FAST
@given(st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=30))
def test_a_path_is_never_both_a_cacheable_page_and_an_asset(tail):
    for path in ("/" + tail, "/static/" + tail, "/models/" + tail, "/media/" + tail):
        assert not (main._is_cacheable_page(path) and main._is_asset(path))


_version = st.from_regex(r"20[0-9]{2}\.[0-9]{1,2}-v[0-9]{1,3}", fullmatch=True)


@FAST
@given(st.lists(_version, unique=True, max_size=6))
def test_release_order_is_numeric_and_the_newest_names_the_record(names):
    ordered = sorted((PurePosixPath(n) for n in names), key=main._release_order, reverse=True)
    nums = [tuple(int(x) for x in re.findall(r"[0-9]+", p.name)) for p in ordered]
    assert nums == sorted(nums, reverse=True)
    releases = [{"version": p.name, "version_text": ""} for p in ordered]
    ld = main._dataset_jsonld(releases)
    if releases:
        assert ld["version"] == releases[0]["version"]
    downloads = [d["name"] for d in ld.get("distribution", []) if "Hugging" not in d["name"]]
    assert downloads == [r["version"] for r in releases]


# ------------------------------------------------------------------ session ids


@FAST
@given(st.text(max_size=80))
def test_only_a_minted_shape_is_a_session_id(value):
    assert main._is_session_id(value) is (re.fullmatch(r"[0-9a-f]{32}", value) is not None)


def test_a_minted_session_id_is_a_session_id():
    import uuid

    assert all(main._is_session_id(uuid.uuid4().hex) for _ in range(50))
    assert not main._is_session_id(None)
