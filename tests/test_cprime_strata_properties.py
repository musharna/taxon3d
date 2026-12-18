# tests/test_cprime_strata_properties.py
"""Property and table tests for the Study C′ sampling frame (scripts/paper/cprime_strata.py).

Every property is derandomized so a red run reproduces. Populations are generated the way
build_populations produces them unless a test says otherwise: each stratum a list of distinct
output ids, no id in two strata."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scripts.paper.cprime_strata import (
    _COMPLETENESS_REJECTS,
    _SEMANTIC_REJECTS,
    EXCLUDED_FORMAT,
    FORMAT_REASONS,
    STRATA,
    _largest_remainder,
    anonymize,
    assign_stratum,
    draw_calibration,
    plan_sample,
)

PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

# The structural reasons the frame was registered over: admit, the one degenerate reject, and
# both spellings of the format exclusion. Other codes app/structural.py can emit (too_small,
# non_finite, unreadable) fall outside STRATA; see the PR's "Needs owner decision".
FRAME_STRUCTURAL = st.sampled_from(["", "degenerate_bbox", *sorted(FORMAT_REASONS)])
ANY_TEXT = st.one_of(st.none(), st.text(max_size=12))
COMPLETENESS = st.one_of(
    ANY_TEXT,
    st.sampled_from(["complete", "partial-organism", *sorted(_COMPLETENESS_REJECTS)]),
)
SEMANTIC = st.one_of(ANY_TEXT, st.sampled_from(["ok", "uncertain", *sorted(_SEMANTIC_REJECTS)]))


# --------------------------------------------------------------------------- assign_stratum


@PROPS
@given(admitted=st.booleans(), s=FRAME_STRUCTURAL, m=SEMANTIC, c=COMPLETENESS)
def test_assign_stratum_lands_in_the_frame_or_refuses(admitted, s, m, c):
    """Over the registered structural reasons, every output is admitted, excluded on format, in
    exactly one stratum, or refused with ValueError (a completeness-only reject)."""
    try:
        got = assign_stratum(
            admitted=admitted, structural_reason=s, semantic_code=m, completeness_category=c
        )
    except ValueError:
        assert not admitted and not s and m not in _SEMANTIC_REJECTS
        return
    assert got in STRATA or got == EXCLUDED_FORMAT
    if admitted:
        assert got == "admitted"
    elif s in FORMAT_REASONS:
        assert got == EXCLUDED_FORMAT
    elif s:
        assert got == f"struct_{s}"
    elif c == "complete":
        assert got == f"novel_{m}"
    elif c in _COMPLETENESS_REJECTS:
        assert got == "sem_also_completeness"
    else:
        assert got == "sem_only_other"


@PROPS
@given(s=FRAME_STRUCTURAL, m=SEMANTIC, c=COMPLETENESS)
def test_admitted_wins_over_every_verdict(s, m, c):
    """Admission is the gate composer's call; a stale reject row never moves an admitted output."""
    got = assign_stratum(
        admitted=True, structural_reason=s, semantic_code=m, completeness_category=c
    )
    assert got == "admitted"


@pytest.mark.parametrize("reason", sorted(FORMAT_REASONS))
@pytest.mark.parametrize("semantic", ["multiple", "ok", None])
def test_a_format_reject_is_excluded_whatever_the_semantic_judge_said(reason, semantic):
    got = assign_stratum(
        admitted=False,
        structural_reason=reason,
        semantic_code=semantic,
        completeness_category="complete",
    )
    assert got == EXCLUDED_FORMAT


@pytest.mark.parametrize("semantic", [None, "", "ok", "uncertain", "Multiple", "multiple "])
def test_a_reject_no_semantic_code_explains_is_refused(semantic):
    """Only the three exact semantic reject codes classify; a near miss is refused, not guessed."""
    with pytest.raises(ValueError, match="completeness-only rejects are out of scope"):
        assign_stratum(
            admitted=False,
            structural_reason="",
            semantic_code=semantic,
            completeness_category="complete",
        )


def test_assign_stratum_error_names_the_verdicts_even_in_unicode():
    with pytest.raises(ValueError) as e:
        assign_stratum(
            admitted=False,
            structural_reason="",
            semantic_code="ок",
            completeness_category="фрагмент",
        )
    assert "'ок'" in str(e.value) and "'фрагмент'" in str(e.value)


# ---------------------------------------------------------------------- _largest_remainder


COUNTS = st.dictionaries(st.integers(0, 50), st.integers(0, 200), max_size=8)


@PROPS
@given(counts=COUNTS, data=st.data())
def test_largest_remainder_hands_out_exactly_total_within_one_of_quota(counts, data):
    n = sum(counts.values())
    total = data.draw(st.integers(0, n))
    alloc = _largest_remainder(counts, total)
    assert set(alloc) == set(counts)
    assert sum(alloc.values()) == total
    for k, c in counts.items():
        assert 0 <= alloc[k] <= c
        if n:
            quota = Fraction(total * c, n)
            assert abs(alloc[k] - quota) < 1


@PROPS
@given(counts=COUNTS, extra=st.integers(1, 100))
def test_largest_remainder_fills_every_cell_when_total_exceeds_the_population(counts, extra):
    """Never exceeding a cell wins over handing out `total`."""
    alloc = _largest_remainder(counts, sum(counts.values()) + extra)
    assert alloc == counts


@pytest.mark.parametrize(
    "counts,total,expected",
    [
        ({}, 5, {}),
        ({"a": 0, "b": 0}, 3, {"a": 0, "b": 0}),
        ({"a": 60, "b": 30}, 30, {"a": 20, "b": 10}),
        ({"a": 1, "b": 1}, 1, {"a": 1, "b": 0}),  # exact .5 tie: broken by key
        ({"a": 1, "b": 1, "c": 1}, 0, {"a": 0, "b": 0, "c": 0}),
        ({"a": 2, "b": 2, "c": 2}, 6, {"a": 2, "b": 2, "c": 2}),
        ({"a": 5, "b": 3}, 10, {"a": 5, "b": 3}),
    ],
)
def test_largest_remainder_table(counts, total, expected):
    assert _largest_remainder(counts, total) == expected


# ----------------------------------------------------------------------------- plan_sample


@st.composite
def frames(draw, *, max_per_stratum=25):
    """(populations, targets, task_of) with distinct ids across the whole frame."""
    sizes = draw(
        st.lists(st.integers(0, max_per_stratum), min_size=len(STRATA), max_size=len(STRATA))
    )
    ids = iter(draw(st.permutations(range(sum(sizes)))))
    pops = {s: [next(ids) for _ in range(k)] for s, k in zip(STRATA, sizes)}
    targets = {s: draw(st.integers(-2, max_per_stratum + 3)) for s in STRATA}
    n_tasks = draw(st.integers(1, 5))
    task_of = {oid: draw(st.integers(0, n_tasks - 1)) for lst in pops.values() for oid in lst}
    return pops, targets, task_of


@PROPS
@given(frame=frames(), seed=st.integers(0, 2**32))
def test_plan_sample_draws_min_target_population_per_stratum_without_repeats(frame, seed):
    pops, targets, task_of = frame
    rows = plan_sample(pops, targets, task_of=task_of, seed=seed)
    ids = [r["output_id"] for r in rows]
    assert len(ids) == len(set(ids))
    per = Counter(r["stratum"] for r in rows)
    for s in STRATA:
        assert per[s] == max(0, min(targets[s], len(pops[s])))
    for r in rows:
        assert r["output_id"] in pops[r["stratum"]]
        assert 0 < r["inclusion_prob"] <= 1


@PROPS
@given(frame=frames(), seed=st.integers(0, 2**32))
def test_plan_sample_inclusion_prob_is_sampled_over_population_of_its_cell(frame, seed):
    """The recorded probability is exactly what the design gives: k/N for the stratum, and for
    `admitted` k/N of the item's task cell. Checked in exact arithmetic."""
    pops, targets, task_of = frame
    rows = plan_sample(pops, targets, task_of=task_of, seed=seed)
    sampled_cell = Counter(
        (r["stratum"], task_of[r["output_id"]] if r["stratum"] == "admitted" else None)
        for r in rows
    )
    for r in rows:
        if r["stratum"] == "admitted":
            t = task_of[r["output_id"]]
            cell = [o for o in pops["admitted"] if task_of[o] == t]
            k = sampled_cell[("admitted", t)]
        else:
            cell = pops[r["stratum"]]
            k = sampled_cell[(r["stratum"], None)]
        assert r["inclusion_prob"] == k / len(cell)


@PROPS
@given(frame=frames(), seed=st.integers(0, 2**32), data=st.data())
def test_plan_sample_ignores_population_order_and_repeats(frame, seed, data):
    """A population is a set: shuffling it or listing an id twice draws the same sample."""
    pops, targets, task_of = frame
    base = plan_sample(pops, targets, task_of=task_of, seed=seed)
    noisy = {}
    for s, lst in pops.items():
        reps = data.draw(st.lists(st.sampled_from(lst), max_size=4)) if lst else []
        noisy[s] = data.draw(st.permutations(lst + reps))
    assert plan_sample(noisy, targets, task_of=task_of, seed=seed) == base


@PROPS
@given(frame=frames(), seed=st.integers(0, 2**32))
def test_plan_sample_is_a_pure_function_of_its_inputs(frame, seed):
    pops, targets, task_of = frame
    snapshot = ({s: list(v) for s, v in pops.items()}, dict(targets), dict(task_of))
    a = plan_sample(pops, targets, task_of=task_of, seed=seed)
    assert (pops, targets, task_of) == snapshot  # inputs untouched
    assert plan_sample(pops, targets, task_of=task_of, seed=seed) == a


def test_plan_sample_ignores_keys_outside_the_frame():
    """Pinned current behaviour (see the PR's "Needs owner decision"): a population or target
    named outside STRATA contributes nothing; the valid strata still draw."""
    rows = plan_sample(
        {"struct_too_small": [1, 2], "novel_multiple": [3, 4]},
        {"struct_too_small": 2, "novel_multiple": 1, "admited": 5},
        task_of={},
        seed=0,
    )
    assert [r["stratum"] for r in rows] == ["novel_multiple"]


def test_plan_sample_on_an_empty_frame_is_empty():
    assert plan_sample({}, {s: 5 for s in STRATA}, task_of={}, seed=0) == []
    assert plan_sample({s: [] for s in STRATA}, {}, task_of={}, seed=0) == []


def test_plan_sample_admitted_item_without_a_task_fails_loud():
    """An admitted output whose task is unknown cannot be given a cell, so no inclusion
    probability can be recorded for it."""
    with pytest.raises(KeyError):
        plan_sample({"admitted": [1, 2]}, {"admitted": 1}, task_of={1: 0}, seed=0)


# ----------------------------------------------------------------------- draw_calibration


@PROPS
@given(
    frame=frames(max_per_stratum=12),
    seed=st.integers(0, 2**32),
    n=st.integers(-1, 40),
    data=st.data(),
)
def test_draw_calibration_is_spare_disjoint_and_round_robin(frame, seed, n, data):
    pops, _, _ = frame
    every = [oid for lst in pops.values() for oid in lst]
    main_ids = set(data.draw(st.lists(st.sampled_from(every), unique=True))) if every else set()
    rows = draw_calibration(pops, main_ids, n=n, seed=seed)
    spare = {s: set(pops[s]) - main_ids for s in STRATA}
    ids = [r["output_id"] for r in rows]
    assert len(ids) == len(set(ids))
    assert not set(ids) & main_ids
    assert len(rows) == max(0, min(n, sum(len(v) for v in spare.values())))
    assert all(r["inclusion_prob"] == 0.0 for r in rows)
    for r in rows:
        assert r["output_id"] in spare[r["stratum"]]
    got = Counter(r["stratum"] for r in rows)
    # Round robin: a stratum that still had spare items trails no other stratum by more than one.
    for s in STRATA:
        if got[s] < len(spare[s]):
            assert all(got[s] >= got[t] - 1 for t in STRATA)


def test_draw_calibration_with_nothing_spare_is_empty():
    pops = {"admitted": [1, 2], "novel_multiple": [3]}
    assert draw_calibration(pops, {1, 2, 3}, n=5, seed=0) == []
    assert draw_calibration({}, set(), n=5, seed=0) == []


# ----------------------------------------------------------------------------- anonymize


@PROPS
@given(
    ids=st.lists(st.integers(-(10**9), 10**9), max_size=60),
    seed=st.integers(0, 2**32),
    prefix=st.text(max_size=3),
)
def test_anonymize_is_a_dense_seeded_bijection(ids, seed, prefix):
    m = anonymize(ids, seed=seed, prefix=prefix)
    distinct = set(ids)
    assert set(m) == distinct
    assert sorted(m.values()) == sorted(f"{prefix}{i:03d}" for i in range(1, len(distinct) + 1))
    assert m == anonymize(ids, seed=seed, prefix=prefix)


def test_anonymize_past_999_widens_and_stays_unique():
    m = anonymize(list(range(1200)), seed=1)
    assert len(set(m.values())) == 1200
    assert {"c001", "c999", "c1000", "c1200"} <= set(m.values())


def test_anonymize_does_not_mutate_its_input():
    ids = [3, 1, 2]
    anonymize(ids, seed=9)
    assert ids == [3, 1, 2]
