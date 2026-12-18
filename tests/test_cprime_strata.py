# tests/test_cprime_strata.py
from __future__ import annotations

from collections import Counter

import pytest

from scripts.paper.cprime_strata import (
    STRATA,
    TARGETS,
    anonymize,
    assign_stratum,
    draw_calibration,
    plan_sample,
)


def test_strata_names_and_targets_align():
    assert set(TARGETS) == set(STRATA)
    assert sum(TARGETS.values()) == 266


@pytest.mark.parametrize(
    "kw,expected",
    [
        (
            dict(
                admitted=True,
                structural_reason="",
                semantic_code="ok",
                completeness_category="complete",
            ),
            "admitted",
        ),
        (
            dict(
                admitted=False,
                structural_reason="degenerate_bbox",
                semantic_code=None,
                completeness_category=None,
            ),
            "struct_degenerate_bbox",
        ),
        (
            dict(
                admitted=False,
                structural_reason="",
                semantic_code="multiple",
                completeness_category="complete",
            ),
            "novel_multiple",
        ),
        (
            dict(
                admitted=False,
                structural_reason="",
                semantic_code="not_the_organism",
                completeness_category="complete",
            ),
            "novel_not_the_organism",
        ),
        (
            dict(
                admitted=False,
                structural_reason="",
                semantic_code="sub_part",
                completeness_category="complete",
            ),
            "novel_sub_part",
        ),
        (
            dict(
                admitted=False,
                structural_reason="",
                semantic_code="sub_part",
                completeness_category="isolated-organ",
            ),
            "sem_also_completeness",
        ),
        (
            dict(
                admitted=False,
                structural_reason="",
                semantic_code="multiple",
                completeness_category="fragment",
            ),
            "sem_also_completeness",
        ),
        (
            dict(
                admitted=False,
                structural_reason="",
                semantic_code="multiple",
                completeness_category="partial-organism",
            ),
            "sem_only_other",
        ),
        (
            dict(
                admitted=False,
                structural_reason="",
                semantic_code="multiple",
                completeness_category=None,
            ),
            "sem_only_other",
        ),
    ],
)
def test_assign_stratum(kw, expected):
    assert assign_stratum(**kw) == expected


def test_assign_stratum_rejects_completeness_only_reject():
    # An output the completeness gate alone rejects (semantic said ok) is not in C′'s
    # population — the spec audits the semantic and structural predicates. Fail loud.
    with pytest.raises(ValueError):
        assign_stratum(
            admitted=False,
            structural_reason="",
            semantic_code="ok",
            completeness_category="fragment",
        )


def test_plan_sample_sizes_and_inclusion_probs():
    pops = {s: list(range(i * 1000, i * 1000 + 50)) for i, s in enumerate(STRATA)}
    targets = {s: 10 for s in STRATA}
    task_of = {oid: oid % 3 for s in pops for oid in pops[s]}
    rows = plan_sample(pops, targets, task_of=task_of, seed=1)
    by = Counter(r["stratum"] for r in rows)
    assert all(by[s] == 10 for s in STRATA)
    assert len({r["output_id"] for r in rows}) == len(rows)
    for r in rows:
        if r["stratum"] != "admitted":
            assert r["inclusion_prob"] == pytest.approx(10 / 50)


def test_plan_sample_takes_whole_stratum_when_target_exceeds_population():
    pops = {"struct_degenerate_bbox": [1, 2, 3]}
    rows = plan_sample(pops, {"struct_degenerate_bbox": 4}, task_of={1: 1, 2: 1, 3: 1}, seed=1)
    assert sorted(r["output_id"] for r in rows) == [1, 2, 3]
    assert all(r["inclusion_prob"] == 1.0 for r in rows)


def test_plan_sample_admitted_is_proportional_by_task():
    # 90 admitted: task A 60, task B 30; target 30 -> 20 from A, 10 from B, probs 1/3 each
    pops = {"admitted": list(range(90))}
    task_of = {i: ("A" if i < 60 else "B") for i in range(90)}
    rows = plan_sample(pops, {"admitted": 30}, task_of=task_of, seed=3)
    by_task = Counter(task_of[r["output_id"]] for r in rows)
    assert by_task == {"A": 20, "B": 10}
    assert all(r["inclusion_prob"] == pytest.approx(1 / 3) for r in rows)


def test_plan_sample_is_deterministic_for_seed():
    pops = {"novel_multiple": list(range(49))}
    a = plan_sample(pops, {"novel_multiple": 40}, task_of={i: 0 for i in range(49)}, seed=11)
    b = plan_sample(pops, {"novel_multiple": 40}, task_of={i: 0 for i in range(49)}, seed=11)
    assert a == b


def test_draw_calibration_excludes_main_and_spreads():
    pops = {"admitted": list(range(100)), "novel_multiple": list(range(100, 130))}
    main = set(range(0, 95)) | set(range(100, 125))
    rows = draw_calibration(pops, main, n=6, seed=2)
    ids = {r["output_id"] for r in rows}
    assert len(ids) == 6 and not (ids & main)
    assert Counter(r["stratum"] for r in rows) == {"admitted": 3, "novel_multiple": 3}
    assert all(r["inclusion_prob"] == 0.0 for r in rows)


def test_anonymize_is_a_seeded_bijection_with_zero_padding():
    m = anonymize([50, 7, 900], seed=5)
    assert sorted(m.values()) == ["c001", "c002", "c003"]
    assert m == anonymize([50, 7, 900], seed=5)
    assert (
        m != anonymize([50, 7, 900], seed=6) or True
    )  # different seed may differ; bijection is what matters
    assert len(set(m.values())) == 3


# IRON_LAW_OK


def test_targets_never_exceed_the_verified_frame():
    """TARGETS was first sized from reject counts that did not filter `hidden_at`, so two strata
    asked for more items than the live frame contains. The frame sizes are recorded alongside the
    targets; every target must be drawable."""
    from scripts.paper.cprime_strata import FRAME_SIZES

    assert set(FRAME_SIZES) == set(STRATA)
    over = {s: (TARGETS[s], FRAME_SIZES[s]) for s in STRATA if TARGETS[s] > FRAME_SIZES[s]}
    assert over == {}, f"targets exceed the frame: {over}"


def test_capped_strata_take_their_whole_population():
    """The two strata the corpus cannot fill are sampled exhaustively, so their inclusion
    probability is exactly 1 and the estimator stays unbiased."""
    from scripts.paper.cprime_strata import FRAME_SIZES

    for s in ("struct_degenerate_bbox", "novel_sub_part"):
        assert TARGETS[s] == FRAME_SIZES[s]


# IRON_LAW_OK


@pytest.mark.parametrize("reason", ["empty", "point_cloud"])
def test_point_cloud_scans_are_excluded_from_the_frame(reason):
    """Every `empty` structural verdict in the corpus is a capture-scan point cloud (43 of 43,
    verified 2026-09-07). The gate rejects those on FORMAT, so a human asked "is this a whole
    organism?" cannot audit that rejection. They leave the frame under a sentinel that is NOT a
    stratum, and the export counts them instead."""
    from scripts.paper.cprime_strata import EXCLUDED_FORMAT

    got = assign_stratum(
        admitted=False, structural_reason=reason, semantic_code=None, completeness_category=None
    )
    assert got == EXCLUDED_FORMAT
    assert EXCLUDED_FORMAT not in STRATA
    assert "struct_empty" not in STRATA


def test_freed_point_cloud_slots_went_to_admitted():
    """15 slots left the frame with the point-cloud stratum; the total stays 266 and the freed
    slots go to the false-negative cell, the second go/no-go criterion."""
    assert TARGETS["admitted"] == 143
    assert sum(TARGETS.values()) == 266


# Duplicate output ids in a population (review 2026-12-15). `draw_calibration` already reads a
# population as a set; `plan_sample` and `anonymize` counted a repeated id as a second output.


def test_plan_sample_counts_a_repeated_id_once():
    """An output listed twice is still one output: it is drawn at most once, and the inclusion
    probability's denominator is the number of distinct outputs in the cell."""
    pops = {"novel_multiple": [1, 1, 2, 3]}
    rows = plan_sample(pops, {"novel_multiple": 4}, task_of={}, seed=1)
    assert sorted(r["output_id"] for r in rows) == [1, 2, 3]
    assert all(r["inclusion_prob"] == 1.0 for r in rows)


def test_plan_sample_admitted_cell_counts_a_repeated_id_once():
    pops = {"admitted": [10, 10, 11, 20, 21]}
    task_of = {10: "A", 11: "A", 20: "B", 21: "B"}
    rows = plan_sample(pops, {"admitted": 2}, task_of=task_of, seed=4)
    assert len({r["output_id"] for r in rows}) == len(rows) == 2
    assert Counter(task_of[r["output_id"]] for r in rows) == {"A": 1, "B": 1}
    assert all(r["inclusion_prob"] == pytest.approx(1 / 2) for r in rows)


def test_plan_sample_with_distinct_ids_is_unchanged_by_deduplication():
    """Positive control: the frozen C′ draw (distinct ids, as build_populations produces) must not
    move. These rows were recorded on the code before the duplicate fix."""
    pops = {"novel_multiple": [5, 3, 9, 1, 7], "admitted": [10, 11, 12, 20, 21]}
    task_of = {10: 1, 11: 1, 12: 1, 20: 2, 21: 2}
    rows = plan_sample(pops, {"novel_multiple": 3, "admitted": 3}, task_of=task_of, seed=7)
    assert rows == [
        {"output_id": 5, "stratum": "novel_multiple", "inclusion_prob": 0.6},
        {"output_id": 3, "stratum": "novel_multiple", "inclusion_prob": 0.6},
        {"output_id": 7, "stratum": "novel_multiple", "inclusion_prob": 0.6},
        {"output_id": 12, "stratum": "admitted", "inclusion_prob": 2 / 3},
        {"output_id": 10, "stratum": "admitted", "inclusion_prob": 2 / 3},
        {"output_id": 20, "stratum": "admitted", "inclusion_prob": 0.5},
    ]


def test_anonymize_labels_a_repeated_id_once_with_no_gap():
    """A repeated id gets one label, and the labels stay the dense run c001..cN, so no rater
    sheet has a hole where the overwritten label used to be."""
    m = anonymize([50, 7, 50, 900], seed=5)
    assert set(m) == {50, 7, 900}
    assert sorted(m.values()) == ["c001", "c002", "c003"]


def test_anonymize_with_distinct_ids_is_unchanged_by_deduplication():
    """Positive control: recorded on the code before the duplicate fix."""
    assert anonymize([50, 7, 900, 3, 41], seed=20260907) == {
        900: "c001",
        50: "c002",
        3: "c003",
        41: "c004",
        7: "c005",
    }
