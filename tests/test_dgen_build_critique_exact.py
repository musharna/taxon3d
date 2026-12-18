"""Exact text for `dgen.build_critique`, the instruction list fed to the next D-Gen round (#195).

The old tests asked whether a few words appeared in the critique, so the line wording, the order,
the separator, the error truncation and every default could change unseen. Each test here
compares the whole critique with a literal.
"""

from __future__ import annotations

from app.dgen import build_critique

TRAITS = [
    {"key": "leaf_form", "trait_class": "organ_shape", "expected": "trifoliate leaves"},
    {"key": "has_pod", "trait_class": "presence", "expected": "seed pods present"},
    {"key": "no_expect", "trait_class": "presence"},
]
COMPLETE = {"category": "complete", "missing_organs": []}


def test_every_kind_of_line_in_order():
    rows = [
        {"trait_key": "leaf_form", "verdict": "absent"},
        {"trait_key": "ok_one", "verdict": "present_correct"},
        {"trait_key": "skip", "verdict": "not_assessable"},
        {"trait_key": "has_pod", "verdict": "present_wrong"},
    ]
    crit = build_critique(
        rows,
        TRAITS,
        {"category": "partial-organism", "missing_organs": ["foliage", "reproductive_pod"]},
        "timeout",
        "took too long",
    )
    assert crit == (
        "The script failed to run (status: timeout). Fix this error:\n"
        "took too long\n"
        "FIX leaf_form (missing): expected trifoliate leaves\n"
        "FIX has_pod (botanically wrong): expected seed pods present\n"
        "The plant is not complete (currently: partial-organism); build the whole plant body "
        "(missing: foliage, reproductive_pod)."
    )


def test_nothing_to_fix_is_empty_and_ok_status_adds_no_line():
    rows = [{"trait_key": "leaf_form", "verdict": "present_correct"}]
    assert build_critique(rows, TRAITS, COMPLETE, "ok", "ignored stderr") == ""
    # an empty status is not a failure either
    assert build_critique(rows, TRAITS, COMPLETE, "", "ignored stderr") == ""
    # positive control: the same inputs with a failed status give the error line
    assert build_critique(rows, TRAITS, COMPLETE, "error", "boom") == (
        "The script failed to run (status: error). Fix this error:\nboom"
    )


def test_run_error_is_cut_to_its_last_1500_chars_and_none_reads_as_empty():
    # the tail is kept: a Blender traceback ends with the exception (see repair_prompt)
    err = "q" * 100 + "zy" + "x" * 1499
    assert build_critique([], TRAITS, COMPLETE, "error", err) == (
        "The script failed to run (status: error). Fix this error:\n" + "y" + "x" * 1499
    )
    assert build_critique([], TRAITS, COMPLETE, "error", None) == (
        "The script failed to run (status: error). Fix this error:\n"
    )


def test_unknown_or_missing_keys_read_as_empty():
    rows = [
        {"verdict": "absent"},  # no trait_key
        {"trait_key": "not_in_rubric", "verdict": "present_wrong"},
        {"trait_key": "no_expect", "verdict": "absent"},  # rubric row has no "expected"
    ]
    assert build_critique(rows, TRAITS, COMPLETE, "ok", "") == (
        "FIX  (missing): expected \n"
        "FIX not_in_rubric (botanically wrong): expected \n"
        "FIX no_expect (missing): expected "
    )


def test_incomplete_with_no_missing_organs_names_the_vegetative_body():
    for comp in (
        {"category": "fragment", "missing_organs": []},
        {"category": "fragment", "missing_organs": None},
        {"category": "fragment"},
    ):
        assert build_critique([], TRAITS, comp, "ok", "") == (
            "The plant is not complete (currently: fragment); build the whole plant body "
            "(missing: the vegetative body)."
        )


def test_no_category_or_no_completeness_adds_no_line():
    assert build_critique([], TRAITS, {"category": "", "missing_organs": ["x"]}, "ok", "") == ""
    assert build_critique([], TRAITS, {"missing_organs": ["x"]}, "ok", "") == ""
    assert build_critique([], TRAITS, None, "ok", "") == ""
    assert build_critique([], TRAITS, {}, "ok", "") == ""
    # positive control: a category alone is enough
    assert build_critique([], TRAITS, {"category": "isolated-organ"}, "ok", "") == (
        "The plant is not complete (currently: isolated-organ); build the whole plant body "
        "(missing: the vegetative body)."
    )
