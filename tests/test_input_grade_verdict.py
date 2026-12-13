"""`input_grade._verdict`, pinned over its whole truth table (nightly mutation survivors, #195).

`_verdict` folds the size check, the corner check and the photo grader's own verdict into the
one word `grade_input` returns. Its only tests went through `grade_input` with a grader that said
"good", so the nightly left 8 of its mutants alive: "marginal" and "reject" from the grader were
never passed through, nor a grade that came with a busy background. Every combination is here,
with the exact word each must give.
"""

from __future__ import annotations

import pytest

from app.input_grade import _verdict


def _vlm(verdict: str) -> dict:
    """A grade as `_parse_grade` returns it; `_verdict` reads only its verdict."""
    return {
        "growth_form": "rosette",
        "background_ok": True,
        "view_matches_recipe": True,
        "fill_ok": True,
        "verdict": verdict,
        "reasons": "",
    }


@pytest.mark.parametrize(
    "dims_ok, bg_ok, vlm, want",
    [
        # too small rejects whatever else is said
        (False, True, None, "reject"),
        (False, False, None, "reject"),
        (False, True, _vlm("good"), "reject"),
        (False, True, _vlm("marginal"), "reject"),
        # no grader: the corners decide
        (True, True, None, "good"),
        (True, False, None, "marginal"),
        # a grader's verdict stands, except a "good" over busy corners
        (True, True, _vlm("good"), "good"),
        (True, False, _vlm("good"), "marginal"),
        (True, True, _vlm("marginal"), "marginal"),
        (True, False, _vlm("marginal"), "marginal"),
        (True, True, _vlm("reject"), "reject"),
        (True, False, _vlm("reject"), "reject"),
    ],
)
def test_each_combination_gives_its_verdict(dims_ok, bg_ok, vlm, want):
    assert _verdict(dims_ok, bg_ok, vlm) == want
