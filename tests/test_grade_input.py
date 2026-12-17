"""`input_grade.grade_input`, pinned to whole results (nightly mutation survivors, #195).

`grade_input` is the grader `scripts/advise_inputs.py` and the completeness pipeline call: it
runs the heuristics, asks the photo grader when it may, and folds both into a `GradeResult`. Its
tests read a boolean or two and searched the reasons for a substring ("resolution", "seed
says"), so the nightly left 17 of its mutants alive: the wording of every reason, which flag a
"VLM: ... is false" names, the recipe minimum the size is checked against, the arguments the
grader is called with and whether `heuristics_only` stops the call could all change with no test
failing. Every test here compares the whole `GradeResult`.

The grader is replaced by a recorder in each test, so no test reaches the network; the photos are
PNGs a few pixels across whose corner spread is worked out by hand (see
test_input_grade_heuristics.py).
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app import input_grade
from app.input_grade import GradeResult, grade_input
from app.morphology import StrategyEntry


def _png(arr: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr.astype("uint8"), "RGB").save(b, "PNG")
    return b.getvalue()


# 20 x 12, every pixel one grey: corner spread 0, the background passes.
_PLAIN = _png(np.full((12, 20, 3), 128))
# 20 x 12, black with the inner pixel of each 1 x 2 corner region white: corner spread 0.5.
_BUSY_ARR = np.zeros((12, 20, 3))
for _y, _x in ((0, 1), (0, 18), (11, 1), (11, 18)):
    _BUSY_ARR[_y, _x] = 255
_BUSY = _png(_BUSY_ARR)
_BUSY_REASON = "background not plain (high corner colour variance)"


def _entry(min_px: int) -> StrategyEntry:
    return StrategyEntry(
        capture_view="top-down",
        background="a white card",
        framing="subject centred",
        recon_mode="single",
        nvs_pose_hint="none",
        expected_failure="none",
        min_px=min_px,
    )


_FITS = _entry(12)  # the photos' short side is exactly 12
_TOO_SMALL = _entry(13)


def _grade(verdict="good", growth_form="rosette", **flags) -> dict:
    """A grade as `grade_with_vlm` returns it, every flag true unless given."""
    return {
        "growth_form": growth_form,
        "background_ok": flags.get("background_ok", True),
        "view_matches_recipe": flags.get("view_matches_recipe", True),
        "fill_ok": flags.get("fill_ok", True),
        "verdict": verdict,
        "reasons": "as recorded",
    }


class _Grader:
    """Stands in for `grade_with_vlm`: records each call and returns `answer`, or raises it."""

    def __init__(self, answer):
        self.answer = answer
        self.calls: list[tuple] = []

    def __call__(self, client, image_bytes, *, growth_form, strategy_entry):
        self.calls.append((client, image_bytes, growth_form, strategy_entry))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


@pytest.fixture
def grader(monkeypatch):
    def install(answer):
        g = _Grader(answer)
        monkeypatch.setattr(input_grade, "grade_with_vlm", g)
        return g

    return install


def _result(
    *, size=(20, 12), dims_ok=True, spread=0.0, bg_ok=True, vlm=None, match=None, verdict, reasons
) -> GradeResult:
    return GradeResult(
        width=size[0],
        height=size[1],
        dims_ok=dims_ok,
        bg_uniformity=spread,
        bg_ok=bg_ok,
        vlm=vlm,
        growth_form_match=match,
        verdict=verdict,
        reasons=reasons,
    )


def test_heuristics_alone_on_a_plain_photo_that_fits():
    assert grade_input(
        _PLAIN, growth_form="rosette", strategy_entry=_FITS, heuristics_only=True
    ) == _result(verdict="good", reasons=[])


def test_heuristics_alone_name_the_size_against_the_recipes_minimum_and_the_busy_corners():
    assert grade_input(
        _BUSY, growth_form="rosette", strategy_entry=_TOO_SMALL, heuristics_only=True
    ) == _result(
        dims_ok=False,
        spread=0.5,
        bg_ok=False,
        verdict="reject",
        reasons=["resolution 12px < 13px", _BUSY_REASON],
    )


def test_heuristics_only_does_not_call_the_grader_even_with_a_client(grader):
    g = grader(_grade("reject"))
    got = grade_input(
        _PLAIN, growth_form="rosette", strategy_entry=_FITS, client=object(), heuristics_only=True
    )
    assert g.calls == []
    assert got == _result(verdict="good", reasons=[])
    # positive control: the same call without heuristics_only does ask the grader
    assert grade_input(_PLAIN, growth_form="rosette", strategy_entry=_FITS, client=object())
    assert len(g.calls) == 1


def test_no_client_means_no_grader_call(grader):
    g = grader(_grade("reject"))
    assert grade_input(_PLAIN, growth_form="rosette", strategy_entry=_FITS) == _result(
        verdict="good", reasons=[]
    )
    assert g.calls == []


def test_the_grader_is_asked_about_this_photo_for_the_expected_form_and_recipe(grader):
    client = object()
    g = grader(_grade("good"))
    got = grade_input(_PLAIN, growth_form="rosette", strategy_entry=_FITS, client=client)
    assert len(g.calls) == 1
    called_client, image, growth_form, entry = g.calls[0]
    assert (called_client is client, image, growth_form, entry is _FITS) == (
        True,
        _PLAIN,
        "rosette",
        True,
    )
    assert got == _result(vlm=_grade("good"), match=True, verdict="good", reasons=[])


def test_a_grade_that_sees_another_form_is_named_with_both_forms(grader):
    grader(_grade("marginal", growth_form="shrub"))
    got = grade_input(_PLAIN, growth_form="rosette", strategy_entry=_FITS, client=object())
    assert got == _result(
        vlm=_grade("marginal", growth_form="shrub"),
        match=False,
        verdict="marginal",
        reasons=["VLM sees shrub, seed says rosette"],
    )


@pytest.mark.parametrize("flag", ["background_ok", "view_matches_recipe", "fill_ok"])
def test_each_flag_the_grader_says_no_to_is_named(grader, flag):
    grader(_grade("good", **{flag: False}))
    got = grade_input(_PLAIN, growth_form="rosette", strategy_entry=_FITS, client=object())
    assert got == _result(
        vlm=_grade("good", **{flag: False}),
        match=True,
        verdict="good",
        reasons=[f"VLM: {flag} is false"],
    )


def test_every_reason_is_given_in_order(grader):
    """Size, corners, form, then the flags in the tool's order; and too small rejects even a
    "good" from the grader."""
    grade = _grade(
        "good", growth_form="shrub", background_ok=False, view_matches_recipe=False, fill_ok=False
    )
    grader(grade)
    got = grade_input(_BUSY, growth_form="rosette", strategy_entry=_TOO_SMALL, client=object())
    assert got == _result(
        dims_ok=False,
        spread=0.5,
        bg_ok=False,
        vlm=grade,
        match=False,
        verdict="reject",
        reasons=[
            "resolution 12px < 13px",
            _BUSY_REASON,
            "VLM sees shrub, seed says rosette",
            "VLM: background_ok is false",
            "VLM: view_matches_recipe is false",
            "VLM: fill_ok is false",
        ],
    )


def test_a_good_grade_over_busy_corners_is_marginal(grader):
    grader(_grade("good"))
    got = grade_input(_BUSY, growth_form="rosette", strategy_entry=_FITS, client=object())
    assert got == _result(
        spread=0.5,
        bg_ok=False,
        vlm=_grade("good"),
        match=True,
        verdict="marginal",
        reasons=[_BUSY_REASON],
    )


def test_a_grader_error_is_named_by_its_type_alone_and_the_heuristics_decide(grader):
    """The message may carry the request or a key; only the exception's type is kept. The same
    photo with a grader that answers is graded by it."""
    grader(RuntimeError("401 for key sk-ant-secret"))
    got = grade_input(_BUSY, growth_form="rosette", strategy_entry=_FITS, client=object())
    assert got == _result(
        spread=0.5,
        bg_ok=False,
        verdict="marginal",
        reasons=[_BUSY_REASON, "vlm_error: RuntimeError"],
    )

    grader(_grade("reject"))
    got = grade_input(_BUSY, growth_form="rosette", strategy_entry=_FITS, client=object())
    assert got == _result(
        spread=0.5,
        bg_ok=False,
        vlm=_grade("reject"),
        match=True,
        verdict="reject",
        reasons=[_BUSY_REASON],
    )


def test_a_grader_refusal_is_named_and_the_photo_still_graded(grader):
    """A malformed tool call is the `ValueError` `_parse_grade` raises: the grade falls back to
    the heuristics like any other grader error."""
    grader(ValueError("invalid verdict: 'great'"))
    got = grade_input(_PLAIN, growth_form="rosette", strategy_entry=_FITS, client=object())
    assert got == _result(verdict="good", reasons=["vlm_error: ValueError"])

    grader(_grade("marginal"))
    got = grade_input(_PLAIN, growth_form="rosette", strategy_entry=_FITS, client=object())
    assert got == _result(vlm=_grade("marginal"), match=True, verdict="marginal", reasons=[])


def _sixteen_bit_png(arr8: np.ndarray) -> bytes:
    """8-bit grey levels as a 16-bit greyscale PNG with the same tones (v becomes v * 257)."""
    wide = (arr8.astype(np.uint16) * 257).astype("<u2")
    b = io.BytesIO()
    Image.frombytes("I;16", (arr8.shape[1], arr8.shape[0]), wide.tobytes()).save(b, "PNG")
    return b.getvalue()


def test_a_sixteen_bit_greyscale_photo_with_busy_corners_is_not_graded_good():
    """Pillow clipped every 16-bit level from 255 up to white, so this photo (corners half grey
    64, half grey 192 on the 8-bit scale) read as a plain white background and graded good."""
    arr8 = np.full((12, 20), 64, np.uint8)
    for y, x in ((0, 1), (0, 18), (11, 1), (11, 18)):
        arr8[y, x] = 192
    got = grade_input(
        _sixteen_bit_png(arr8), growth_form="rosette", strategy_entry=_FITS, heuristics_only=True
    )
    assert got == _result(spread=64 / 255, bg_ok=False, verdict="marginal", reasons=[_BUSY_REASON])
    # positive control: one flat grey in every corner still grades good
    plain = _sixteen_bit_png(np.full((12, 20), 64, np.uint8))
    assert grade_input(
        plain, growth_form="rosette", strategy_entry=_FITS, heuristics_only=True
    ) == _result(verdict="good", reasons=[])
