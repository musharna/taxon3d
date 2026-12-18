"""Property tests over `app.input_grade`: the invariants the grade documents, over generated inputs.

The example tests beside this file pin exact values on hand-drawn images. These let Hypothesis
look for an image, a grader answer or a byte string that breaks one of the module's invariants:

- the corner spread is the spread of the four corner regions, however small, thin or large the
  photo, read in any colour mode the same way as the photo converted to RGB;
- a 16-bit greyscale photo grades exactly as the 8-bit photo with the same tones;
- the spread is bounded, exactly 0 on one flat colour, and the two booleans follow from the
  numbers they are documented to follow from;
- a grader answer only adds the reasons and verdict it is documented to add, and a grader error
  of any type leaves the heuristic grade as it was, naming the error by type alone;
- the media-type sniff is total and reads only the signature bytes.

No test reaches the network: the grader is replaced, or `_parse_grade` gets a hand-built
response. Every test is derandomized and writes no example database.
"""

from __future__ import annotations

import io
from types import SimpleNamespace as NS

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from PIL import Image

from app import input_grade
from app.input_grade import (
    _BG_VARIANCE_THRESHOLD,
    GradeResult,
    _heuristics,
    _media_type,
    _parse_grade,
    _verdict,
    grade_input,
)
from app.morphology import GROWTH_FORMS, StrategyEntry


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


def _encode(im: Image.Image, fmt: str = "PNG") -> bytes:
    b = io.BytesIO()
    im.save(b, fmt)
    return b.getvalue()


def _reference_spread(rgb: np.ndarray) -> float:
    """The spread as the module documents it, taken by slicing the whole frame: the mean over
    channels of the standard deviation of the four ~10% corner regions together, over 255."""
    h, w = rgb.shape[:2]
    arr = rgb.astype(np.float64)
    ch, cw = max(1, h // 10), max(1, w // 10)
    corners = np.concatenate(
        [
            arr[:ch, :cw].reshape(-1, 3),
            arr[:ch, -cw:].reshape(-1, 3),
            arr[-ch:, :cw].reshape(-1, 3),
            arr[-ch:, -cw:].reshape(-1, 3),
        ]
    )
    return float(corners.std(axis=0).mean() / 255.0)


_SIDES = st.integers(min_value=1, max_value=48)


@st.composite
def _rgb_arrays(draw):
    h, w = draw(_SIDES), draw(_SIDES)
    return draw(arrays(np.uint8, (h, w, 3)))


@st.composite
def _grey_arrays(draw):
    h, w = draw(_SIDES), draw(_SIDES)
    return draw(arrays(np.uint8, (h, w)))


@given(_rgb_arrays(), st.integers(min_value=-5, max_value=60))
@_settings(150)
def test_the_spread_is_the_corner_regions_spread_at_any_size(rgb, min_px):
    """Cropping the four corners out of the photo samples exactly the pixels slicing the whole
    frame does, including photos under ten pixels and one pixel wide, where corners overlap."""
    h, w = rgb.shape[:2]
    spread = _reference_spread(rgb)
    got = _heuristics(_encode(Image.fromarray(rgb, "RGB")), min_px=min_px)
    assert got == (w, h, min(w, h) >= min_px, spread, spread < _BG_VARIANCE_THRESHOLD)


@given(_rgb_arrays(), st.sampled_from(["L", "LA", "RGBA", "P", "CMYK"]))
@_settings(100)
def test_a_photo_in_any_colour_mode_grades_as_its_rgb_conversion(rgb, mode):
    im = Image.fromarray(rgb, "RGB").convert(mode)
    fmt = "TIFF" if mode == "CMYK" else "PNG"
    as_rgb = np.asarray(Image.open(io.BytesIO(_encode(im, fmt))).convert("RGB"))
    assert _heuristics(_encode(im, fmt), min_px=1) == _heuristics(
        _encode(Image.fromarray(as_rgb, "RGB")), min_px=1
    )


@given(_grey_arrays(), st.sampled_from([("PNG", "I;16"), ("TIFF", "I;16"), ("TIFF", "I;16B")]))
@_settings(100)
def test_a_sixteen_bit_greyscale_photo_grades_as_the_same_tones_in_eight_bits(arr8, fmt_mode):
    fmt, mode = fmt_mode
    wide = (arr8.astype(np.uint16) * 257).astype(">u2" if mode == "I;16B" else "<u2")
    im16 = Image.frombytes(mode, (arr8.shape[1], arr8.shape[0]), wide.tobytes())
    assert _heuristics(_encode(im16, fmt), min_px=1) == _heuristics(
        _encode(Image.fromarray(arr8, "L")), min_px=1
    )


@given(
    st.integers(min_value=1, max_value=400),
    st.integers(min_value=1, max_value=400),
    st.tuples(*[st.integers(min_value=0, max_value=255)] * 3),
)
@_settings(60)
def test_one_flat_colour_measures_exactly_zero(w, h, colour):
    got = _heuristics(_encode(Image.new("RGB", (w, h), colour)), min_px=1)
    assert got == (w, h, True, 0.0, True)


@given(_rgb_arrays())
@_settings(100)
def test_the_spread_is_bounded_by_half_the_scale(rgb):
    """No set of 0-255 levels spreads more than 127.5: the spread lies in [0, 0.5]."""
    spread = _heuristics(_encode(Image.fromarray(rgb, "RGB")), min_px=1)[3]
    assert 0.0 <= spread <= 0.5


# grade_input -----------------------------------------------------------------------------

_FORMS = sorted(GROWTH_FORMS)
_VERDICTS = ["good", "marginal", "reject"]
_FLAGS = ("background_ok", "view_matches_recipe", "fill_ok")


def _entry(min_px: int) -> StrategyEntry:
    return StrategyEntry(
        capture_view="side",
        background="a white card",
        framing="centred",
        recon_mode="single",
        nvs_pose_hint="none",
        expected_failure="none",
        min_px=min_px,
    )


_grades = st.fixed_dictionaries(
    {
        "growth_form": st.sampled_from(_FORMS),
        "background_ok": st.booleans(),
        "view_matches_recipe": st.booleans(),
        "fill_ok": st.booleans(),
        "verdict": st.sampled_from(_VERDICTS),
        "reasons": st.text(max_size=40),
    }
)


def _grade_with(answer, image: bytes, *, growth_form: str, min_px: int) -> GradeResult:
    """`grade_input` with the paid grader replaced by one that returns `answer`, or raises it."""

    def fake(client, image_bytes, *, growth_form, strategy_entry):
        if isinstance(answer, BaseException):
            raise answer
        return answer

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(input_grade, "grade_with_vlm", fake)
        return grade_input(
            image, growth_form=growth_form, strategy_entry=_entry(min_px), client=object()
        )


@given(_rgb_arrays(), st.integers(min_value=1, max_value=60), st.sampled_from(_FORMS), _grades)
@_settings(100)
def test_a_grader_answer_adds_exactly_its_documented_reasons(rgb, min_px, form, grade):
    image = _encode(Image.fromarray(rgb, "RGB"))
    alone = grade_input(image, growth_form=form, strategy_entry=_entry(min_px))
    got = _grade_with(grade, image, growth_form=form, min_px=min_px)

    match = grade["growth_form"] == form
    added = [] if match else [f"VLM sees {grade['growth_form']}, seed says {form}"]
    added += [f"VLM: {k} is false" for k in _FLAGS if not grade[k]]
    assert got.reasons == alone.reasons + added
    assert (got.vlm, got.growth_form_match) == (grade, match)
    assert got.verdict == _verdict(alone.dims_ok, alone.bg_ok, grade)
    assert (got.width, got.height, got.dims_ok, got.bg_uniformity, got.bg_ok) == (
        alone.width,
        alone.height,
        alone.dims_ok,
        alone.bg_uniformity,
        alone.bg_ok,
    )
    # the heuristics are never overruled upward: too small is a reject whatever the grader says
    if not alone.dims_ok:
        assert got.verdict == "reject"


_ERRORS = [
    ValueError("invalid verdict: 'great'"),
    KeyError("sk-ant-secret"),
    TimeoutError("read timed out"),
    RuntimeError("Authorization: Bearer sk-ant-secret"),
    TypeError("'NoneType' object is not iterable"),
    OSError("connection reset"),
]


@given(_rgb_arrays(), st.integers(min_value=1, max_value=60), st.sampled_from(_ERRORS))
@_settings(60)
def test_a_grader_error_of_any_type_leaves_the_heuristic_grade(rgb, min_px, error):
    image = _encode(Image.fromarray(rgb, "RGB"))
    alone = grade_input(image, growth_form="rosette", strategy_entry=_entry(min_px))
    got = _grade_with(error, image, growth_form="rosette", min_px=min_px)
    assert got == GradeResult(
        **{**vars(alone), "reasons": alone.reasons + [f"vlm_error: {type(error).__name__}"]}
    )
    assert "secret" not in " ".join(got.reasons)


@given(_grades, st.dictionaries(st.text(max_size=8), st.integers(), max_size=3))
@_settings(150)
def test_a_well_formed_tool_call_parses_to_exactly_its_grade(grade, extra):
    """Every well-formed call is read back as the six documented fields, whatever else rides
    along in the call."""
    payload = {**extra, **grade}
    block = NS(type="tool_use", name="record_input_grade", input=payload)
    assert _parse_grade(NS(content=[block])) == grade


# _media_type ----------------------------------------------------------------------------

_SUPPORTED = {"image/jpeg", "image/png", "image/gif", "image/webp"}


@given(st.binary(max_size=64))
@_settings(300)
def test_the_sniff_is_total_and_reads_only_the_first_twelve_bytes(data):
    got = _media_type(data)
    assert got in _SUPPORTED
    if len(data) >= 12:
        assert _media_type(data[:12] + b"\x00" * 50) == got


@pytest.mark.parametrize(
    "fmt, media_type",
    [("JPEG", "image/jpeg"), ("PNG", "image/png"), ("GIF", "image/gif"), ("WEBP", "image/webp")],
)
def test_every_supported_format_pillow_writes_is_sniffed_as_itself(fmt, media_type):
    """Positive control for the sniff, from Pillow's own encoders rather than hand-typed
    signatures."""
    assert _media_type(_encode(Image.new("RGB", (4, 4), (1, 2, 3)), fmt)) == media_type
