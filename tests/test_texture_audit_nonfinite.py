"""`texture_audit` on a baseColorFactor channel that is not a finite number.

Python's json reads `NaN`, `Infinity` and `1e400` as floats and a 400-digit integer as an int,
so all of them reach `_is_achromatic` from a GLB's own JSON chunk. Before the fix:

* a 400-digit integer channel raised OverflowError out of `float()`, past the
  `(TypeError, ValueError)` the channel read caught and past `is_geometry_only_glb`, which
  promises a bool for malformed input;
* a NaN channel answered by position: `max`/`min` skip a NaN that is not first, so
  `[NaN, .5, .5]` read as chromatic and `[.5, NaN, .5]` as achromatic;
* an infinite channel answered chromatic, because `inf - inf` is NaN and NaN `<` anything is
  False.

A non-finite channel is now read the way every other unreadable channel already is (a string,
a null): it tints nothing.
"""

from __future__ import annotations

import struct

import pytest

from app.texture_audit import _is_achromatic, is_geometry_only_glb

_HUGE_INT = "9" * 400  # valid JSON, under Python's int-parse digit limit, too big for a float


def _glb_raw(json_text: str) -> bytes:
    raw = json_text.encode("utf-8")
    raw += b" " * ((4 - len(raw) % 4) % 4)
    return (
        b"glTF"
        + struct.pack("<II", 2, 12 + 8 + len(raw))
        + struct.pack("<II", len(raw), 0x4E4F534A)
        + raw
    )


def _doc_with_factor(factor_json: str) -> bytes:
    return _glb_raw(
        '{"asset":{"version":"2.0"},"materials":[{"pbrMetallicRoughness":'
        '{"baseColorFactor":%s}}]}' % factor_json
    )


def _mat(factor) -> dict:
    return {"pbrMetallicRoughness": {"baseColorFactor": factor}}


@pytest.mark.parametrize(
    "factor_json",
    [
        f"[{_HUGE_INT},0,0,1]",
        f"[0,{_HUGE_INT},0,1]",
        f"[0,0,-{_HUGE_INT},1]",
    ],
    ids=["huge-r", "huge-g", "huge-negative-b"],
)
def test_an_integer_channel_too_big_for_a_float_does_not_raise(factor_json):
    """It raised OverflowError out of a function documented to answer a bool."""
    assert is_geometry_only_glb(_doc_with_factor(factor_json)) is True


@pytest.mark.parametrize(
    "factor",
    [
        [float("nan"), 0.5, 0.5, 1.0],
        [0.5, float("nan"), 0.5, 1.0],
        [0.5, 0.5, float("nan"), 1.0],
        [float("nan"), 1.0, 0.0, 1.0],
        [1.0, float("nan"), 0.0, 1.0],
    ],
)
def test_a_nan_channel_answers_the_same_in_every_position(factor):
    assert _is_achromatic(_mat(factor)) is True


@pytest.mark.parametrize(
    "factor_json",
    [
        "[Infinity,Infinity,Infinity,1]",
        "[Infinity,0,0,1]",
        "[0,-Infinity,0,1]",
        "[1e400,1e400,1e400,1]",
        "[NaN,0.5,0.5,1]",
    ],
)
def test_a_non_finite_channel_in_the_file_reads_as_unreadable(factor_json):
    assert is_geometry_only_glb(_doc_with_factor(factor_json)) is True


def test_a_non_finite_channel_does_not_hide_another_materials_hue():
    """Unreadable tints nothing; a second, red material still carries colour."""
    red = '{"pbrMetallicRoughness":{"baseColorFactor":[0.9,0.1,0.1,1]}}'
    bad = '{"pbrMetallicRoughness":{"baseColorFactor":[NaN,0.5,0.5,1]}}'
    assert is_geometry_only_glb(_glb_raw('{"materials":[%s,%s]}' % (bad, red))) is False
    assert is_geometry_only_glb(_glb_raw('{"materials":[%s]}' % bad)) is True


def test_finite_channels_are_still_read_positive_control():
    """The valid path is unchanged: hue, grey, an exact-tolerance spread, out-of-range finites."""
    assert _is_achromatic(_mat([0.9, 0.1, 0.1, 1.0])) is False
    assert _is_achromatic(_mat([0.5, 0.5, 0.5, 1.0])) is True
    assert _is_achromatic(_mat([0.06, 0.0, 0.0, 1.0])) is False
    assert _is_achromatic(_mat([2.0, 1.0, 1.0, 1.0])) is False  # finite, read as given
    assert _is_achromatic(_mat([1e300, 1e300, 1e300, 1.0])) is True  # large but finite
    assert is_geometry_only_glb(_doc_with_factor("[0.9,0.1,0.1,1]")) is False
    assert is_geometry_only_glb(_doc_with_factor("[12,12,12,1]")) is True
