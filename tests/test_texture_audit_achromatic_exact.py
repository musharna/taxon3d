"""`texture_audit._is_achromatic`, pinned to exact values (nightly mutation survivors, #195).

The colourless-material tests give a four-channel factor or none at all, so a three-channel
factor (valid RGB, alpha omitted) was never read, nor was a factor whose channels are not
numbers, nor a spread sitting exactly on the tolerance.
"""

from __future__ import annotations

import pytest

from app.texture_audit import _ACHROMATIC_TOLERANCE, _is_achromatic


def _mat(factor) -> dict:
    return {"pbrMetallicRoughness": {"baseColorFactor": factor}}


def test_a_three_channel_factor_is_read_as_rgb():
    """Three channels are enough to carry hue: red is chromatic, grey is not."""
    assert _is_achromatic(_mat([1.0, 0.0, 0.0])) is False
    assert _is_achromatic(_mat([0.5, 0.5, 0.5])) is True


def test_a_spread_of_exactly_the_tolerance_is_chromatic():
    """The bound is strict: a spread equal to the tolerance carries hue, anything below does not."""
    assert _ACHROMATIC_TOLERANCE == 0.06
    assert _is_achromatic(_mat([0.06, 0.0, 0.0, 1.0])) is False
    assert _is_achromatic(_mat([0.05, 0.0, 0.0, 1.0])) is True


@pytest.mark.parametrize("factor", [["r", "g", "b"], [None, 0.0, 0.0], [[1], 0.0, 0.0]])
def test_unreadable_channels_tint_nothing_while_readable_ones_do(factor):
    assert _is_achromatic(_mat(factor)) is True
    assert _is_achromatic(_mat(["1", "0", "0"])) is False  # numeric strings are read


@pytest.mark.parametrize(
    "material",
    [{}, {"pbrMetallicRoughness": {}}, _mat(None), _mat("red"), _mat([1.0, 0.0])],
)
def test_an_absent_or_malformed_factor_is_the_white_default(material):
    assert _is_achromatic(material) is True
    assert _is_achromatic(_mat([1.0, 0.0, 0.0, 1.0])) is False
