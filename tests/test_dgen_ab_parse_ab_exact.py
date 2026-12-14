"""Exact values for `dgen_ab._parse_ab`, which reads the cross-judge's reply as A, B or nothing
(#195). The old test tried three replies, so the upper-casing, the punctuation stripping and the
direction of the fallback scan could change unseen; here each has a reply of its own."""

from __future__ import annotations

from app.dgen_ab import _parse_ab


def test_parse_first_letter():
    assert _parse_ab("A") == "A"
    assert _parse_ab("b") == "B"
    assert _parse_ab("  a  ") == "A"
    assert _parse_ab("Because the stem...") == "B"  # first letter decides
    assert _parse_ab("absent organs in B") == "A"


def test_parse_falls_back_to_the_last_standalone_letter():
    assert _parse_ab("The better one is B.") == "B"
    assert _parse_ab("I pick a, not b") == "B"  # last token wins
    assert _parse_ab("I pick B, not A") == "A"
    assert _parse_ab("my pick: a,") == "A"  # comma stripped
    assert _parse_ab("my pick: b.") == "B"  # period stripped
    assert _parse_ab("Choice A.B") == "B"


def test_parse_none_when_no_letter():
    for resp in (None, "", "   ", "neither/unclear", "model ab.", "no, maybe"):
        assert _parse_ab(resp) is None, resp
    # positive control
    assert _parse_ab("neither, so A") == "A"
