"""`app.main._avatar_initials`: the exact two letters on a generator's avatar tile (#195 sweep).

Each case pins one branch or bound of the function with its full return value, not a shape.
"""

from __future__ import annotations

import pytest

from app.main import _avatar_initials


@pytest.mark.parametrize(
    ("display_name", "expected"),
    [
        # Two parts: first letter of each, upper-cased.
        ("ab cd", "AC"),
        ("Radim/gaussian (full)", "RG"),
        # Only the text BEFORE the first "(" counts: the host suffix never supplies a letter.
        ("trellis (fal)", "TR"),
        ("x (yz) (w)", "X?"),
        # Exactly two parts (the `>= 2` bound), and a third part is ignored.
        ("a b", "AB"),
        ("a b c", "AB"),
        # Every separator in the split class, and runs of them, split into the same two parts.
        ("p/q", "PQ"),
        ("p_q", "PQ"),
        ("p·q", "PQ"),
        ("p-q", "PQ"),
        ("p \t/_-q", "PQ"),
        # One part of at least two characters: its first two, upper-cased (the `>= 2` bound).
        ("ab", "AB"),
        ("abc", "AB"),
        ("solo", "SO"),
        # One single-character part: that character and a "?".
        ("a", "A?"),
        ("q (x)", "Q?"),
        # No part at all.
        ("", "??"),
        ("(only a suffix)", "??"),
        ("  /_- ", "??"),
    ],
)
def test_avatar_initials_exact(display_name, expected):
    assert _avatar_initials(display_name) == expected
