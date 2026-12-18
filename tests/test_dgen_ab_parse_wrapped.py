"""`dgen_ab._parse_ab` must read a letter the judge wrapped in quotes, brackets or markdown.

`ab_prompt` ends `Reply with a single letter only: "A" or "B".`, so a judge that copies the
format answers `"A"`, with the quotes. The fallback scan split the reply on whitespace and dropped
only `.` and `,`, so `"A"`, `**B**`, `(B)` and `` `A` `` were not standalone letters and the reply
read as no pick: one such answer turned a pair's verdict into "inconsistent" whatever the judge
chose. The first-letter rule is unchanged (see the PR's 'Needs owner decision')."""

from __future__ import annotations

import pytest

from app.dgen_ab import _parse_ab, judge_pair, verdict_both_orders


@pytest.mark.parametrize(
    ("reply", "pick"),
    [
        ('"A"', "A"),  # the exact format ab_prompt shows
        ('"B"', "B"),
        ("'b'", "B"),
        ("“B”", "B"),  # typographic quotes
        ("**B**", "B"),  # markdown bold
        ("`A`", "A"),
        ("(B)", "B"),
        ("[A]", "A"),
        ("**Answer: B**", "B"),
        ("I choose B!", "B"),
        ("Model B?", "B"),
        ('My pick is "b".', "B"),
    ],
)
def test_a_wrapped_letter_is_read(reply, pick):
    assert _parse_ab(reply) == pick


def test_a_judge_that_quotes_both_orders_gives_a_verdict():
    # baseline=A first, then baseline=B; the judge prefers the refined model both times
    replies = iter(['"B"', '"A"'])
    picks = [judge_pair(lambda _p, _png: next(replies), b"png", "Rosa", "rose") for _ in range(2)]
    assert picks == ["B", "A"]
    assert verdict_both_orders(*picks) == "refined"


@pytest.mark.parametrize(
    "reply",
    ['"AB"', "**neither**", "(A/B)", '"n/a"', "`model ab`", "()", '""', "**"],
)
def test_no_letter_is_still_no_pick(reply):
    # wrapping removes punctuation around a word only; it does not make a letter out of nothing
    assert _parse_ab(reply) is None


def test_positive_controls_unchanged():
    assert _parse_ab("A") == "A"
    assert _parse_ab("b.") == "B"
    assert _parse_ab("The better one is B.") == "B"
    assert _parse_ab("Choice A.B") == "B"
    assert _parse_ab("neither/unclear") is None
