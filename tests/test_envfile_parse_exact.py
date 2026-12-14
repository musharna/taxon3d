"""`envfile.parse_env_file`, pinned to exact values (nightly mutation survivors, #195).

test_envfile.py parses one file of well-formed lines. Nothing checked a comment that holds an
`=`, a value that holds one (a base64 key ends in `==`), a line with no `=` sitting BEFORE a good
one, an empty value, an empty quoted value, a lone quote, or a value whose first and last
characters match but are not quotes. Each test compares the whole returned dict.
"""

from __future__ import annotations

from app.envfile import parse_env_file


def test_comment_lines_are_skipped_even_when_they_hold_an_equals_sign():
    text = "# OLD_KEY=retired\n  #INDENTED=also-a-comment\nKEY=value\n"
    assert parse_env_file(text) == {"KEY": "value"}


def test_blank_and_whitespace_only_lines_are_skipped():
    assert parse_env_file("\n   \n\t\nKEY=value\n\n") == {"KEY": "value"}


def test_value_keeps_every_equals_sign_after_the_first():
    text = "TOKEN=abc==\nURL=https://example.test/?a=1&b=2\n"
    assert parse_env_file(text) == {"TOKEN": "abc==", "URL": "https://example.test/?a=1&b=2"}


def test_a_line_with_no_equals_sign_is_skipped_and_parsing_goes_on():
    text = "FIRST=1\nnot a pair\nSECOND=2\nexport\nTHIRD=3\n"
    assert parse_env_file(text) == {"FIRST": "1", "SECOND": "2", "THIRD": "3"}


def test_export_prefix_and_the_space_around_key_and_value_are_dropped():
    text = "export    SPACED = padded value  \nexport PLAIN=x\n"
    assert parse_env_file(text) == {"SPACED": "padded value", "PLAIN": "x"}


def test_empty_values_quoted_or_not():
    text = "EMPTY=\nDQ=\"\"\nSQ=''\n"
    assert parse_env_file(text) == {"EMPTY": "", "DQ": "", "SQ": ""}


def test_only_a_matching_pair_of_quote_characters_is_stripped():
    text = "\n".join(
        [
            'LONE="',  # a single quote character is not a pair
            'OPEN="abc',  # unbalanced
            "MIXED=\"abc'",  # different quote characters
            "SAME_LETTER=XabcX",  # matching ends that are not quotes
            "SAME_PUNCT=-abc-",
            'DQ="a b"',
            "SQ='a b'",
            'INNER="say "hi""',  # only the outer pair goes
        ]
    )
    assert parse_env_file(text) == {
        "LONE": '"',
        "OPEN": '"abc',
        "MIXED": "\"abc'",
        "SAME_LETTER": "XabcX",
        "SAME_PUNCT": "-abc-",
        "DQ": "a b",
        "SQ": "a b",
        "INNER": 'say "hi"',
    }


def test_a_later_line_overrides_an_earlier_one():
    assert parse_env_file("KEY=first\nKEY=second\n") == {"KEY": "second"}
