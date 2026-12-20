"""Property tests for `app.envfile`'s invariants (Hypothesis, derandomized, no example database).

The properties, each one a promise the module's docstrings make:

- `parse_env_file` is total, and every pair it returns has a non-empty, stripped name with no `=`
  or line break in it (anything else is a line it skips);
- a rendered `KEY=VALUE` file, with any mix of `export`, padding, quoting, comments, blank lines
  and newline conventions, parses back to exactly the pairs that were written, and a later line
  for the same name wins;
- `load_env_file` never overwrites a name already present (rule 1), returns exactly the names it
  set in file order, sets them to the file's values, and a second call sets nothing;
- a file that names a database variable anywhere, however it is written, is refused and changes
  nothing (rule 2).

tests/test_property_fuzz.py keeps two parser properties for this module among its cross-module
ones; this file holds the module's own. The 2026-12-15 review that wrote it found the parser's
line splitting cut values at form feed, NEL, U+2028 and other non-newline separators, which the
round-trip property below finds in its first few examples on the unfixed code.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.envfile import DB_DESTINATION_VARS, UnsafeEnvFile, load_env_file, parse_env_file

PROPS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_names = st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,12}", fullmatch=True).filter(
    # `export = v` is the export keyword with no name, not a variable called export
    lambda k: k not in DB_DESTINATION_VARS and k != "export"
)
# Any text a single line can hold: everything but a newline or carriage return.
_one_line = st.text(st.characters(blacklist_characters="\r\n", blacklist_categories=("Cs",)))
_quotes = "\"'"
_NEWLINE = re.compile(r"\r\n|\r|\n")


def _bare_safe(value: str) -> bool:
    """A value that reads back unchanged when written with no quotes around it."""
    if value != value.strip():
        return False
    if re.search(r"[ \t]#", value):  # unquoted, ` #` starts an inline comment
        return False
    return not (len(value) >= 2 and value[0] == value[-1] and value[0] in _quotes)


@st.composite
def _rendered_line(draw, key: str, value: str) -> str:
    quote = (
        draw(st.sampled_from(["", '"', "'"]))
        if _bare_safe(value)
        else draw(st.sampled_from(['"', "'"]))
    )
    prefix = draw(st.sampled_from(["", "export ", "export\t", "export  \t "]))
    pad = draw(st.sampled_from(["", " ", "\t", "  "]))
    return f"{pad}{prefix}{key}{pad}={pad}{quote}{value}{quote}{pad}"


@st.composite
def _env_file(draw):
    """(text, expected pairs, file-order names): pairs rendered among comments and blanks."""
    entries = draw(st.lists(st.tuples(_names, _one_line), max_size=8))
    lines: list[str] = []
    for key, value in entries:
        if draw(st.booleans()):
            lines.append(draw(st.sampled_from(["", "   ", "# note", "  # OLD=retired", "\t"])))
        lines.append(draw(_rendered_line(key, value)))
    eol = draw(st.sampled_from(["\n", "\r\n", "\r"]))
    text = eol.join(lines) + draw(st.sampled_from(["", eol]))
    expected: dict[str, str] = {}
    for key, value in entries:
        expected[key] = value  # a later line for the same name wins, as in parse_env_file
    return text, expected


# Mostly the characters the parser reacts to, so `=x`, ` = x` and `export =x` come up often.
_syntax = st.text(st.sampled_from(list("=#\"' \t\r\n\x0c\x85\u2028exportAB_1")), max_size=40)


@PROPS
@given(st.one_of(st.text(), _syntax))
def test_every_returned_pair_is_a_usable_name_and_a_one_line_value(text):
    for key, value in parse_env_file(text).items():
        assert key and key == key.strip()
        assert "=" not in key
        assert not any(c in key + value for c in "\r\n")


@PROPS
@given(_env_file())
def test_a_rendered_file_parses_back_to_the_pairs_written(case):
    text, expected = case
    assert parse_env_file(text) == expected


@PROPS
@given(st.lists(st.text(st.characters(blacklist_characters="=")), max_size=6))
def test_lines_with_no_equals_sign_contribute_nothing(lines):
    assert parse_env_file("\n".join(lines)) == {}


@PROPS
@given(st.lists(_one_line, max_size=6), st.sampled_from(["#", " #", "\t# "]))
def test_comment_lines_contribute_nothing(lines, mark):
    assert parse_env_file("\n".join(mark + line for line in lines)) == {}


@PROPS
@given(
    _env_file(),
    st.dictionaries(_names, _one_line, max_size=4),
    st.booleans(),
)
def test_load_sets_only_absent_names_in_file_order_and_is_idempotent(case, shell, bom):
    text, expected = case
    environ = dict(shell)
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / ".env").write_text(text, encoding="utf-8-sig" if bom else "utf-8")

        loaded = load_env_file(Path(root), environ)

        # a pair holding a NUL byte cannot be an environment variable and is left out
        settable = {k: v for k, v in expected.items() if "\x00" not in v}
        assert loaded == [k for k in settable if k not in shell]
        assert environ == {**settable, **shell}  # the shell's value wins every collision
        assert load_env_file(Path(root), environ) == []
        assert environ == {**settable, **shell}


@PROPS
@given(
    _env_file(),
    st.sampled_from(sorted(DB_DESTINATION_VARS)),
    st.sampled_from(["", "export ", "export\t", "  "]),
    _one_line,
    st.integers(min_value=0, max_value=20),
    st.booleans(),
)
def test_a_database_variable_anywhere_refuses_the_whole_file(case, var, prefix, value, at, bom):
    text, _ = case
    lines = _NEWLINE.split(text)
    lines.insert(min(at, len(lines)), f"{prefix}{var}={value}")
    environ = {"UNTOUCHED": "yes"}
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / ".env").write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8")
        with pytest.raises(UnsafeEnvFile, match=var):
            load_env_file(Path(root), environ)
    assert environ == {"UNTOUCHED": "yes"}
