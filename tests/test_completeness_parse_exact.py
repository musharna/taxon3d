"""`completeness._parse`, pinned to exact values (nightly mutation survivors, #195).

test_completeness_scorer.py reads one key of one entry and the note from a response holding a
single well-formed block, and checks a response with no block raises *some* ValueError. So which
block is picked when there are several, what a missing field defaults to, and the wording of each
refusal could all change with no test failing. Each test here compares the whole parsed dict or
the whole refusal message. The responses are hand-built objects; nothing is sent anywhere.
"""

from __future__ import annotations

import pytest

from app.completeness import _parse

_ORGANS = [{"key": "axis", "status": "present"}, {"key": "leaf", "status": "absent"}]


class _Block:
    def __init__(self, name="record_completeness", inp=None, type_="tool_use", **missing):
        if "no_type" not in missing:
            self.type = type_
        if "no_name" not in missing:
            self.name = name
        if "no_input" not in missing:
            self.input = inp


class _Resp:
    def __init__(self, content):
        self.content = content


class _NoContent:
    """A response object with no `content` attribute at all."""


def test_a_well_formed_block_is_returned_as_its_list_and_note():
    resp = _Resp([_Block(inp={"organs_present": _ORGANS, "note": "young plant"})])
    assert _parse(resp) == {"organs_present": _ORGANS, "note": "young plant"}


def test_a_missing_note_and_a_missing_list_default_to_empty():
    assert _parse(_Resp([_Block(inp={"organs_present": _ORGANS})])) == {
        "organs_present": _ORGANS,
        "note": "",
    }
    assert _parse(_Resp([_Block(inp={"note": "n"})])) == {"organs_present": [], "note": "n"}
    assert _parse(_Resp([_Block(inp={})])) == {"organs_present": [], "note": ""}
    # a block with no input at all is an empty call
    assert _parse(_Resp([_Block(no_input=True)])) == {"organs_present": [], "note": ""}
    assert _parse(_Resp([_Block(inp=None)])) == {"organs_present": [], "note": ""}


def test_only_a_tool_use_block_named_record_completeness_is_read():
    """Blocks before it that miss on type, on name, or on both are skipped, and so is one that
    has neither attribute; the first block that matches both wins over a later one."""
    wanted = {"organs_present": _ORGANS, "note": "the one"}
    resp = _Resp(
        [
            _Block(name="record_completeness", inp={"note": "text block"}, type_="text"),
            _Block(name="record_traits", inp={"note": "other tool"}),
            _Block(name="other", inp={"note": "neither"}, type_="text"),
            _Block(no_type=True, no_name=True, inp={"note": "bare"}),
            _Block(no_type=True, inp={"note": "untyped"}),
            _Block(no_name=True, inp={"note": "unnamed"}),
            _Block(inp=wanted),
            _Block(inp={"organs_present": [], "note": "later"}),
        ]
    )
    assert _parse(resp) == wanted


def test_no_matching_block_is_refused_with_one_message():
    ok = _Resp([_Block(inp={"organs_present": [], "note": "ok"})])
    assert _parse(ok) == {"organs_present": [], "note": "ok"}
    for resp in (
        _Resp([]),
        _NoContent(),
        _Resp([_Block(name="record_traits", inp={"note": "x"})]),
        _Resp([_Block(inp={"note": "x"}, type_="text")]),
    ):
        with pytest.raises(ValueError) as e:
            _parse(resp)
        assert str(e.value) == "no record_completeness tool_use block in response"


def test_a_malformed_input_or_list_is_refused_naming_the_tool():
    assert _parse(_Resp([_Block(inp={"organs_present": [], "note": ""})])) == {
        "organs_present": [],
        "note": "",
    }
    with pytest.raises(ValueError) as e:
        _parse(_Resp([_Block(inp="not an object")]))
    assert str(e.value) == "record_completeness: tool input is str, not an object"
    with pytest.raises(ValueError) as e:
        _parse(_Resp([_Block(inp={"organs_present": "axis", "note": ""})]))
    assert str(e.value) == "record_completeness: 'organs_present' is str, not an array"
