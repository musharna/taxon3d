"""scope.parse_scope, pinned to its whole result and its exact messages (#195).

The existing tests checked one well-formed reply and that a missing tool block raises, so the
defaults for a reply that omits `is_plant` or `rationale`, the sort of the parts, which blocks
are skipped on the way to the record_scope call, and the text of every error could change with
no test failing. Each refusal below sits beside a reply that parses."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app import scope


def _call(payload, name="record_scope"):
    return NS(type="tool_use", name=name, input=payload)


def _resp(*blocks):
    return NS(content=list(blocks))


def test_a_full_reply_parses_to_sorted_deduped_known_parts():
    out = scope.parse_scope(
        _resp(
            _call(
                {
                    "is_plant": True,
                    "visible_parts": ["stem_or_trunk", "fruit", "banana", "fruit", "cone"],
                    "rationale": "a branch with cones",
                }
            )
        )
    )
    assert out == {
        "is_plant": True,
        "visible_parts": ["cone", "fruit", "stem_or_trunk"],
        "rationale": "a branch with cones",
    }


def test_an_omitted_is_plant_and_rationale_read_as_a_plant_with_no_reason():
    assert scope.parse_scope(_resp(_call({"visible_parts": ["foliage"]}))) == {
        "is_plant": True,
        "visible_parts": ["foliage"],
        "rationale": "",
    }


def test_is_plant_false_is_kept():
    assert scope.parse_scope(
        _resp(_call({"is_plant": False, "visible_parts": [], "rationale": "a blob"}))
    ) == {"is_plant": False, "visible_parts": [], "rationale": "a blob"}


def test_an_empty_call_is_a_plant_showing_nothing():
    assert scope.parse_scope(_resp(_call(None))) == {
        "is_plant": True,
        "visible_parts": [],
        "rationale": "",
    }


def test_text_blocks_other_tools_and_untyped_blocks_are_skipped():
    other_tool = _call({"is_plant": False, "visible_parts": ["cone"], "rationale": "x"}, "other")
    resp = _resp(
        NS(text="no type attribute at all"),
        NS(type="text", text="thinking"),
        NS(type="tool_use", input={"is_plant": False}),  # a tool_use without a name
        other_tool,
        _call({"is_plant": True, "visible_parts": ["flower"], "rationale": "in bloom"}),
        _call({"is_plant": False, "visible_parts": [], "rationale": "second call ignored"}),
    )
    assert scope.parse_scope(resp) == {
        "is_plant": True,
        "visible_parts": ["flower"],
        "rationale": "in bloom",
    }


def test_a_record_scope_name_on_a_non_tool_block_is_not_read():
    resp = _resp(NS(type="text", name="record_scope", input={"is_plant": False}))
    with pytest.raises(ValueError) as exc:
        scope.parse_scope(resp)
    assert str(exc.value) == "no record_scope tool_use block in response"
    # positive control: the same input on a tool_use block is read
    assert scope.parse_scope(_resp(_call({"is_plant": False})))["is_plant"] is False


def test_a_response_without_content_is_the_no_block_error():
    with pytest.raises(ValueError) as exc:
        scope.parse_scope(NS())
    assert str(exc.value) == "no record_scope tool_use block in response"
    assert scope.parse_scope(_resp(_call({})))["visible_parts"] == []


def test_a_non_object_input_names_the_tool_exactly():
    with pytest.raises(ValueError) as exc:
        scope.parse_scope(_resp(_call(True)))
    assert str(exc.value) == "record_scope: tool input is bool, not an object"
    assert scope.parse_scope(_resp(_call({"is_plant": True})))["is_plant"] is True


def test_a_non_list_visible_parts_names_the_tool_and_field_exactly():
    with pytest.raises(ValueError) as exc:
        scope.parse_scope(_resp(_call({"visible_parts": "fruit"})))
    assert str(exc.value) == "record_scope: 'visible_parts' is str, not an array"
    assert scope.parse_scope(_resp(_call({"visible_parts": ["fruit"]})))["visible_parts"] == [
        "fruit"
    ]
