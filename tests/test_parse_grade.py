"""`input_grade._parse_grade`, pinned to exact values (nightly mutation survivors, #195).

`_parse_grade` turns the photo grader's forced `record_input_grade` call into the dict that
`grade_input` takes its verdict, its growth-form match and its "VLM: ... is false" reasons from.
The tests elsewhere read two of that dict's six fields (`growth_form` and `verdict`, in
test_input_grade.py and test_malformed_external_inputs.py), always from a call whose verdict is
"good" and whose three flags are all true, and match its refusals with a regex search. The
nightly mutation run left 35 of the function's 103 mutants alive under them: nothing read a
flag or the reasons it returns, no call said "marginal" or "reject", no verdict was ever
refused, no response lacked the call or carried another block beside it, and the search still
matched a mangled `XXrecord_input_gradeXX`. Every test here compares a whole value, and the type
of each field with it, so a change to any of those fails one of them.

The two mutants these leave alive are equivalent: the default a block with no `name` falls back
to (`""`) becomes `None` or `"XXXX"`, and none of the three is the tool's name, so such a block
is skipped under all of them.

Pinning the flags turned up a bug, and the last test is its regression test: the flags were read
with `bool()`, so the string "false" came back as True. A flag that is not a boolean is now
refused.

No test here reaches the network: a response is a plain object holding content blocks.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app.input_grade import GRADE_TOOL, _parse_grade

# One grade as the model records it, and the dict it must come back as. Written out twice on
# purpose: an expected value built from the object the parser was handed would still compare
# equal if the parser changed that object or handed it back.
_CALL = {
    "growth_form": "rosette",
    "background_ok": True,
    "view_matches_recipe": False,
    "fill_ok": True,
    "verdict": "marginal",
    "reasons": "flat rosette on white card, shot from the side",
}
_GRADE = {
    "growth_form": "rosette",
    "background_ok": True,
    "view_matches_recipe": False,
    "fill_ok": True,
    "verdict": "marginal",
    "reasons": "flat rosette on white card, shot from the side",
}
_NO_CALL = "no record_input_grade tool_use block in response"


def _tool_call(payload, name="record_input_grade"):
    return NS(type="tool_use", name=name, input=payload)


def _parse(payload):
    """What one record_input_grade call carrying `payload` is read as."""
    return _parse_grade(NS(content=[_tool_call(payload)]))


def _refusal(response) -> str:
    """The message `response` is refused with. If it is read instead, the test fails and shows
    the response and what it was read as; any error but a ValueError is not a refusal and is
    left to propagate."""
    try:
        read = _parse_grade(response)
    except ValueError as refused:
        return str(refused)
    pytest.fail(f"not refused: {response!r} was read as {read!r}")


def _refused(payload) -> str:
    """The message one record_input_grade call carrying `payload` is refused with."""
    return _refusal(NS(content=[_tool_call(payload)]))


def _same(got: dict, want: dict) -> None:
    """Equal, field types included: `==` alone takes 1 for True and 0 for False."""
    assert got == want
    assert {k: type(v) for k, v in got.items()} == {k: type(v) for k, v in want.items()}


def test_a_complete_call_comes_back_as_exactly_its_six_fields():
    _same(_parse(_CALL), _GRADE)
    # A field the tool does not define is not passed on.
    _same(_parse({**_CALL, "confidence": 0.9, "growth_form_match": True}), _GRADE)


def test_each_flag_is_read_from_its_own_field():
    """One flag true at a time, then one false at a time: a flag that is not read, or is read
    from a neighbour, comes back wrong in at least one of the six."""
    off = {"background_ok": False, "view_matches_recipe": False, "fill_ok": False}
    on = {"background_ok": True, "view_matches_recipe": True, "fill_ok": True}
    for flag in ("background_ok", "view_matches_recipe", "fill_ok"):
        _same(_parse({**_CALL, **off, flag: True}), {**_GRADE, **off, flag: True})
        _same(_parse({**_CALL, **on, flag: False}), {**_GRADE, **on, flag: False})


def test_each_verdict_the_tool_offers_is_returned_as_recorded():
    """The tool offers three verdicts, and each of the three is accepted."""
    offered = GRADE_TOOL["input_schema"]["properties"]["verdict"]["enum"]
    assert offered == ["good", "marginal", "reject"]
    _same(_parse({**_CALL, "verdict": "good"}), {**_GRADE, "verdict": "good"})
    _same(_parse({**_CALL, "verdict": "marginal"}), {**_GRADE, "verdict": "marginal"})
    _same(_parse({**_CALL, "verdict": "reject"}), {**_GRADE, "verdict": "reject"})


def test_each_growth_form_the_tool_offers_is_returned_as_recorded():
    offered = GRADE_TOOL["input_schema"]["properties"]["growth_form"]["enum"]
    assert {"rosette", "graminoid", "tree_conifer"} <= set(offered)  # the loop is not empty
    for form in offered:
        _same(_parse({**_CALL, "growth_form": form}), {**_GRADE, "growth_form": form})


def test_reasons_are_optional_and_read_as_the_empty_string_when_left_out():
    """The tool's schema does not require `reasons`: a call without them keeps its grade, and
    the field is the empty string, not None, a placeholder or a missing key."""
    assert "reasons" not in GRADE_TOOL["input_schema"]["required"]
    without = {
        "growth_form": "rosette",
        "background_ok": True,
        "view_matches_recipe": False,
        "fill_ok": True,
        "verdict": "marginal",
    }
    _same(_parse(without), {**_GRADE, "reasons": ""})
    # The reasons a call does give come back as given, an empty string included.
    _same(_parse({**without, "reasons": "busy shelf"}), {**_GRADE, "reasons": "busy shelf"})
    _same(_parse({**without, "reasons": ""}), {**_GRADE, "reasons": ""})


def test_the_call_is_read_from_among_other_content_blocks():
    """The forced call need not be the only block. Skipped without raising: a text block, a
    block with no `type` at all, a tool_use block with no `name`, another tool's call, and a
    block that has this tool's name but is not a tool_use block. The last three each carry a
    complete grade of their own, so reading any of them returns the wrong grade."""
    decoy = {
        "growth_form": "shrub",
        "background_ok": False,
        "view_matches_recipe": True,
        "fill_ok": False,
        "verdict": "reject",
        "reasons": "not the grade",
    }
    content = [
        NS(type="text", text="Looking at the frame."),
        NS(),
        NS(type="tool_use", input=decoy),
        _tool_call(decoy, name="record_verdict"),
        NS(type="server_tool_use", name="record_input_grade", input=decoy),
        _tool_call(_CALL),
    ]
    _same(_parse_grade(NS(content=content)), _GRADE)


def test_a_response_with_no_grade_call_is_refused():
    """No content attribute at all, no blocks, prose only, or only another tool's call."""
    other_tool = _tool_call(_CALL, name="record_verdict")
    assert _refusal(NS()) == _NO_CALL
    assert _refusal(NS(content=[])) == _NO_CALL
    assert _refusal(NS(content=[NS(type="text", text="It looks fine.")])) == _NO_CALL
    assert _refusal(NS(content=[other_tool])) == _NO_CALL
    # Positive control: the last of those responses, with the grade call after it, is read.
    _same(_parse_grade(NS(content=[other_tool, _tool_call(_CALL)])), _GRADE)


def test_a_tool_input_that_is_not_an_object_is_refused_by_name():
    assert _refused(True) == "record_input_grade: tool input is bool, not an object"
    assert _refused([_CALL]) == "record_input_grade: tool input is list, not an object"
    # Positive control: the same grade as an object is read.
    _same(_parse(_CALL), _GRADE)


def test_a_growth_form_outside_the_morphology_set_is_refused():
    """A form the tool does not offer, the right word in the wrong case or the wrong type, and
    no form at all: an empty call and a call with no input are refused by this check first."""
    assert _refused({**_CALL, "growth_form": "cactus"}) == "invalid growth_form: 'cactus'"
    assert _refused({**_CALL, "growth_form": "Rosette"}) == "invalid growth_form: 'Rosette'"
    assert _refused({**_CALL, "growth_form": ["rosette"]}) == "invalid growth_form: ['rosette']"
    assert _refused({**_CALL, "growth_form": None}) == "invalid growth_form: None"
    assert _refused({}) == "invalid growth_form: None"
    assert _refused(None) == "invalid growth_form: None"
    # Positive control: the same call with a form the tool offers is read.
    _same(_parse({**_CALL, "growth_form": "shrub"}), {**_GRADE, "growth_form": "shrub"})


def test_a_verdict_outside_the_tools_three_is_refused():
    """A word the tool does not offer, the right word in the wrong case or the wrong type, a
    number, and no verdict at all."""
    assert _refused({**_CALL, "verdict": "great"}) == "invalid verdict: 'great'"
    assert _refused({**_CALL, "verdict": "Good"}) == "invalid verdict: 'Good'"
    assert _refused({**_CALL, "verdict": ["good"]}) == "invalid verdict: ['good']"
    assert _refused({**_CALL, "verdict": 1}) == "invalid verdict: 1"
    no_verdict = {k: v for k, v in _CALL.items() if k != "verdict"}
    assert _refused(no_verdict) == "invalid verdict: None"
    # Positive control: the same call with a verdict the tool offers is read.
    _same(_parse({**no_verdict, "verdict": "good"}), {**_GRADE, "verdict": "good"})


def test_a_call_missing_a_flag_is_refused_and_names_every_flag_it_lacks():
    def without(*flags):
        return {k: v for k, v in _CALL.items() if k not in flags}

    assert _refused(without("background_ok")) == "record_input_grade: missing ['background_ok']"
    assert _refused(without("view_matches_recipe")) == (
        "record_input_grade: missing ['view_matches_recipe']"
    )
    assert _refused(without("fill_ok")) == "record_input_grade: missing ['fill_ok']"
    assert _refused(without("fill_ok", "background_ok", "view_matches_recipe")) == (
        "record_input_grade: missing ['background_ok', 'view_matches_recipe', 'fill_ok']"
    )
    # Positive control: with nothing left out, the same call is read.
    _same(_parse(without()), _GRADE)


def test_a_flag_that_is_not_a_boolean_is_refused_not_read_by_its_truthiness():
    """Each flag is the grader's yes or no on one check, and only a JSON boolean says which.
    `bool()` used to read whatever arrived: the strings "false" and "no" came back True, a yes
    the grader never gave, and a null came back False, a no it never gave either. A call like
    that is malformed, as one whose growth form or verdict is outside the tool's enum is, and
    is refused like it, with a message that names the flag and the type it carries."""
    not_booleans = [
        ("false", "str"),
        ("no", "str"),
        ("true", "str"),
        ("", "str"),
        (0, "int"),
        (1, "int"),
        (0.0, "float"),
        (None, "NoneType"),
        ([], "list"),
        ([False], "list"),
        ({"value": False}, "dict"),
    ]
    for flag in ("background_ok", "view_matches_recipe", "fill_ok"):
        for value, kind in not_booleans:
            assert _refused({**_CALL, flag: value}) == (
                f"record_input_grade: '{flag}' is {kind}, not a boolean"
            ), (flag, value)
    # Of two flags that are not booleans, the one the tool lists first is named.
    assert _refused({**_CALL, "fill_ok": None, "view_matches_recipe": "no"}) == (
        "record_input_grade: 'view_matches_recipe' is str, not a boolean"
    )
    # Positive control: the same call with a boolean in each of those flags is read as sent.
    _same(
        _parse({**_CALL, "fill_ok": False, "view_matches_recipe": True}),
        {**_GRADE, "fill_ok": False, "view_matches_recipe": True},
    )
