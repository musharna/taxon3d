from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app import traits


class _Block:
    type = "tool_use"
    name = "record_traits"

    def __init__(self, data):
        self.input = data


class _Resp:
    def __init__(self, data):
        self.content = [_Block(data)]


class _Client:
    def __init__(self, data):
        self._data = data
        self.messages = self

    def create(self, **kw):
        return _Resp(self._data)


def test_check_traits_parses_per_trait_verdicts():
    rubric = [
        {"key": "spadix", "trait_class": "presence", "expected": "present"},
        {"key": "leaf_shape", "trait_class": "organ_shape", "expected": "ovate"},
    ]
    client = _Client(
        {
            "traits": [
                {"trait_key": "spadix", "verdict": "present_correct", "rationale": "visible"},
                {"trait_key": "leaf_shape", "verdict": "absent", "rationale": "no leaves"},
            ]
        }
    )
    out = traits.check_traits(
        client, species="Amorphophallus", prompt="model it", sheet_b64="x", traits=rubric
    )
    by = {o["trait_key"]: o for o in out}
    assert by["spadix"]["verdict"] == "present_correct"
    assert by["spadix"]["trait_class"] == "presence"  # carried from the rubric
    assert by["leaf_shape"]["verdict"] == "absent"


def test_parse_traits_rejects_unknown_verdict():
    rubric = [{"key": "k", "trait_class": "color", "expected": "red"}]
    bad = _Resp({"traits": [{"trait_key": "k", "verdict": "banana", "rationale": ""}]})
    try:
        traits.parse_traits(bad, rubric)
        assert False, "expected ValueError"
    except ValueError:
        pass


# ---- parse_traits, pinned exactly (#195: 28 of its mutants survived the nightly) ----

_RUBRIC = [
    {"key": "spadix", "trait_class": "presence", "expected": "present"},
    {"key": "leaf_shape", "trait_class": "organ_shape", "expected": "ovate"},
]
_ROWS = [
    {"trait_key": "leaf_shape", "verdict": "present_wrong", "rationale": "cordate, not ovate"},
    {"trait_key": "stem", "verdict": "absent", "rationale": "not in the rubric"},
    {"trait_key": "spadix", "verdict": "not_assessable", "extra": 1},
]
_PARSED = [
    {
        "trait_key": "leaf_shape",
        "trait_class": "organ_shape",
        "verdict": "present_wrong",
        "rationale": "cordate, not ovate",
    },
    {
        "trait_key": "spadix",
        "trait_class": "presence",
        "verdict": "not_assessable",
        "rationale": "",
    },
]


def _tool(data, name="record_traits", type_="tool_use"):
    return NS(type=type_, name=name, input=data)


def _raises_exactly(response, message):
    with pytest.raises(ValueError) as exc:
        traits.parse_traits(response, _RUBRIC)
    assert str(exc.value) == message


def test_parse_traits_returns_each_rubric_row_exactly_in_the_models_order():
    out = traits.parse_traits(NS(content=[_tool({"traits": _ROWS})]), _RUBRIC)
    # a key outside the rubric is dropped, an extra field is not carried, a row with no
    # rationale gets "", and the rows keep the order the model gave them
    assert out == _PARSED


def test_parse_traits_reads_only_a_tool_use_block_named_record_traits():
    decoy = {"traits": [{"trait_key": "spadix", "verdict": "absent", "rationale": "decoy"}]}
    content = [
        NS(),  # a block with neither a type nor a name
        NS(type="text", text="Here are my verdicts."),
        _tool(decoy, type_="text"),  # the right name on a block that is not a tool call
        _tool(decoy, name="record_verdict"),  # a tool call, but another tool
        NS(type="tool_use", input=decoy),  # a tool call with no name
        _tool({"traits": _ROWS}),
        _tool(decoy),  # a second record_traits block is not read
    ]
    assert traits.parse_traits(NS(content=content), _RUBRIC) == _PARSED


def test_parse_traits_with_no_record_traits_block_raises_its_exact_message():
    message = "no record_traits tool_use block in response"
    _raises_exactly(NS(), message)  # a response with no content at all
    _raises_exactly(NS(content=[]), message)
    _raises_exactly(NS(content=[_tool({"traits": _ROWS}, name="record_verdict")]), message)
    assert traits.parse_traits(NS(content=[_tool({"traits": _ROWS})]), _RUBRIC) == _PARSED


def test_parse_traits_names_the_tool_and_the_type_of_a_malformed_payload():
    _raises_exactly(NS(content=[_tool(True)]), "record_traits: tool input is bool, not an object")
    _raises_exactly(
        NS(content=[_tool({"traits": 1})]), "record_traits: 'traits' is int, not an array"
    )
    _raises_exactly(
        NS(content=[_tool({"traits": [_ROWS[0], 3]})]),
        "record_traits: entry is int, not an object",
    )
    assert traits.parse_traits(NS(content=[_tool({"traits": _ROWS})]), _RUBRIC) == _PARSED
    # an empty or absent list is an empty verdict set, not an error
    assert traits.parse_traits(NS(content=[_tool({"traits": []})]), _RUBRIC) == []
    assert traits.parse_traits(NS(content=[_tool(None)]), _RUBRIC) == []


def test_parse_traits_quotes_an_invalid_verdict_in_its_message():
    bad = {"trait_key": "spadix", "verdict": "banana", "rationale": "r"}
    _raises_exactly(NS(content=[_tool({"traits": [bad]})]), "invalid verdict: 'banana'")
    _raises_exactly(
        NS(content=[_tool({"traits": [{"trait_key": "spadix"}]})]), "invalid verdict: None"
    )
    assert traits.parse_traits(NS(content=[_tool({"traits": _ROWS})]), _RUBRIC) == _PARSED


def test_parse_traits_refuses_a_rationale_that_is_not_a_string():
    # A dict rationale used to be returned as is, and trait_judge.run_batch's insert of it
    # failed at the database, dropping every verdict of the output; D-Gen carried it to
    # ingest_best's write after its last round. It is now a bad response at the parser.
    rows = [{"trait_key": "spadix", "verdict": "absent", "rationale": {"why": "hidden"}}]
    _raises_exactly(
        NS(content=[_tool({"traits": rows})]),
        "record_traits: rationale for 'spadix' is dict, not a string",
    )
    rows = [{"trait_key": "leaf_shape", "verdict": "absent", "rationale": 3}]
    _raises_exactly(
        NS(content=[_tool({"traits": rows})]),
        "record_traits: rationale for 'leaf_shape' is int, not a string",
    )
    # a null rationale is no rationale, as an absent one is; a row outside the rubric is
    # ignored before its rationale is read; a string rationale is kept as given
    rows = [
        {"trait_key": "spadix", "verdict": "absent", "rationale": None},
        {"trait_key": "stem", "verdict": "absent", "rationale": ["not", "read"]},
        {"trait_key": "leaf_shape", "verdict": "present_correct", "rationale": " ovate "},
    ]
    assert traits.parse_traits(NS(content=[_tool({"traits": rows})]), _RUBRIC) == [
        {"trait_key": "spadix", "trait_class": "presence", "verdict": "absent", "rationale": ""},
        {
            "trait_key": "leaf_shape",
            "trait_class": "organ_shape",
            "verdict": "present_correct",
            "rationale": " ovate ",
        },
    ]
