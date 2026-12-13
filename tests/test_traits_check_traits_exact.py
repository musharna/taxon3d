"""traits.check_traits, pinned to the exact request it sends (#195).

The only test of check_traits used a client that ignored its arguments, so 22 of its 32
mutants survived the nightly: the model, the token cap, the forced tool choice and the
messages could each be dropped or changed with no test failing. The client here records
every call and the test compares the whole call with a literal. No network is used."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app import traits
from app.judge import JUDGE_MODEL


class _RecordingClient:
    def __init__(self, response):
        self._response = response
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return self._response


_RUBRIC = [
    {"key": "spadix", "trait_class": "presence", "expected": "present"},
    {"key": "leaf_shape", "trait_class": "organ_shape", "expected": "ovate"},
]
_SHEET = "iVBORw0KGgoAAAANSUhEUg=="


def _reply(rows):
    return NS(content=[NS(type="tool_use", name="record_traits", input={"traits": rows})])


def _check(client):
    return traits.check_traits(
        client,
        species="Amorphophallus titanum",
        prompt="a corpse flower in bloom",
        sheet_b64=_SHEET,
        traits=_RUBRIC,
    )


def test_check_traits_sends_one_forced_record_traits_call_exactly():
    client = _RecordingClient(
        _reply([{"trait_key": "spadix", "verdict": "present_correct", "rationale": "visible"}])
    )
    _check(client)
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call == {
        "model": JUDGE_MODEL,
        "max_tokens": 1500,
        "tools": [traits.TRAITS_TOOL],
        "tool_choice": {"type": "tool", "name": "record_traits"},
        "messages": traits.build_trait_messages(
            "Amorphophallus titanum", "a corpse flower in bloom", _SHEET, _RUBRIC
        ),
    }
    assert call["tools"][0] is traits.TRAITS_TOOL
    # the messages carry this call's species, task, sheet and traits, not placeholders
    text = call["messages"][0]["content"][0]["text"]
    assert text.startswith(
        "You are checking an AI-generated 3D model of: Amorphophallus titanum.\n"
        "Generation task: a corpse flower in bloom\n\n"
    )
    assert text.endswith(
        "Traits:\n- spadix (presence): expected present\n- leaf_shape (organ_shape): expected ovate"
    )
    assert call["messages"][0]["content"][1]["source"]["data"] == _SHEET


def test_check_traits_returns_the_parsed_verdicts_against_its_own_rubric():
    rows = [
        {"trait_key": "leaf_shape", "verdict": "absent", "rationale": "no leaves"},
        {"trait_key": "stem", "verdict": "absent", "rationale": "not in this rubric"},
        {"trait_key": "spadix", "verdict": "present_correct", "rationale": "visible"},
    ]
    assert _check(_RecordingClient(_reply(rows))) == [
        {
            "trait_key": "leaf_shape",
            "trait_class": "organ_shape",
            "verdict": "absent",
            "rationale": "no leaves",
        },
        {
            "trait_key": "spadix",
            "trait_class": "presence",
            "verdict": "present_correct",
            "rationale": "visible",
        },
    ]


def test_check_traits_raises_the_parsers_error_on_a_reply_with_no_tool_call():
    client = _RecordingClient(NS(content=[NS(type="text", text="I cannot see the model.")]))
    with pytest.raises(ValueError) as exc:
        _check(client)
    assert str(exc.value) == "no record_traits tool_use block in response"
    assert len(client.calls) == 1
    ok = [{"trait_key": "spadix", "verdict": "absent", "rationale": ""}]
    assert _check(_RecordingClient(_reply(ok))) == [
        {"trait_key": "spadix", "trait_class": "presence", "verdict": "absent", "rationale": ""}
    ]
