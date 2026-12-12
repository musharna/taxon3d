"""`completeness.score_completeness`, pinned to exact values (nightly mutation survivors, #195).

test_completeness_scorer.py hands it a client whose `create` ignores its arguments, so the model,
the token cap, the tool list, the forced tool choice and the messages of the one judge call could
all change with no test failing. The client here records the call, and the test compares the
whole call. No network: the client returns a canned response.
"""

from __future__ import annotations

import pytest

from app import completeness
from app.completeness import COMPLETENESS_TOOL, score_completeness
from app.judge import JUDGE_MODEL
from app.organ_inventory import Organ, TaxonInventory

_ORGANS = [{"key": "axis", "status": "present"}, {"key": "leaf", "status": "absent"}]


class _Block:
    type = "tool_use"
    name = "record_completeness"

    def __init__(self, inp):
        self.input = inp


class _Resp:
    def __init__(self, content):
        self.content = content


class _RecordingClient:
    def __init__(self, resp):
        self._resp = resp
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._resp


_INV = TaxonInventory(
    taxon="Testus plantus",
    organs=(Organ("axis", "an upright stem", True), Organ("leaf", "green leaves", True)),
)


def test_score_completeness_makes_one_forced_tool_call_and_returns_its_parse():
    payload = {"organs_present": _ORGANS, "note": "half there"}
    client = _RecordingClient(_Resp([_Block(payload)]))
    out = score_completeness(client, b"\x89PNG-sheet", inventory=_INV)
    assert out == {"organs_present": _ORGANS, "note": "half there"}
    assert client.calls == [
        {
            "model": JUDGE_MODEL,
            "max_tokens": 500,
            "tools": [COMPLETENESS_TOOL],
            "tool_choice": {"type": "tool", "name": "record_completeness"},
            "messages": completeness._build_messages(b"\x89PNG-sheet", _INV),
        }
    ]


def test_score_completeness_passes_a_parse_failure_through():
    client = _RecordingClient(_Resp([]))
    with pytest.raises(ValueError) as e:
        score_completeness(client, b"png", inventory=_INV)
    assert str(e.value) == "no record_completeness tool_use block in response"
    assert len(client.calls) == 1
    good = _RecordingClient(_Resp([_Block({"organs_present": [], "note": "n"})]))
    assert score_completeness(good, b"png", inventory=_INV) == {"organs_present": [], "note": "n"}
