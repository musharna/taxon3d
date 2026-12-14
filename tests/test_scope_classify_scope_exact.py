"""scope.classify_scope, pinned to the exact request it sends (#195).

No test called classify_scope, so the model it falls back to, the token cap, the forced tool
choice and the messages could all change unseen. The client here records each call and
answers from a fixed reply; no network is used."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app import scope
from app.judge import JUDGE_MODEL

_SHEET = "iVBORw0KGgoAAAANSUhEUg=="


class _RecordingClient:
    def __init__(self, response):
        self._response = response
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return self._response


def _reply(payload):
    return NS(content=[NS(type="tool_use", name="record_scope", input=payload)])


def _expected_call(model):
    return {
        "model": model,
        "max_tokens": 300,
        "tools": [scope.SCOPE_TOOL],
        "tool_choice": {"type": "tool", "name": "record_scope"},
        "messages": scope.build_scope_messages("Zea mays", "a maize plant", _SHEET),
    }


def test_classify_scope_defaults_to_the_judge_model_and_returns_the_parsed_scope():
    client = _RecordingClient(
        _reply({"is_plant": True, "visible_parts": ["whole_plant", "flower"], "rationale": "r"})
    )
    out = scope.classify_scope(client, species="Zea mays", prompt="a maize plant", sheet_b64=_SHEET)
    assert out == {"is_plant": True, "visible_parts": ["flower", "whole_plant"], "rationale": "r"}
    assert client.calls == [_expected_call(JUDGE_MODEL)]
    assert client.calls[0]["tools"][0] is scope.SCOPE_TOOL


def test_classify_scope_sends_the_model_it_is_given():
    client = _RecordingClient(_reply({"is_plant": False, "visible_parts": [], "rationale": "x"}))
    out = scope.classify_scope(
        client, species="Zea mays", prompt="a maize plant", sheet_b64=_SHEET, model="judge-b"
    )
    assert out == {"is_plant": False, "visible_parts": [], "rationale": "x"}
    assert client.calls == [_expected_call("judge-b")]


def test_classify_scope_raises_on_a_reply_without_the_tool_call():
    client = _RecordingClient(NS(content=[NS(type="text", text="I cannot see it")]))
    with pytest.raises(ValueError) as exc:
        scope.classify_scope(client, species="Zea mays", prompt="a maize plant", sheet_b64=_SHEET)
    assert str(exc.value) == "no record_scope tool_use block in response"
    assert client.calls == [_expected_call(JUDGE_MODEL)]
    # positive control: the same call with the tool reply parses
    ok = _RecordingClient(_reply({"visible_parts": ["foliage"]}))
    assert scope.classify_scope(
        ok, species="Zea mays", prompt="a maize plant", sheet_b64=_SHEET
    ) == {"is_plant": True, "visible_parts": ["foliage"], "rationale": ""}
