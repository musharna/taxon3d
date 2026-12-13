"""Exact-value tests for app.judge (mutation sweep, #195).

Each test pins the whole value a function returns or sends, written out by hand, so a
change to any key, string, default or argument is a failure rather than a pass. The judge
client is an in-process recorder: no network, no API key.
"""

from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace as NS

import pytest

from app import judge


def test_swap_group_id_is_the_first_16_hex_of_sha1_of_the_sorted_key():
    # sha1("1:10:20:3:multi4") = 798419287ffe35035f38bda6406b2b8e903e1a9a, worked out apart
    # from the code. Both orders of the two outputs give the same id.
    assert judge.swap_group_id(1, 10, 20, 3, "multi4") == "798419287ffe3503"
    assert judge.swap_group_id(1, 20, 10, 3, "multi4") == "798419287ffe3503"
    # sha1("7:5:9:2:single") = 3c1cf4a4fae75db1e4e1aac18752c3e74cba4229
    assert judge.swap_group_id(7, 9, 5, 2, "single") == "3c1cf4a4fae75db1"


def test_swap_group_id_works_where_openssl_refuses_sha1_for_security(monkeypatch):
    """On a FIPS-mode OpenSSL, sha1 is refused unless the caller marks it as not used for
    security; the id is a grouping key, so it must say so."""
    real_sha1 = hashlib.sha1

    def fips_sha1(data=b"", *, usedforsecurity=True):
        if usedforsecurity:
            raise ValueError("[digital envelope routines] unsupported")
        return real_sha1(data, usedforsecurity=False)

    monkeypatch.setattr(hashlib, "sha1", fips_sha1)
    with pytest.raises(ValueError, match=r"^\[digital envelope routines\] unsupported$"):
        hashlib.sha1(b"1:10:20:3:multi4")  # the stand-in does refuse a security use
    assert judge.swap_group_id(1, 10, 20, 3, "multi4") == "798419287ffe3503"


def test_img_is_a_base64_png_image_block():
    assert judge._img("QUFB") == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "QUFB"},
    }


def test_build_messages_is_one_user_turn_with_the_whole_rubric_and_both_sheets():
    msgs = judge.build_messages(
        "Solanum lycopersicum",
        "Generate a tomato plant",
        "Leaf shape",
        "Compound, pinnate leaves",
        "QUFB",
        "QkJC",
    )
    assert msgs == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are judging two AI-generated 3D models of: Solanum lycopersicum.\n"
                        "Generation task: Generate a tomato plant\n\n"
                        "Criterion — Leaf shape: Compound, pinnate leaves\n\n"
                        "Each image is a contact sheet of one model rendered from several "
                        "angles on a neutral gray background. The FIRST image is Model A; the "
                        "SECOND is Model B. Decide which model better satisfies the criterion, "
                        "then call record_verdict. Use 'tie' only if genuinely "
                        "indistinguishable, and 'bad' only if BOTH are unusable for this "
                        "criterion."
                    ),
                },
                {"type": "text", "text": "Model A:"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "QUFB"},
                },
                {"type": "text", "text": "Model B:"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "QkJC"},
                },
            ],
        }
    ]


def _verdict_block(winner="a", rationale="A has every leaflet."):
    return NS(
        type="tool_use",
        name="record_verdict",
        input={"winner": winner, "rationale": rationale},
    )


def test_parse_verdict_reads_only_a_tool_use_block_named_record_verdict():
    resp = NS(
        content=[
            NS(text="no type and no name"),  # read with defaults, never as an attribute error
            NS(type="text", name="record_verdict", input={"winner": "b", "rationale": "x"}),
            NS(type="tool_use", input={"winner": "b", "rationale": "no name"}),
            NS(type="tool_use", name="other_tool", input={"winner": "tie", "rationale": "y"}),
            _verdict_block("a", "A has every leaflet."),
            _verdict_block("b", "a second call is never read"),
        ]
    )
    assert judge.parse_verdict(resp) == ("a", "A has every leaflet.")


def test_parse_verdict_without_a_rationale_returns_an_empty_one():
    resp = NS(content=[NS(type="tool_use", name="record_verdict", input={"winner": "tie"})])
    assert judge.parse_verdict(resp) == ("tie", "")


def _exactly(msg: str) -> str:
    return f"^{re.escape(msg)}$"


def test_parse_verdict_refusals_name_the_problem_beside_a_verdict_it_accepts():
    # Positive control first: the same shapes with a well-formed block parse.
    assert judge.parse_verdict(NS(content=[_verdict_block("bad", "both empty")])) == (
        "bad",
        "both empty",
    )
    with pytest.raises(ValueError, match=_exactly("no record_verdict tool_use block in response")):
        judge.parse_verdict(object())  # a response with no content at all
    with pytest.raises(ValueError, match=_exactly("no record_verdict tool_use block in response")):
        judge.parse_verdict(NS(content=[]))
    with pytest.raises(
        ValueError, match=_exactly("record_verdict: tool input is list, not an object")
    ):
        judge.parse_verdict(NS(content=[NS(type="tool_use", name="record_verdict", input=["a"])]))
    with pytest.raises(ValueError, match=_exactly("invalid winner: 'left'")):
        judge.parse_verdict(NS(content=[_verdict_block("left")]))
    with pytest.raises(ValueError, match=_exactly("invalid winner: ['a']")):
        judge.parse_verdict(NS(content=[_verdict_block(["a"])]))
    with pytest.raises(ValueError, match=_exactly("invalid winner: None")):
        judge.parse_verdict(NS(content=[NS(type="tool_use", name="record_verdict", input=None)]))


class _RecordingClient:
    """Stands in for anthropic.Anthropic: records every messages.create call's kwargs and
    answers with one verdict block."""

    def __init__(self, response):
        self.calls = []
        self._response = response
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


def test_judge_pair_sends_one_forced_tool_call_and_returns_its_verdict():
    client = _RecordingClient(NS(content=[_verdict_block("b", "B keeps the stolons.")]))
    out = judge.judge_pair(
        client,
        species="Fragaria vesca",
        prompt="Generate a strawberry plant",
        criterion_name="Stolons",
        criterion_desc="Runners present and attached",
        sheet_a_b64="QUFB",
        sheet_b_b64="QkJC",
    )
    assert out == ("b", "B keeps the stolons.")
    assert client.calls == [
        {
            "model": "claude-sonnet-4-6",
            "max_tokens": 400,
            "tools": [
                {
                    "name": "record_verdict",
                    "description": "Record which 3D model better satisfies the criterion.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "winner": {
                                "type": "string",
                                "enum": ["a", "b", "tie", "bad"],
                                "description": "a=Model A better, b=Model B better, tie=equal, "
                                "bad=both unusable for this criterion",
                            },
                            "rationale": {
                                "type": "string",
                                "description": "One sentence justification.",
                            },
                        },
                        "required": ["winner", "rationale"],
                    },
                }
            ],
            "tool_choice": {"type": "tool", "name": "record_verdict"},
            # build_messages' text is pinned word for word above; here each argument must
            # reach it in its own place.
            "messages": judge.build_messages(
                "Fragaria vesca",
                "Generate a strawberry plant",
                "Stolons",
                "Runners present and attached",
                "QUFB",
                "QkJC",
            ),
        }
    ]
