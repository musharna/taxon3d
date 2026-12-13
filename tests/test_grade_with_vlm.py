"""`input_grade.grade_with_vlm`, pinned to the whole request and result (nightly survivors, #195).

`grade_with_vlm` makes the one paid call of the input grader: a forced `record_input_grade` call
on the photo. Its tests read the image block's `media_type` out of the request and two fields of
the result, so the nightly left 20 of its mutants alive: the model, the token budget, the tool
list, the forced tool choice and the photo's encoding could all change with no test failing.
Every test here compares the whole request the client received and the whole dict returned.

No test here reaches the network: the client is a stand-in that records each call and answers
with a canned response.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app.input_grade import GRADE_TOOL, grade_with_vlm
from app.judge import JUDGE_MODEL
from app.morphology import StrategyEntry

# Two photos' leading bytes and their base64, written out: an expected value encoded by the
# test itself would pass an encoding the code got wrong the same way.
_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x02"
_JPEG_B64 = "/9j/4AAQSkZJRgABAg=="
_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_PNG_B64 = "iVBORw0KGgoAAAANSUhEUg=="

_ENTRY = StrategyEntry(
    capture_view="top-down",
    background="a white card",
    framing="subject centred",
    recon_mode="not in the prompt",
    nvs_pose_hint="not in the prompt",
    expected_failure="not in the prompt",
    min_px=1024,
)

_CALL = {
    "growth_form": "shrub",
    "background_ok": False,
    "view_matches_recipe": True,
    "fill_ok": False,
    "verdict": "reject",
    "reasons": "busy hedge behind it",
}


class _Client:
    """Anthropic-like client: records every `messages.create` call and answers each with
    `content`."""

    def __init__(self, content):
        self._content = content
        self.calls: list[dict] = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return NS(content=self._content)


def _grade_call(payload):
    return NS(type="tool_use", name="record_input_grade", input=payload)


def _prompt(growth_form: str) -> str:
    return (
        "You are grading ONE photo as the input for single-image to 3D reconstruction of a "
        "plant.\n"
        f"Expected growth form: {growth_form}. Recommended capture for this form — view: "
        "top-down; a white card; subject centred; >=1024px.\n\n"
        "First classify the plant's growth form. Then judge the photo AGAINST THE RECIPE FOR THE "
        "GROWTH FORM YOU OBSERVE: is the background plain/separable, does the view match that "
        "recipe, does the subject fill the frame? Do NOT penalize a top-down view for a rosette — "
        "that is correct for a radially-flat plant. Then call record_input_grade."
    )


def _request(growth_form: str, data: str, media_type: str) -> dict:
    """The whole request one grade sends, written out."""
    return {
        "model": JUDGE_MODEL,
        "max_tokens": 400,
        "tools": [GRADE_TOOL],
        "tool_choice": {"type": "tool", "name": "record_input_grade"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _prompt(growth_form)},
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": media_type, "data": data},
                    },
                ],
            }
        ],
    }


def test_the_photo_is_sent_in_one_forced_tool_call_and_its_grade_returned_whole():
    client = _Client([_grade_call(dict(_CALL))])
    got = grade_with_vlm(client, _JPEG, growth_form="rosette", strategy_entry=_ENTRY)
    assert client.calls == [_request("rosette", _JPEG_B64, "image/jpeg")]
    assert got == {
        "growth_form": "shrub",
        "background_ok": False,
        "view_matches_recipe": True,
        "fill_ok": False,
        "verdict": "reject",
        "reasons": "busy hedge behind it",
    }


def test_the_tool_is_the_grader_schema_itself_not_a_copy():
    """The request carries the module's schema, so the enum the parser checks against and the
    one the model is offered cannot drift apart."""
    client = _Client([_grade_call(dict(_CALL))])
    grade_with_vlm(client, _JPEG, growth_form="rosette", strategy_entry=_ENTRY)
    assert client.calls[0]["tools"][0] is GRADE_TOOL


def test_another_photo_and_form_change_only_their_own_places_in_the_request():
    client = _Client([_grade_call(dict(_CALL))])
    grade_with_vlm(client, _PNG, growth_form="graminoid", strategy_entry=_ENTRY)
    assert client.calls == [_request("graminoid", _PNG_B64, "image/png")]


def test_a_response_without_the_grade_call_raises_and_one_with_it_is_read():
    """The call's reply goes through `_parse_grade`: a reply with no grade is refused, with the
    request still made once, and the same photo graded is read."""
    text_only = _Client([NS(type="text", text="I think it is fine.")])
    with pytest.raises(ValueError) as refused:
        grade_with_vlm(text_only, _JPEG, growth_form="rosette", strategy_entry=_ENTRY)
    assert str(refused.value) == "no record_input_grade tool_use block in response"
    assert text_only.calls == [_request("rosette", _JPEG_B64, "image/jpeg")]

    graded = _Client([_grade_call(dict(_CALL))])
    assert grade_with_vlm(graded, _JPEG, growth_form="rosette", strategy_entry=_ENTRY)[
        "verdict"
    ] == ("reject")
