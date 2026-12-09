"""`reference_qa.assess_subject`, pinned to exact values (nightly mutation survivors, #195).

The subject tests in test_reference_qa.py check `ok`, one returned `subject`, the image's media
type and that the morphotype appears somewhere in the prompt; test_malformed_external_inputs.py
checks a refusal with `match="record_subject"`, a regex search. The nightly mutation run left 72
of this function's 121 mutants alive under them: nothing looked at the rest of the request the
model receives (the model, the token budget, the forced tool, the shape of the message, the
prompt's wording), at the returned `verdict` and `note`, or at what a call missing its fields
comes back as, and the search still matched a mangled `XXrecord_subjectXX`. Every test here
compares a whole value, so a change to any of those fails one of them.

The one mutant these leave alive is equivalent: `.decode("ASCII")` for `.decode("ascii")`.
Codec lookup ignores case (`codecs.lookup("ASCII") is codecs.lookup("ascii")`), so the two
calls run the same codec on every input.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app import reference_qa
from app.judge import JUDGE_MODEL

_JPEG = b"\xff\xd8\xff jpeg"
_JPEG_B64 = "/9j/IGpwZWc="  # base64 of _JPEG, written out rather than computed by the test

# What the model is told to do, the same for every taxon. Written out in full: the verdict is
# only as good as this question, so an edit to it should arrive as a change to this text.
_RULES = (
    "Judge the MAIN SUBJECT of the frame, not merely what is present in it. Reject the photo if "
    "something else dominates (a predator holding it, the habitat, a person), if it is the right "
    "taxon in the wrong form (a wild ancestral type where a cultivated or domestic one is wanted, "
    "or vice versa), or if it is too obscured, distant, dead or damaged to judge a 3D model "
    "against. A correct identification is NOT sufficient — an accurate record of the species can "
    "still be a useless reference. Then call record_subject."
)


class _Client:
    """Anthropic-like client: records every request and answers each with `content`."""

    def __init__(self, content):
        self.content = content
        self.requests: list[dict] = []
        self.messages = self

    def create(self, **kw):
        self.requests.append(kw)
        return NS(content=self.content)


def _tool_call(payload):
    return NS(type="tool_use", name="record_subject", input=payload)


def _assess(payload):
    """The goldfish check, answered by one record_subject call carrying `payload`."""
    client = _Client([_tool_call(payload)])
    return reference_qa.assess_subject(client, _JPEG, taxon="Carassius auratus", common="goldfish")


def test_the_request_is_one_forced_record_subject_call_on_the_photo_and_the_exact_prompt():
    """No morphotype: the reference should show the common name with the binomial."""
    c = _Client([_tool_call({"subject": "Carassius auratus", "verdict": "match", "note": ""})])
    reference_qa.assess_subject(c, _JPEG, taxon="Carassius auratus", common="goldfish")
    assert c.requests == [
        {
            "model": JUDGE_MODEL,
            "max_tokens": 400,
            "tools": [reference_qa.SUBJECT_TOOL],
            "tool_choice": {"type": "tool", "name": "record_subject"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": _JPEG_B64,
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                "This photograph is used as a REFERENCE for goldfish (Carassius "
                                "auratus) — a voter looks at it to judge whether a 3D model "
                                "resembles the real organism. The reference should show goldfish "
                                "(Carassius auratus).\n\n" + _RULES
                            ),
                        },
                    ],
                }
            ],
        }
    ]


def test_a_morphotype_is_what_the_reference_should_show():
    c = _Client([_tool_call({"subject": "Rosa", "verdict": "match", "note": ""})])
    reference_qa.assess_subject(
        c, _JPEG, taxon="Rosa", common="rose", morphotype="a cultivated garden rose in bloom"
    )
    assert c.requests[0]["messages"][0]["content"][1]["text"] == (
        "This photograph is used as a REFERENCE for rose (Rosa) — a voter looks at it to judge "
        "whether a 3D model resembles the real organism. The reference should show a cultivated "
        "garden rose in bloom.\n\n" + _RULES
    )


def test_each_verdict_comes_back_exactly_as_recorded_and_only_match_passes():
    for verdict, ok in [
        ("match", True),
        ("different_organism", False),
        ("wrong_form", False),
        ("not_identifiable", False),
    ]:
        recorded = {"subject": "Ardea herodias", "verdict": verdict, "note": "a heron holds it"}
        assert _assess(recorded) == {
            "ok": ok,
            "subject": "Ardea herodias",
            "verdict": verdict,
            "note": "a heron holds it",
        }


def test_a_call_missing_its_fields_fails_closed_as_not_identifiable():
    """An empty call, or one with no input at all (`tool_input` reads that as empty), is not a
    judgement the model made, so it must not pass: it reads as `not_identifiable`."""
    unjudged = {"ok": False, "subject": "", "verdict": "not_identifiable", "note": ""}
    assert _assess({}) == unjudged
    assert _assess(None) == unjudged
    # Positive control: a call that carries only its verdict passes, the text fields empty.
    assert _assess({"verdict": "match"}) == {
        "ok": True,
        "subject": "",
        "verdict": "match",
        "note": "",
    }


def test_the_tool_call_is_read_from_among_other_content_blocks():
    """The forced call need not be the first block: a text block before it is skipped, and so
    is a block with no `type` at all, which is read as no type rather than raising."""
    recorded = {"subject": "Carassius auratus", "verdict": "match", "note": "fins legible"}
    content = [NS(type="text", text="Looking at the fins."), NS(), _tool_call(recorded)]
    out = reference_qa.assess_subject(
        _Client(content), _JPEG, taxon="Carassius auratus", common="goldfish"
    )
    assert out == {
        "ok": True,
        "subject": "Carassius auratus",
        "verdict": "match",
        "note": "fins legible",
    }


def test_a_tool_input_that_is_not_an_object_is_refused_by_name():
    with pytest.raises(ValueError) as refused:
        _assess(True)
    assert str(refused.value) == "record_subject: tool input is bool, not an object"
    # Positive control: an object input is read.
    assert _assess({"subject": "Carassius auratus", "verdict": "match", "note": "n"}) == {
        "ok": True,
        "subject": "Carassius auratus",
        "verdict": "match",
        "note": "n",
    }
