"""`reference_qa.assess_composition`, pinned to exact values (nightly mutation survivors, #195).

The composition tests elsewhere check `isolated` for one `isolated_part` call and that its note
contains "gourd" (test_reference_qa.py), the whole result for one more `isolated_part` call, and a
refusal with `match="record_composition"`, a regex search (test_malformed_external_inputs.py).
The nightly mutation run left 67 of this function's 103 mutants alive under them: nothing looked
at the request the model receives (the model, the token budget, the forced tool, the shape of the
message, the prompt's wording), at what a call with no `note` comes back as, or at a content block
with no `type`, and the search still matched a mangled `XXrecord_compositionXX`. Every test here
compares a whole value, so a change to any of those fails one of them.

The one mutant these leave alive is equivalent: `.decode("ASCII")` for `.decode("ascii")`.
Codec lookup ignores case (`codecs.lookup("ASCII") is codecs.lookup("ascii")`), so the two
calls run the same codec on every input.

No test here reaches the network: the client is a stub that records each request it is given.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app import reference_qa
from app.judge import JUDGE_MODEL

_JPEG = b"\xff\xd8\xff jpeg"
_JPEG_B64 = "/9j/IGpwZWc="  # base64 of _JPEG, written out rather than computed by the test
_PNG = b"\x89PNG\r\n\x1a\n png"
_PNG_B64 = "iVBORw0KGgogcG5n"  # base64 of _PNG

# The question the model is asked about a porcini photo. Written out in full: the verdict is only
# as good as this question, so an edit to it should arrive as a change to this text.
_PORCINI_PROMPT = (
    "This is a reference photograph of porcini (Boletus edulis). Judge its COMPOSITION only. Does "
    "it show the WHOLE living organism in its natural or growing context — a plant with "
    "stems/leaves/roots, or a whole intact fungus on its substrate — or does it show ONLY an "
    "ISOLATED, detached, or harvested part, e.g. a single picked fruit/gourd sitting on a table or "
    "a lone cut mushroom with no body/context? Call record_composition with 'whole_organism' or "
    "'isolated_part'."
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
    return NS(type="tool_use", name="record_composition", input=payload)


def _assess(payload):
    """The porcini check, answered by one record_composition call carrying `payload`."""
    client = _Client([_tool_call(payload)])
    return reference_qa.assess_composition(client, _JPEG, taxon="Boletus edulis", common="porcini")


def test_the_request_is_one_forced_record_composition_call_on_the_photo_and_the_exact_prompt():
    c = _Client([_tool_call({"shows": "whole_organism", "note": ""})])
    reference_qa.assess_composition(c, _JPEG, taxon="Boletus edulis", common="porcini")
    assert c.requests == [
        {
            "model": JUDGE_MODEL,
            "max_tokens": 300,
            "tools": [reference_qa.COMPOSITION_TOOL],
            "tool_choice": {"type": "tool", "name": "record_composition"},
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
                        {"type": "text", "text": _PORCINI_PROMPT},
                    ],
                }
            ],
        }
    ]


def test_the_image_block_declares_the_type_the_photo_bytes_are():
    """The parameter is named `photo_png`, but gallery photos are JPEGs (pinned above), and the API
    refuses an image whose declared type does not match its bytes: a PNG must be declared as one."""
    c = _Client([_tool_call({"shows": "whole_organism", "note": ""})])
    reference_qa.assess_composition(c, _PNG, taxon="Boletus edulis", common="porcini")
    assert c.requests[0]["messages"][0]["content"][0] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": _PNG_B64},
    }


def test_each_verdict_the_tool_offers_comes_back_exactly_with_its_note():
    """The tool offers two verdicts, and the result reads them by these literal values."""
    shows = reference_qa.COMPOSITION_TOOL["input_schema"]["properties"]["shows"]
    assert shows["enum"] == ["whole_organism", "isolated_part"]
    assert _assess({"shows": "whole_organism", "note": "cap and stem in leaf litter"}) == {
        "isolated": False,
        "note": "cap and stem in leaf litter",
    }
    assert _assess({"shows": "isolated_part", "note": "a lone cut cap on a board"}) == {
        "isolated": True,
        "note": "a lone cut cap on a board",
    }


def test_a_call_with_no_note_keeps_its_verdict_and_reads_as_an_empty_note():
    """The tool's schema requires `note`, but a call can leave it out: the verdict still stands
    and the note is the empty string the docstring promises, not None or a placeholder."""
    assert _assess({"shows": "whole_organism"}) == {"isolated": False, "note": ""}
    assert _assess({"shows": "isolated_part"}) == {"isolated": True, "note": ""}


def test_the_tool_call_is_read_from_among_other_content_blocks():
    """The forced call need not be the first block: a text block before it is skipped, and so
    is a block with no `type` at all, which is read as no type rather than raising."""
    recorded = {"shows": "isolated_part", "note": "a single picked gourd on a table"}
    content = [NS(type="text", text="Looking at the frame."), NS(), _tool_call(recorded)]
    out = reference_qa.assess_composition(
        _Client(content), _JPEG, taxon="Boletus edulis", common="porcini"
    )
    assert out == {"isolated": True, "note": "a single picked gourd on a table"}


def test_a_tool_input_that_is_not_an_object_is_refused_by_name():
    with pytest.raises(ValueError) as refused:
        _assess(True)
    assert str(refused.value) == "record_composition: tool input is bool, not an object"
    # Positive control: an object input is read.
    assert _assess({"shows": "whole_organism", "note": "n"}) == {"isolated": False, "note": "n"}


def test_a_call_with_no_valid_verdict_fails_closed_as_isolated():
    """Only an explicit `whole_organism` says the photo shows the whole organism. An empty call,
    one with no input at all (`tool_input` reads that as empty), a note with no verdict and a value
    outside the tool's enum say nothing of the kind, so each must fail the composition check
    rather than pass it as a whole-organism verdict does: the per-check form of #147, where an
    unjudged photo stopped passing. Each of these used to come back `isolated: False`."""
    unjudged = [
        ({}, ""),
        (None, ""),
        ({"note": "could not tell"}, "could not tell"),
        ({"shows": None, "note": ""}, ""),
        ({"shows": "whole organism", "note": ""}, ""),  # outside the enum: a space for the "_"
        ({"shows": ["whole_organism"], "note": ""}, ""),  # the right word as the wrong type
    ]
    for payload, note in unjudged:
        assert _assess(payload) == {"isolated": True, "note": note}, payload
    # Positive control: an explicit whole-organism verdict still passes, with a note or without.
    assert _assess({"shows": "whole_organism", "note": "n"}) == {"isolated": False, "note": "n"}
    assert _assess({"shows": "whole_organism"}) == {"isolated": False, "note": ""}
