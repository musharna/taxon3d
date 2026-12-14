"""A reference-QA response with no forced tool call is a clear error, not StopIteration.

`assess_composition` and `assess_subject` found their block with a bare
`next(b for b in resp.content if b.type == "tool_use")`. A response carrying no tool_use block
(a refusal, or a `max_tokens` stop before the call) raised StopIteration with no message, and a
tool_use block for some OTHER tool was read as if it were the forced one. Every other forced-tool
parser here raises `ValueError("no <tool> tool_use block in response")` and matches the tool by
name. Found by the Hypothesis pass in tests/test_property_fuzz.py.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app import reference_qa

_PHOTO = b"\xff\xd8\xff"  # a JPEG magic; the media type is sniffed from it


class _Client:
    def __init__(self, content: list):
        self.messages = NS(create=lambda **_kw: NS(content=content))


def _composition(content: list) -> dict:
    return reference_qa.assess_composition(_Client(content), _PHOTO, taxon="Rosa", common="rose")


def _subject(content: list) -> dict:
    return reference_qa.assess_subject(_Client(content), _PHOTO, taxon="Rosa", common="rose")


_TEXT_ONLY = [NS(type="text", text="I can't judge this photo.")]


@pytest.mark.parametrize("content", [[], _TEXT_ONLY], ids=["empty", "text-only"])
def test_composition_without_its_tool_call_is_a_clear_error(content):
    with pytest.raises(ValueError, match="no record_composition tool_use block"):
        _composition(content)


@pytest.mark.parametrize("content", [[], _TEXT_ONLY], ids=["empty", "text-only"])
def test_subject_without_its_tool_call_is_a_clear_error(content):
    with pytest.raises(ValueError, match="no record_subject tool_use block"):
        _subject(content)


def test_another_tools_block_is_not_read_as_the_forced_one():
    other = NS(type="tool_use", name="record_verdict", input={"shows": "whole_organism"})
    with pytest.raises(ValueError, match="no record_composition tool_use block"):
        _composition([other])
    other = NS(type="tool_use", name="record_verdict", input={"verdict": "match"})
    with pytest.raises(ValueError, match="no record_subject tool_use block"):
        _subject([other])


def test_the_forced_block_is_found_after_text_and_still_read():
    """Positive control: text before the call is skipped, and the call's verdict is read."""
    comp = NS(type="tool_use", name="record_composition", input={"shows": "whole_organism"})
    assert _composition([*_TEXT_ONLY, comp]) == {"isolated": False, "note": ""}
    subj = NS(type="tool_use", name="record_subject", input={"verdict": "match", "subject": "R"})
    got = _subject([*_TEXT_ONLY, subj])
    assert got["ok"] is True and got["subject"] == "R"
