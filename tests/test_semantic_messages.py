"""`semantic._build_messages`, pinned to exact values (nightly mutation survivors, #195).

The prompt tests in test_semantic_scorer.py and test_semantic_generalization.py check that a few
words appear somewhere in the prompt, most of them after `.lower()`, and that the second content
block is an image. The nightly mutation run left 52 of this function's 67 mutants alive under
them. The wording or letter case of every fixed sentence the admissibility judge reads (what it
judges, each reject code's definition, the `ok` and `uncertain` answers, the instruction to call
the tool), the colonial note, the taxon framing that a missing taxon must leave out, and the
message's role and its text block's type could all change with no test failing. Every test here
compares a whole value, so a change to any of those fails one of them.
"""

from __future__ import annotations

from pathlib import Path

from app import semantic

_PNG = b"\x89PNG\r\n\x1a\n"  # the 8-byte PNG signature, standing in for a contact sheet
_PNG_B64 = "iVBORw0KGgo="  # base64 of _PNG, written out rather than computed by the test

# The prompt, cut where a taxon's framing and the colonial note go in. Written out in full: an
# admissibility verdict is only as good as this question, so an edit to it should arrive as a
# change to this text.
_OPENING = "This is a contact sheet of a generated 3D model"
_UP_TO_MULTIPLE = (
    " rendered from several angles on a neutral gray background. This is an ADMISSIBILITY check "
    "ONLY — judge whether the model is a SINGLE, WHOLE organism suitable to vote on. It is NOT a "
    "quality or fidelity check: a low-fidelity, crude, or inaccurate rendering that is still "
    "recognizably a single whole living thing is ADMISSIBLE (`ok`) — voters judge fidelity, not "
    "you. Reject ONLY as: `multiple` (clearly more than one DISTINCT organism, or a cluttered "
    "scene with unrelated distractor objects);"
)
_COLONIAL_NOTE = (
    " NOTE: this organism naturally grows in clusters/colonies (overlapping shelf/bracket fungi) "
    "— a cluster of the same species is its natural form and is a SINGLE valid subject; do NOT "
    "call that `multiple`."
)
_FROM_SUB_PART = (
    " `sub_part` (only a detached part — a single organ or appendage on its own — not a whole "
    "organism); `not_the_organism` (NOT a plausible whole organism at all — junk or broken "
    "geometry, a featureless blob, or an unrelated everyday object; do NOT use this merely "
    "because the shape is a poor or inaccurate depiction of the intended organism). Otherwise "
    "answer `ok`. If you genuinely cannot tell, answer `uncertain`. Reject ONLY when clearly "
    "inadmissible; when in doubt, prefer `ok` or `uncertain`. Then call record_admissibility."
)


def _turn(prompt: str) -> list[dict]:
    """The one user turn the judge receives: the prompt, then the contact sheet."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": _PNG_B64},
                },
            ],
        }
    ]


def test_the_judge_gets_one_user_turn_naming_the_taxon_then_the_sheet():
    assert semantic._build_messages(_PNG, "Zea mays") == _turn(
        _OPENING + ", intended to be Zea mays," + _UP_TO_MULTIPLE + _FROM_SUB_PART
    )


def test_only_a_colonial_taxon_gets_the_cluster_note_after_multiple():
    """Trametes versicolor grows as overlapping brackets, so a cluster of it is one subject; the
    note follows the `multiple` rule it qualifies. Boletus edulis, also a fungus, grows as single
    fruiting bodies and gets the same prompt without it."""
    assert semantic._build_messages(_PNG, "Trametes versicolor") == _turn(
        _OPENING
        + ", intended to be Trametes versicolor,"
        + _UP_TO_MULTIPLE
        + _COLONIAL_NOTE
        + _FROM_SUB_PART
    )
    assert semantic._build_messages(_PNG, "Boletus edulis") == _turn(
        _OPENING + ", intended to be Boletus edulis," + _UP_TO_MULTIPLE + _FROM_SUB_PART
    )


def test_without_a_taxon_only_the_framing_is_left_out():
    """A task with no TraitRubric is scored with taxon=None (enumerate_semantic_work), and an
    empty taxon reads the same: the ", intended to be ...," framing goes and every rule stays.
    The named-taxon prompt beside them shows the framing is the only difference."""
    unframed = _turn(_OPENING + _UP_TO_MULTIPLE + _FROM_SUB_PART)
    assert semantic._build_messages(_PNG, None) == unframed
    assert semantic._build_messages(_PNG, "") == unframed
    assert semantic._build_messages(_PNG, "Solanum lycopersicum") == _turn(
        _OPENING + ", intended to be Solanum lycopersicum," + _UP_TO_MULTIPLE + _FROM_SUB_PART
    )


def test_the_paper_appendix_quotes_the_prompt_the_gate_sends():
    """docs/paper/cprime-rater-instructions.md quotes this prompt for a standard taxon (Zea mays)
    and a colonial one (Trametes versicolor), so a reader can audit that the human raters and the
    gate judge the same construct, and says the quotes "cannot drift from the code". Nothing
    checked that; this does, so an edit to the prompt or to either quote fails here."""
    doc = Path(__file__).resolve().parent.parent / "docs" / "paper" / "cprime-rater-instructions.md"
    quoted = [
        line.removeprefix("> ")
        for line in doc.read_text(encoding="utf-8").splitlines()
        if line.startswith("> This is a contact sheet")
    ]
    assert quoted == [
        semantic._build_messages(_PNG, "Zea mays")[0]["content"][0]["text"],
        semantic._build_messages(_PNG, "Trametes versicolor")[0]["content"][0]["text"],
    ]
