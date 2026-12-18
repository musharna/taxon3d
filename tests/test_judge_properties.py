"""Hypothesis properties of app.judge: what each function promises for any input, not one example.

tests/test_property_fuzz.py already asks that parse_verdict answer or raise ValueError; it never
read the answer, so a `(winner, None)` passed it. Here the answer is checked too: a verdict is a
winner from the vote vocabulary and a string rationale, or a ValueError. The judge client is an
in-process stand-in (no network, no key); every test is derandomized and writes no example
database.
"""

from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace as NS

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import judge

FAST = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_ids = st.integers(min_value=-(2**63), max_value=2**63)
_json_leaf = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=False),
    st.text(max_size=20),
)
_json = st.recursive(
    _json_leaf,
    lambda kids: st.one_of(
        st.lists(kids, max_size=3), st.dictionaries(st.text(max_size=8), kids, max_size=3)
    ),
    max_leaves=8,
)
_winners = st.sampled_from(sorted(judge._VALID))


def _block(tool_input, *, type_="tool_use", name="record_verdict"):
    return NS(type=type_, name=name, input=tool_input)


# --- swap_group_id ---------------------------------------------------------------------------


@FAST
@given(_ids, _ids, _ids, _ids, st.text())
def test_swap_group_id_is_one_id_for_both_orders_and_is_16_hex(task, x, y, crit, condition):
    g = judge.swap_group_id(task, x, y, crit, condition)
    assert g == judge.swap_group_id(task, y, x, crit, condition)
    assert re.fullmatch(r"[0-9a-f]{16}", g)
    lo, hi = sorted((x, y))
    key = f"{task}:{lo}:{hi}:{crit}:{condition}".encode()
    assert g == hashlib.sha1(key, usedforsecurity=False).hexdigest()[:16]


@FAST
@given(_ids, _ids, _ids, _ids, st.text(), st.text())
def test_swap_group_id_keeps_conditions_apart(task, x, y, crit, c1, c2):
    # The id keys a logical comparison under ONE view condition; two conditions never share it
    # (a 64-bit collision between two short keys is not a case a test can meet).
    if c1 != c2:
        assert judge.swap_group_id(task, x, y, crit, c1) != judge.swap_group_id(
            task, x, y, crit, c2
        )


# --- build_messages --------------------------------------------------------------------------


_texts = st.text(max_size=40)


@FAST
@given(_texts, _texts, _texts, _texts, _texts, _texts)
def test_build_messages_is_one_user_turn_with_a_then_b_images(sp, pr, cn, cd, a64, b64):
    msgs = judge.build_messages(sp, pr, cn, cd, a64, b64)
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    parts = msgs[0]["content"]
    assert [p["type"] for p in parts] == ["text", "text", "image", "text", "image"]
    assert [parts[1]["text"], parts[3]["text"]] == ["Model A:", "Model B:"]
    assert parts[2] == judge._img(a64) and parts[4] == judge._img(b64)
    rubric = parts[0]["text"]
    assert f"3D models of: {sp}.\n" in rubric
    assert f"Generation task: {pr}\n\n" in rubric
    assert f"Criterion — {cn}: {cd}\n\n" in rubric


# --- parse_verdict ---------------------------------------------------------------------------


@FAST
@given(_winners, st.one_of(st.none(), st.text()))
def test_a_well_formed_verdict_parses_to_its_winner_and_a_string_rationale(winner, rationale):
    tool_input = {"winner": winner}
    if rationale is not None:
        tool_input["rationale"] = rationale
    for given_input in (tool_input, {**tool_input, "rationale": rationale}):
        assert judge.parse_verdict(NS(content=[_block(given_input)])) == (winner, rationale or "")


@FAST
@given(_json)
def test_any_tool_input_is_a_verdict_of_the_vocabulary_or_a_valueerror(tool_input):
    try:
        winner, rationale = judge.parse_verdict(NS(content=[_block(tool_input)]))
    except ValueError:
        return
    assert winner in judge._VALID and isinstance(winner, str)
    assert isinstance(rationale, str)


@FAST
@given(_json.filter(lambda w: not (isinstance(w, str) and w in judge._VALID)))
def test_a_winner_outside_the_vocabulary_is_refused(winner):
    with pytest.raises(ValueError, match=r"^invalid winner: "):
        judge.parse_verdict(NS(content=[_block({"winner": winner, "rationale": "r"})]))


@FAST
@given(_winners, _json.filter(lambda r: r is not None and not isinstance(r, str)))
def test_a_rationale_that_is_not_a_string_is_refused(winner, rationale):
    with pytest.raises(ValueError, match=r"^record_verdict: rationale is \w+, not a string$"):
        judge.parse_verdict(NS(content=[_block({"winner": winner, "rationale": rationale})]))


_other_blocks = st.lists(
    st.one_of(
        st.builds(lambda i: _block(i, type_="text"), _json),
        st.builds(lambda i: _block(i, name="other_tool"), _json),
        st.just(NS(type="text", text="thinking")),
    ),
    max_size=4,
)


@FAST
@given(_other_blocks, _winners, st.text(max_size=20), _other_blocks, _json)
def test_the_first_record_verdict_block_is_the_verdict(before, winner, why, after, later):
    resp = NS(
        content=[*before, _block({"winner": winner, "rationale": why}), *after, _block(later)]
    )
    assert judge.parse_verdict(resp) == (winner, why)


@FAST
@given(_other_blocks)
def test_a_response_without_a_record_verdict_block_is_refused(blocks):
    with pytest.raises(ValueError, match=r"^no record_verdict tool_use block in response$"):
        judge.parse_verdict(NS(content=blocks))


# --- judge_pair ------------------------------------------------------------------------------


@FAST
@given(_texts, _texts, _texts, _texts, _texts, _texts, _winners, st.text(max_size=20))
def test_judge_pair_sends_build_messages_and_returns_the_parsed_verdict(
    sp, pr, cn, cd, a64, b64, winner, why
):
    calls = []

    def create(**kw):
        calls.append(kw)
        return NS(content=[_block({"winner": winner, "rationale": why})])

    out = judge.judge_pair(
        NS(messages=NS(create=create)),
        species=sp,
        prompt=pr,
        criterion_name=cn,
        criterion_desc=cd,
        sheet_a_b64=a64,
        sheet_b_b64=b64,
    )
    assert out == (winner, why)
    assert len(calls) == 1
    assert calls[0]["messages"] == judge.build_messages(sp, pr, cn, cd, a64, b64)
    assert calls[0]["tools"] == [judge.VERDICT_TOOL]
    assert calls[0]["tool_choice"] == {"type": "tool", "name": "record_verdict"}


def test_the_verdict_tool_enum_is_the_parser_vocabulary():
    # The schema the model is forced to fill and the set the parser accepts are one list.
    enum = judge.VERDICT_TOOL["input_schema"]["properties"]["winner"]["enum"]
    assert set(enum) == judge._VALID and len(enum) == len(judge._VALID)
