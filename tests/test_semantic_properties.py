"""Property and table-driven tests for the invariants `app/semantic.py` documents.

* `verdict_from_code`: admit iff the code is not a reject code, precision-first, for ANY code.
* `_parse` → `verdict_from_code`: whatever JSON a forced tool call carries, the pipeline either
  answers with a Verdict or raises ValueError (the contract app/tool_payload.py sets).
* `_build_messages`: one user turn, the instruction then the sheet, the sheet byte-exact, the
  taxon framing iff a taxon, the colonial clause iff a colonial taxon.
* `evaluate_outputs`: each distinct output is judged once in first-seen order; scored + errors is
  the distinct count; failures list exactly the erroring outputs in order; flagged counts the
  rejects only when flags are on; every scored output gets exactly its mapped verdict written.
* the work list, the applicability set and the gate's two sets agree on one eligibility rule.

Hypothesis runs derandomized with no example database, so every run is the same run. Nothing
here makes a network call, a render or a subprocess.
"""

from __future__ import annotations

import base64
import contextlib
import json
from types import SimpleNamespace as NS
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import flags, structural
from app.admissibility import Verdict
from app.database import SessionLocal, init_db
from app.models import Admissibility, GoldPair
from app.semantic import (
    ADVISORY_NO_HIDE_THRESHOLD,
    COLONIAL_TAXA,
    REJECT_CODES,
    SEMANTIC_FLAG_SESSION,
    SEMANTIC_TOOL,
    VERSION,
    SemanticPredicate,
    _build_messages,
    _parse,
    applicable_output_ids,
    enumerate_semantic_work,
    evaluate_outputs,
    verdict_from_code,
)
from tests.factories import make_outputs

PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

CODES = SEMANTIC_TOOL["input_schema"]["properties"]["verdict"]["enum"]
_code = st.one_of(st.sampled_from(CODES + ["wrong_species", "MULTIPLE", ""]), st.text(max_size=12))

_leaf = st.one_of(
    st.none(), st.booleans(), st.integers(-3, 70), st.floats(allow_nan=False), st.text(max_size=8)
)
_json = st.recursive(
    _leaf,
    lambda inner: st.one_of(
        st.lists(inner, max_size=3),
        st.dictionaries(
            st.one_of(st.sampled_from(["verdict", "note"]), st.text(max_size=4)), inner
        ),
    ),
    max_leaves=10,
)


def setup_module(_m):
    init_db()


def _resp(payload) -> NS:
    return NS(content=[NS(type="tool_use", name="record_admissibility", input=payload)])


# ------------------------------------------------------------------ verdict mapping


@PROPS
@given(_code, st.one_of(st.none(), st.text(max_size=20)))
def test_a_code_is_admitted_exactly_when_it_is_not_a_reject_code(code, note):
    v = verdict_from_code(code, note)
    assert v == Verdict(
        code not in REJECT_CODES, "" if v.admit else code, {"code": code, "note": note}
    )


def test_the_reject_codes_are_tool_enum_values_and_ok_uncertain_are_not():
    assert REJECT_CODES < set(CODES)
    assert {"ok", "uncertain"} == set(CODES) - REJECT_CODES


@PROPS
@given(_json)
def test_any_tool_input_parses_to_a_verdict_or_raises_valueerror(payload):
    try:
        parsed = _parse(_resp(payload))
    except ValueError:
        return
    assert set(parsed) == {"verdict", "note"}
    v = verdict_from_code(parsed["verdict"], parsed["note"])
    assert isinstance(v, Verdict)
    assert v.admit is (parsed["verdict"] not in REJECT_CODES)


@PROPS
@given(
    st.lists(
        st.one_of(
            st.builds(NS, type=st.just("text"), text=st.text(max_size=4)),
            st.builds(
                NS,
                type=st.just("tool_use"),
                name=st.sampled_from(["record_admissibility", "record_completeness"]),
                input=_json,
            ),
        ),
        max_size=3,
    )
)
def test_only_a_record_admissibility_block_is_read(content):
    """The first block of the forced tool is the answer; any other tool's block is ignored, and a
    response without one, or whose call carries no verdict, is a ValueError."""
    ours = [b for b in content if b.type == "tool_use" and b.name == "record_admissibility"]
    try:
        parsed = _parse(NS(content=content))
    except ValueError:
        if ours and isinstance(ours[0].input, dict):
            verdict = ours[0].input.get("verdict")
            assert verdict is None or isinstance(verdict, (list, dict))
        return
    assert ours
    assert parsed["verdict"] == ours[0].input["verdict"]


# ------------------------------------------------------------------ the request


@PROPS
@given(
    st.one_of(st.none(), st.text(max_size=40), st.sampled_from(sorted(COLONIAL_TAXA))), st.binary()
)
def test_the_request_is_one_user_turn_with_the_framing_and_the_exact_sheet(taxon, png):
    (msg,) = _build_messages(png, taxon)
    assert msg["role"] == "user"
    text, image = msg["content"]
    assert text["type"] == "text" and image["type"] == "image"
    assert image["source"]["media_type"] == "image/png"
    assert base64.b64decode(image["source"]["data"], validate=True) == png
    assert (f", intended to be {taxon}," in text["text"]) is bool(taxon)
    assert ("is a SINGLE valid subject" in text["text"]) is (taxon in COLONIAL_TAXA)
    for code in REJECT_CODES:
        assert f"`{code}`" in text["text"]


# ------------------------------------------------------------------ the batch loop

_ANSWER = st.one_of(st.sampled_from(CODES), st.just("render-fails"), st.just("judge-fails"))


class _FakeDB:
    """Just what evaluate_outputs asks of a live session; the writes are recorded by the patched
    upsert_verdict and record_flag below."""

    def begin_nested(self):
        return contextlib.nullcontext()

    def connection(self):
        return NS(invalidated=False)


@PROPS
@given(
    st.lists(st.integers(1, 8), max_size=14),
    st.dictionaries(st.integers(1, 8), _ANSWER, min_size=8, max_size=8),
    st.booleans(),
    st.one_of(st.none(), st.sampled_from(["Rosa", "Trametes versicolor"])),
)
def test_the_batch_summary_and_writes_follow_the_answers(oids, answers, emit_flags, taxon):
    judged: list[int] = []
    upserts: list[tuple] = []
    flagged: list[tuple] = []

    def sheet_for(oid):
        if answers[oid] == "render-fails":
            raise RuntimeError(f"render failed for {oid}")
        return str(oid).encode()

    class Client:
        messages = NS()

    def create(**kw):
        oid = int(base64.b64decode(kw["messages"][0]["content"][1]["source"]["data"]))
        judged.append(oid)
        assert kw["messages"] == _build_messages(str(oid).encode(), taxon)
        if answers[oid] == "judge-fails":
            raise TimeoutError("judge timed out")
        return _resp({"verdict": answers[oid], "note": f"n{oid}"})

    Client.messages.create = create
    with (
        mock.patch.object(structural, "upsert_verdict", lambda *a: upserts.append(a[1:])),
        mock.patch.object(flags, "record_flag", lambda *a: flagged.append(a[1:])),
    ):
        summary = evaluate_outputs(
            _FakeDB(),
            [{"output_id": o, "taxon": taxon} for o in oids],
            client=Client(),
            sheet_for=sheet_for,
            emit_flags=emit_flags,
        )

    distinct = list(dict.fromkeys(oids))
    failing = [o for o in distinct if answers[o] in ("render-fails", "judge-fails")]
    ok = [o for o in distinct if o not in failing]
    rejects = [o for o in ok if answers[o] in REJECT_CODES]

    assert judged == [o for o in distinct if answers[o] != "render-fails"]
    assert summary["scored"] + summary["errors"] == len(distinct)
    assert summary["scored"] == len(ok)
    assert [f["output_id"] for f in summary["failures"]] == failing
    assert summary["flagged"] == (len(rejects) if emit_flags else 0)
    assert upserts == [(o, "semantic", verdict_from_code(answers[o], f"n{o}"), VERSION) for o in ok]
    assert flagged == (
        [(o, SEMANTIC_FLAG_SESSION, answers[o], ADVISORY_NO_HIDE_THRESHOLD) for o in rejects]
        if emit_flags
        else []
    )


def test_a_generator_of_work_is_read_like_a_list():
    """`work` is iterated once up front, so a generator behaves exactly like the list it yields."""
    answers = {1: "ok", 2: "multiple"}

    class Client:
        messages = NS(
            create=lambda **kw: _resp(
                {
                    "verdict": answers[
                        int(base64.b64decode(kw["messages"][0]["content"][1]["source"]["data"]))
                    ]
                }
            )
        )

    with (
        mock.patch.object(structural, "upsert_verdict", lambda *a: None),
        mock.patch.object(flags, "record_flag", lambda *a: None),
    ):
        summary = evaluate_outputs(
            _FakeDB(),
            ({"output_id": o} for o in (1, 2, 1)),
            client=Client(),
            sheet_for=lambda oid: str(oid).encode(),
            emit_flags=True,
        )
    assert summary == {"scored": 2, "errors": 0, "flagged": 1, "failures": []}


# ------------------------------------------------------------------ one eligibility rule

_KINDS = [
    # kind, is_gold, source, meta_json, existing (admit, version) or None, in_work, applicable,
    # unevaluated, rejected
    ("plain", False, "bio3d-arena", "", None, True, True, True, False),
    ("reference_scan", False, "crops3d", "", None, False, False, False, False),
    ("untextured", False, "bio3d-arena", '{"untextured": true}', None, False, False, False, False),
    ("unreadable_meta", False, "bio3d-arena", "{not json", None, False, False, False, False),
    ("textured_meta", False, "bio3d-arena", '{"untextured": false}', None, True, True, True, False),
    ("gold_decoy", True, "bio3d-arena", "", None, False, False, False, False),
    ("gold_good", True, "bio3d-arena", "", None, True, False, False, False),
    ("current_reject", False, "bio3d-arena", "", (False, VERSION), False, True, False, True),
    ("current_admit", False, "bio3d-arena", "", (True, VERSION), False, True, False, False),
    ("old_version_reject", False, "bio3d-arena", "", (False, "semantic-v1"), True, True, False, True),
    ("seed_fixture", False, "bio3d-arena", "", (True, "seed-fixture"), True, True, False, False),
]  # fmt: skip


@pytest.fixture(scope="module")
def corpus():
    with SessionLocal() as db:
        outs = make_outputs(db, len(_KINDS) + 1)
        by_kind: dict[str, int] = {}
        for out, (kind, is_gold, source, meta, existing, *_rest) in zip(outs, _KINDS):
            out.is_gold, out.source, out.meta_json = is_gold, source, meta
            by_kind[kind] = out.id
            if existing is not None:
                admit, version = existing
                db.add(
                    Admissibility(
                        output_id=out.id,
                        predicate="semantic",
                        admit=admit,
                        reason="" if admit else "multiple",
                        version=version,
                    )
                )
        pair_partner = outs[-1]  # a second gold output so the decoy has a good member of its own
        pair_partner.is_gold = True
        db.add(
            GoldPair(
                task_id=outs[0].task_id,
                good_output_id=by_kind["gold_good"],
                bad_output_id=by_kind["gold_decoy"],
            )
        )
        db.commit()
        slug = db.get(type(outs[0]), outs[0].id).generator.slug
        yield by_kind, slug, outs[-1].id


@pytest.mark.parametrize("kind", [k[0] for k in _KINDS])
def test_each_kind_of_output_is_placed_by_the_one_eligibility_rule(corpus, kind):
    by_kind, slug, _ = corpus
    row = next(k for k in _KINDS if k[0] == kind)
    in_work, applicable, unevaluated, rejected = row[5:]
    oid = by_kind[kind]
    with SessionLocal() as db:
        work = {w["output_id"] for w in enumerate_semantic_work(db)}
        scoped = {w["output_id"] for w in enumerate_semantic_work(db, generators=[slug])}
        pred = SemanticPredicate()
        assert (oid in work, oid in scoped) == (in_work, in_work)
        assert (oid in applicable_output_ids(db)) is applicable
        assert (oid in pred.unevaluated_output_ids(db)) is unevaluated
        assert (oid in pred.rejected_output_ids(db)) is rejected


def test_the_work_list_is_unique_and_carries_no_taxon_without_a_rubric(corpus):
    by_kind, slug, partner = corpus
    with SessionLocal() as db:
        work = enumerate_semantic_work(db, generators=[slug])
        assert enumerate_semantic_work(db, generators=[]) == []
        assert enumerate_semantic_work(db, generators=[f"{slug}-typo"]) == []
    ids = [w["output_id"] for w in work]
    assert len(ids) == len(set(ids))
    assert partner not in ids  # a gold output in no pair as its good member is never queued
    assert all(w == {"output_id": w["output_id"], "taxon": None} for w in work)
    assert json.dumps(work)  # plain data: the script slices and prints it
