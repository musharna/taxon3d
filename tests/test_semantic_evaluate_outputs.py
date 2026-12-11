"""Exact-value tests for `semantic.evaluate_outputs`, the loop that scores each output's contact
sheet with the semantic judge, writes its verdict and, in advisory mode, its review-queue flag.

The nightly (#195) left 31 of its 83 mutants alive: the tests read one row's `admit` and
`reason`, a flag count and two of the four summary numbers, so the taxon and note it forwards,
the duplicate skip, every counter past 1 and the whole `failures` list could change unseen.
Each test here compares everything the function hands back or leaves behind: the summary dict
whole, each verdict row whole, each flag whole, and the exact request each output's judge call
received. The VLM is a stand-in; no network call is made.
"""

from __future__ import annotations

import base64
import json

from app import config
from app.database import SessionLocal, init_db
from app.flags import record_flag
from app.models import Admissibility, ModelOutput, OutputFlag
from app.semantic import SEMANTIC_TOOL, VERSION, _build_messages, evaluate_outputs
from tests.factories import make_outputs


def setup_module(_m):
    init_db()


def _sheet(oid: int) -> bytes:
    return f"sheet-of-{oid}".encode()


class _ScriptedClient:
    """`client.messages.create` stand-in. Answers each request from `script`, keyed by the sheet
    bytes inside it, and keeps every request it received, in order. A script value that is an
    exception is raised; `None` answers with no tool_use block at all."""

    def __init__(self, script: dict[bytes, object]):
        self._script = script
        self.requests: list[dict] = []
        self.messages = self

    def create(self, **kw):
        self.requests.append(kw)
        png = base64.b64decode(kw["messages"][0]["content"][1]["source"]["data"])
        answer = self._script[png]
        if isinstance(answer, BaseException):
            raise answer

        class _Block:
            type = "tool_use"
            name = "record_admissibility"
            input = answer

        class _Text:
            type = "text"
            text = "no tool call"

        class _Resp:
            content = [_Text()] if answer is None else [_Block()]

        return _Resp()


def _request(oid: int, taxon: str | None) -> dict:
    """The whole request the judge must receive for output `oid` framed with `taxon`."""
    return {
        "model": "claude-sonnet-4-6",
        "max_tokens": 300,
        "tools": [SEMANTIC_TOOL],
        "tool_choice": {"type": "tool", "name": "record_admissibility"},
        "messages": _build_messages(_sheet(oid), taxon),
    }


def _rows(db, oids: list[int]) -> dict[int, tuple]:
    """Every semantic verdict row of `oids` as (admit, reason, detail, version)."""
    db.expire_all()
    return {
        r.output_id: (r.admit, r.reason, json.loads(r.detail_json), r.version)
        for r in db.query(Admissibility).filter(
            Admissibility.output_id.in_(oids), Admissibility.predicate == "semantic"
        )
    }


def _flags(db, oids: list[int]) -> dict[int, list[tuple[str, str]]]:
    """Every flag of `oids` as (session_id, reason), oldest first."""
    db.expire_all()
    out: dict[int, list[tuple[str, str]]] = {oid: [] for oid in oids}
    for f in (
        db.query(OutputFlag).filter(OutputFlag.output_id.in_(oids)).order_by(OutputFlag.id).all()
    ):
        out[f.output_id].append((f.session_id, f.reason))
    return out


def _sheet_log(log: list[int]):
    def sheet_for(oid: int) -> bytes:
        log.append(oid)
        return _sheet(oid)

    return sheet_for


def test_each_output_is_scored_once_in_order_with_its_own_sheet_taxon_and_note():
    """A repeat of an output is skipped, and only the repeat: the output after it is still
    scored. Each judge call carries that output's sheet and its row's taxon (a row with no
    `taxon` key frames the prompt as None), and each verdict row keeps the code and the note."""
    with SessionLocal() as db:
        a, b, c = (o.id for o in make_outputs(db, 3))
        client = _ScriptedClient(
            {
                _sheet(a): {"verdict": "ok", "note": "one whole tomato plant"},
                _sheet(b): {"verdict": "uncertain", "note": "too dark to tell"},
                _sheet(c): {"verdict": "wrong_species", "note": "looks like a potato"},
            }
        )
        sheets: list[int] = []
        work = [
            {"output_id": a, "taxon": "Solanum lycopersicum"},
            {"output_id": b},
            {"output_id": a, "taxon": "Solanum lycopersicum"},
            {"output_id": c, "taxon": None},
        ]
        summary = evaluate_outputs(
            db, work, client=client, sheet_for=_sheet_log(sheets), emit_flags=True
        )
        db.commit()

        assert summary == {"scored": 3, "errors": 0, "flagged": 0, "failures": []}
        assert sheets == [a, b, c]
        assert client.requests == [
            _request(a, "Solanum lycopersicum"),
            _request(b, None),
            _request(c, None),
        ]
        # The taxon reaches the text the judge reads, not only the call's arguments.
        assert (
            ", intended to be Solanum lycopersicum,"
            in (client.requests[0]["messages"][0]["content"][0]["text"])
        )
        # An unmapped code admits (precision-first), and keeps the code it was given.
        assert _rows(db, [a, b, c]) == {
            a: (True, "", {"code": "ok", "note": "one whole tomato plant"}, VERSION),
            b: (True, "", {"code": "uncertain", "note": "too dark to tell"}, VERSION),
            c: (True, "", {"code": "wrong_species", "note": "looks like a potato"}, VERSION),
        }
        assert _flags(db, [a, b, c]) == {a: [], b: [], c: []}


def test_a_call_with_no_note_is_stored_with_an_empty_note():
    """`note` is required by the tool's schema; a call that leaves it out is stored with "",
    beside one that carries it."""
    with SessionLocal() as db:
        a, b = (o.id for o in make_outputs(db, 2))
        client = _ScriptedClient(
            {_sheet(a): {"verdict": "sub_part"}, _sheet(b): {"verdict": "ok", "note": "fine"}}
        )
        summary = evaluate_outputs(
            db,
            [{"output_id": a, "taxon": None}, {"output_id": b, "taxon": None}],
            client=client,
            sheet_for=_sheet,
            emit_flags=False,
        )
        db.commit()
        assert summary == {"scored": 2, "errors": 0, "flagged": 0, "failures": []}
        assert _rows(db, [a, b]) == {
            a: (False, "sub_part", {"code": "sub_part", "note": ""}, VERSION),
            b: (True, "", {"code": "ok", "note": "fine"}, VERSION),
        }


def test_with_emit_flags_each_reject_gets_one_advisory_flag_that_never_hides():
    """Every reject code is flagged under the semantic session with its code as the reason;
    admitted outputs are not. The output that a viewer has already flagged once reaches the
    site's hide threshold with the second flag, and is still not hidden: the advisory flag
    surfaces to the review queue and never removes an output from the pool."""
    with SessionLocal() as db:
        multiple, sub_part, ok, junk, unsure = (o.id for o in make_outputs(db, 5))
        record_flag(db, multiple, "a-viewer", "looks like two plants", 10**9)
        db.commit()
        client = _ScriptedClient(
            {
                _sheet(multiple): {"verdict": "multiple", "note": "two plants"},
                _sheet(sub_part): {"verdict": "sub_part", "note": "a leaf"},
                _sheet(ok): {"verdict": "ok", "note": ""},
                _sheet(junk): {"verdict": "not_the_organism", "note": "a teapot"},
                _sheet(unsure): {"verdict": "uncertain", "note": "?"},
            }
        )
        oids = [multiple, sub_part, ok, junk, unsure]
        summary = evaluate_outputs(
            db,
            [{"output_id": o, "taxon": None} for o in oids],
            client=client,
            sheet_for=_sheet,
            emit_flags=True,
        )
        db.commit()

        assert summary == {"scored": 5, "errors": 0, "flagged": 3, "failures": []}
        assert _flags(db, oids) == {
            multiple: [("a-viewer", "looks like two plants"), ("semantic-v2", "multiple")],
            sub_part: [("semantic-v2", "sub_part")],
            ok: [],
            junk: [("semantic-v2", "not_the_organism")],
            unsure: [],
        }
        assert {o: db.get(ModelOutput, o).hidden_at for o in oids} == {o: None for o in oids}
        assert _rows(db, oids) == {
            multiple: (False, "multiple", {"code": "multiple", "note": "two plants"}, VERSION),
            sub_part: (False, "sub_part", {"code": "sub_part", "note": "a leaf"}, VERSION),
            ok: (True, "", {"code": "ok", "note": ""}, VERSION),
            junk: (
                False,
                "not_the_organism",
                {"code": "not_the_organism", "note": "a teapot"},
                VERSION,
            ),
            unsure: (True, "", {"code": "uncertain", "note": "?"}, VERSION),
        }

        # Control: the same two flags under the site's own threshold do hide an output, so the
        # hidden_at check above can tell a non-hiding flag from a hiding one.
        (control,) = (o.id for o in make_outputs(db, 1))
        record_flag(db, control, "a-viewer", "x", 10**9)
        hidden, count = record_flag(db, control, "another", "x", config.FLAG_HIDE_THRESHOLD)
        assert (hidden, count) == (True, 2)


def test_without_emit_flags_rejects_are_recorded_and_not_flagged():
    with SessionLocal() as db:
        bad, good = (o.id for o in make_outputs(db, 2))
        client = _ScriptedClient(
            {
                _sheet(bad): {"verdict": "multiple", "note": "a cluster of three"},
                _sheet(good): {"verdict": "ok", "note": "whole"},
            }
        )
        summary = evaluate_outputs(
            db,
            [{"output_id": bad, "taxon": None}, {"output_id": good, "taxon": None}],
            client=client,
            sheet_for=_sheet,
            emit_flags=False,
        )
        db.commit()
        assert summary == {"scored": 2, "errors": 0, "flagged": 0, "failures": []}
        assert _rows(db, [bad, good]) == {
            bad: (False, "multiple", {"code": "multiple", "note": "a cluster of three"}, VERSION),
            good: (True, "", {"code": "ok", "note": "whole"}, VERSION),
        }
        assert _flags(db, [bad, good]) == {bad: [], good: []}


def test_a_failed_sheet_or_judge_call_is_listed_and_the_batch_goes_on():
    """A sheet that cannot be rendered, a judge call that raises and a reply with no tool call
    are each one listed failure, in work order, with the exception's repr; none writes a row or
    a flag, and the outputs between and after them are scored and flagged as usual."""
    with SessionLocal() as db:
        no_sheet, flagged, judge_down, no_tool, good, no_sheet_2 = (
            o.id for o in make_outputs(db, 6)
        )

        def sheet_for(oid: int) -> bytes:
            if oid in (no_sheet, no_sheet_2):
                raise RuntimeError(f"render failed for {oid}")
            return _sheet(oid)

        client = _ScriptedClient(
            {
                _sheet(flagged): {"verdict": "sub_part", "note": "a root"},
                _sheet(judge_down): TimeoutError("judge timed out"),
                _sheet(no_tool): None,
                _sheet(good): {"verdict": "ok", "note": "whole"},
            }
        )
        oids = [no_sheet, flagged, judge_down, no_tool, good, no_sheet_2]
        summary = evaluate_outputs(
            db,
            [{"output_id": o, "taxon": None} for o in oids],
            client=client,
            sheet_for=sheet_for,
            emit_flags=True,
        )
        db.commit()

        assert summary == {
            "scored": 2,
            "errors": 4,
            "flagged": 1,
            "failures": [
                {"output_id": no_sheet, "error": f"RuntimeError('render failed for {no_sheet}')"},
                {"output_id": judge_down, "error": "TimeoutError('judge timed out')"},
                {
                    "output_id": no_tool,
                    "error": "ValueError('no record_admissibility tool_use block in response')",
                },
                {
                    "output_id": no_sheet_2,
                    "error": f"RuntimeError('render failed for {no_sheet_2}')",
                },
            ],
        }
        assert client.requests == [
            _request(flagged, None),
            _request(judge_down, None),
            _request(no_tool, None),
            _request(good, None),
        ]
        assert _rows(db, oids) == {
            flagged: (False, "sub_part", {"code": "sub_part", "note": "a root"}, VERSION),
            good: (True, "", {"code": "ok", "note": "whole"}, VERSION),
        }
        assert _flags(db, oids) == {
            no_sheet: [],
            flagged: [("semantic-v2", "sub_part")],
            judge_down: [],
            no_tool: [],
            good: [],
            no_sheet_2: [],
        }


def test_an_empty_work_list_scores_nothing():
    with SessionLocal() as db:
        client = _ScriptedClient({})
        summary = evaluate_outputs(db, [], client=client, sheet_for=_sheet, emit_flags=True)
        assert summary == {"scored": 0, "errors": 0, "flagged": 0, "failures": []}
        assert client.requests == []
