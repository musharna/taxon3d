"""Regression tests from the 2026-12-15 correctness review of `app/semantic.py`.

Two defects, each beside the valid path it must leave alone:

* A database connection lost part-way through `evaluate_outputs` was recorded as one more
  per-output error, so every output left in the chunk still paid for a headless render and a VLM
  call before failing on the dead session, and the caller's commit then raised anyway.
* A `verdict` that is a JSON array or object passed `_parse` and crashed `verdict_from_code` with
  a bare `TypeError: unhashable type`, which names neither the tool nor the field, where every
  other malformed tool call is a ValueError naming both (app/tool_payload.py).

No network, render or GPU: the judge is a stand-in, the sheets are bytes.
"""

from __future__ import annotations

import base64
from types import SimpleNamespace as NS

import pytest
from sqlalchemy.exc import DBAPIError

from app.database import SessionLocal, init_db
from app.models import Admissibility
from app.semantic import VERSION, _parse, evaluate_outputs, score_semantic, verdict_from_code
from tests.factories import delete_outputs, make_outputs


def setup_module(_m):
    init_db()


def _resp(payload) -> NS:
    return NS(content=[NS(type="tool_use", name="record_admissibility", input=payload)])


class _Client:
    """`client.messages.create` stand-in answering every request with `payload` and counting the
    paid calls it received, by the sheet bytes each one carried."""

    def __init__(self, payload):
        self._payload = payload
        self.sheets: list[bytes] = []
        self.messages = self

    def create(self, **kw):
        self.sheets.append(base64.b64decode(kw["messages"][0]["content"][1]["source"]["data"]))
        return _resp(self._payload)


def _verdicts(db, oids):
    db.expire_all()
    return {
        r.output_id: (r.admit, r.reason, r.version)
        for r in db.query(Admissibility).filter(
            Admissibility.output_id.in_(oids), Admissibility.predicate == "semantic"
        )
    }


# ------------------------------------------------------------------ a lost database session


def _drop_connection(db) -> None:
    """What the database going away looks like to the session: the DBAPI connection under its
    transaction is closed, and the next statement on it fails as a disconnect."""
    db.connection().connection.dbapi_connection.close()


def test_a_lost_database_stops_the_batch_before_paying_for_the_rest():
    """Regression: the server drops the link while output 2's sheet renders. Output 2's write is
    the first to see it; outputs 3 and 4 must not be rendered or judged, because nothing they
    cost could be written. The old loop rendered and judged all four, returned a summary that
    counted output 1 as scored, and left the caller's commit to raise."""
    with SessionLocal() as db:
        oids = [o.id for o in make_outputs(db, 4)]
        db.commit()
        rendered: list[int] = []

        def sheet_for(oid: int) -> bytes:
            rendered.append(oid)
            if oid == oids[1]:
                _drop_connection(db)
            return f"sheet-{oid}".encode()

        client = _Client({"verdict": "ok", "note": "whole"})
        with pytest.raises(DBAPIError) as info:
            evaluate_outputs(
                db,
                [{"output_id": o, "taxon": None} for o in oids],
                client=client,
                sheet_for=sheet_for,
                emit_flags=True,
            )
        assert rendered == oids[:2]
        assert client.sheets == [f"sheet-{o}".encode() for o in oids[:2]]
        assert info.value.connection_invalidated is True
        notes = "\n".join(getattr(info.value, "__notes__", []))
        assert f"output {oids[1]}" in notes and "2 output(s) left unscored" in notes

        # The session is the caller's to recover: one rollback and the same session writes again.
        db.rollback()
        summary = evaluate_outputs(
            db,
            [{"output_id": o, "taxon": None} for o in oids[1:]],
            client=client,
            sheet_for=lambda oid: f"sheet-{oid}".encode(),
            emit_flags=False,
        )
        db.commit()
        assert summary == {"scored": 3, "errors": 0, "flagged": 0, "failures": []}
        assert {o: v for o, v in _verdicts(db, oids).items() if o != oids[0]} == {
            o: (True, "", VERSION) for o in oids[1:]
        }


def test_a_lost_database_found_at_the_last_output_still_raises():
    """The lost session is a batch failure wherever it shows up, the last output included: the
    caller must not get a summary that reads as a finished batch."""
    with SessionLocal() as db:
        first, last = (o.id for o in make_outputs(db, 2))
        db.commit()

        def sheet_for(oid: int) -> bytes:
            if oid == last:
                _drop_connection(db)
            return b"sheet"

        with pytest.raises(DBAPIError) as info:
            evaluate_outputs(
                db,
                [{"output_id": first}, {"output_id": last}],
                client=_Client({"verdict": "ok", "note": ""}),
                sheet_for=sheet_for,
                emit_flags=False,
            )
        assert "0 output(s) left unscored" in "\n".join(info.value.__notes__)
        db.rollback()


def test_a_write_that_fails_for_one_output_still_leaves_the_batch_running():
    """Positive control: an output deleted after the work list was built fails its own foreign
    key on a live connection. That stays one output's error; the rest are judged and written."""
    with SessionLocal() as db:
        before, gone, after = (o.id for o in make_outputs(db, 3))
        delete_outputs(db, [gone])
        db.commit()
        client = _Client({"verdict": "multiple", "note": "two"})
        summary = evaluate_outputs(
            db,
            [{"output_id": o} for o in (before, gone, after)],
            client=client,
            sheet_for=lambda oid: f"sheet-{oid}".encode(),
            emit_flags=False,
        )
        db.commit()
        assert len(client.sheets) == 3
        assert (summary["scored"], summary["errors"]) == (2, 1)
        assert [f["output_id"] for f in summary["failures"]] == [gone]
        assert _verdicts(db, [before, gone, after]) == {
            before: (False, "multiple", VERSION),
            after: (False, "multiple", VERSION),
        }


def test_an_error_before_any_write_on_a_live_session_is_one_output_error():
    """Positive control: a render that fails, on a session that never wrote, is that output's
    error only, and the batch goes on."""
    with SessionLocal() as db:
        bad, good = (o.id for o in make_outputs(db, 2))
        db.commit()

        def sheet_for(oid: int) -> bytes:
            if oid == bad:
                raise RuntimeError("render failed (exit 1)")
            return b"sheet"

        summary = evaluate_outputs(
            db,
            [{"output_id": bad}, {"output_id": good}],
            client=_Client({"verdict": "ok", "note": ""}),
            sheet_for=sheet_for,
            emit_flags=False,
        )
        db.commit()
        assert summary == {
            "scored": 1,
            "errors": 1,
            "flagged": 0,
            "failures": [{"output_id": bad, "error": "RuntimeError('render failed (exit 1)')"}],
        }


# ------------------------------------------------------------------ a non-string verdict


@pytest.mark.parametrize("verdict", [["multiple"], {"code": "multiple"}, []])
def test_an_array_or_object_verdict_is_a_valueerror_naming_the_tool(verdict):
    """Regression: `_parse` handed the value on, and `verdict_from_code` crashed testing it
    against a set (`TypeError: unhashable type`)."""
    with pytest.raises(ValueError, match=r"record_admissibility: 'verdict' is (list|dict)"):
        _parse(_resp({"verdict": verdict, "note": "n"}))


def test_an_array_verdict_is_recorded_as_that_outputs_error_naming_the_tool():
    """The batch path: the bad call is its own output's error, named, and the next output is
    scored."""
    with SessionLocal() as db:
        bad, good = (o.id for o in make_outputs(db, 2))
        db.commit()

        class _Two(_Client):
            def create(self, **kw):
                super().create(**kw)
                png = self.sheets[-1]
                return _resp({"verdict": ["sub_part"] if png == b"bad" else "sub_part"})

        summary = evaluate_outputs(
            db,
            [{"output_id": bad}, {"output_id": good}],
            client=_Two(None),
            sheet_for=lambda oid: b"bad" if oid == bad else b"good",
            emit_flags=False,
        )
        db.commit()
        assert (summary["scored"], summary["errors"]) == (1, 1)
        assert summary["failures"] == [
            {
                "output_id": bad,
                "error": "ValueError(\"record_admissibility: 'verdict' is list, not a string\")",
            }
        ]
        assert _verdicts(db, [bad, good]) == {good: (False, "sub_part", VERSION)}


@pytest.mark.parametrize(
    "payload,expected",
    [
        ({"verdict": "multiple", "note": "two"}, {"verdict": "multiple", "note": "two"}),
        ({"verdict": "ok"}, {"verdict": "ok", "note": ""}),
        # Scalars that are not a code stay as they were: admitted, precision-first (see #353's
        # "Needs owner decision"); only the values that crashed, and a missing verdict, changed.
        ({"verdict": 3}, {"verdict": 3, "note": ""}),
        ({"verdict": True}, {"verdict": True, "note": ""}),
    ],
)
def test_a_string_or_scalar_verdict_still_parses_as_before(payload, expected):
    """Positive control: every verdict the old parser read without crashing reads the same."""
    assert _parse(_resp(payload)) == expected
    assert verdict_from_code(expected["verdict"]).admit is (expected["verdict"] != "multiple")


@pytest.mark.parametrize("payload", [{}, None, {"verdict": None}, {"note": "cut off"}])
def test_a_call_without_a_verdict_is_a_valueerror_naming_the_field(payload):
    """Regression: `_parse` defaulted an absent or null verdict to "uncertain", which admits, so
    an empty or truncated call was stored as evaluated-and-admitted and never scored again."""
    with pytest.raises(ValueError, match=r"^record_admissibility: 'verdict' is missing$"):
        _parse(_resp(payload))


def test_a_call_without_a_verdict_is_that_outputs_error_and_writes_no_verdict():
    """The batch path: the empty call is its own output's error, no admitting verdict is stored
    for it (so the next run asks again), and the next output is scored."""
    with SessionLocal() as db:
        bad, good = (o.id for o in make_outputs(db, 2))
        db.commit()

        class _Two(_Client):
            def create(self, **kw):
                super().create(**kw)
                return _resp({} if self.sheets[-1] == b"bad" else {"verdict": "ok"})

        summary = evaluate_outputs(
            db,
            [{"output_id": bad}, {"output_id": good}],
            client=_Two(None),
            sheet_for=lambda oid: b"bad" if oid == bad else b"good",
            emit_flags=False,
        )
        db.commit()
        assert (summary["scored"], summary["errors"]) == (1, 1)
        assert summary["failures"] == [
            {
                "output_id": bad,
                "error": "ValueError(\"record_admissibility: 'verdict' is missing\")",
            }
        ]
        assert _verdicts(db, [bad, good]) == {good: (True, "", VERSION)}


def test_score_semantic_hands_a_string_verdict_through():
    client = _Client({"verdict": "not_the_organism", "note": "a blob"})
    assert score_semantic(client, b"png", taxon="Rosa") == {
        "verdict": "not_the_organism",
        "note": "a blob",
    }
    assert client.sheets == [b"png"]


def test_a_session_awaiting_rollback_stops_the_batch_at_its_first_output():
    """Regression: a caller whose own flush failed hands over a session that can write nothing
    until it rolls back. The old loop judged every output in the batch and failed each one on
    `PendingRollbackError`; now the first output's failure stops it."""
    from sqlalchemy.exc import IntegrityError, PendingRollbackError

    with SessionLocal() as db:
        oids = [o.id for o in make_outputs(db, 3)]
        db.commit()
        db.add(Admissibility(output_id=oids[0], predicate="semantic", version="x"))
        db.add(Admissibility(output_id=oids[0], predicate="semantic", version="y"))
        with pytest.raises(IntegrityError):
            db.flush()  # the unique (output_id, predicate) pair: the caller's own failed write
        client = _Client({"verdict": "ok", "note": ""})
        with pytest.raises(PendingRollbackError) as info:
            evaluate_outputs(
                db,
                [{"output_id": o} for o in oids],
                client=client,
                sheet_for=lambda oid: f"sheet-{oid}".encode(),
                emit_flags=False,
            )
        assert client.sheets == [f"sheet-{oids[0]}".encode()]
        assert f"lost at output {oids[0]}; stopped with 2 output(s)" in info.value.__notes__[0]
        db.rollback()
