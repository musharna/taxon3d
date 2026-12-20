"""scope.parse_scope refuses an `is_plant` that is not a JSON boolean.

The record_scope call is forced, not validated: the API makes the schema likely, not certain
(see app/tool_payload.py). parse_scope read `is_plant` with bool(), so the string "false" came
back True (a junk model stored as a plant, so its traits were scored) and a null came back
False (a plant stored as junk, so every trait on it was dropped). scope_judge.run_batch then
persisted that reading and skips the output on every later run, so it was never asked again.
Each refusal below sits beside the reply that still parses, and the run_batch test puts the
bad reply in a batch between two good ones."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app import scope
from app.database import SessionLocal, init_db
from app.models import ModelScope
from scripts import scope_judge
from tests.factories import make_outputs


def _resp(payload):
    return NS(content=[NS(type="tool_use", name="record_scope", input=payload)])


def _reply(**fields):
    base = {"is_plant": True, "visible_parts": ["fruit"], "rationale": "one tomato"}
    return _resp({**base, **fields})


@pytest.mark.parametrize(
    "value, type_name",
    [
        ("false", "str"),
        ("true", "str"),
        ("no", "str"),
        ("", "str"),
        (None, "NoneType"),
        (0, "int"),
        (1, "int"),
        (0.0, "float"),
        ([], "list"),
        ({}, "dict"),
    ],
)
def test_a_non_boolean_is_plant_is_refused_by_name(value, type_name):
    with pytest.raises(ValueError) as exc:
        scope.parse_scope(_reply(is_plant=value))
    assert str(exc.value) == f"record_scope: 'is_plant' is {type_name}, not a boolean"


@pytest.mark.parametrize("value", [True, False])
def test_a_boolean_is_plant_is_kept_as_given(value):
    out = scope.parse_scope(_reply(is_plant=value))
    assert out == {"is_plant": value, "visible_parts": ["fruit"], "rationale": "one tomato"}


def test_an_omitted_is_plant_still_reads_as_a_plant():
    # pinned by tests/test_scope_parse_scope_exact.py; this fix leaves it alone
    out = scope.parse_scope(_resp({"visible_parts": ["fruit"], "rationale": "r"}))
    assert out == {"is_plant": True, "visible_parts": ["fruit"], "rationale": "r"}


# ------------------------------------------------------------------ through run_batch

_OIDS: list[int] = []


def setup_module(_m):
    init_db()
    with SessionLocal() as db:
        _OIDS[:] = [o.id for o in make_outputs(db, 3)]


def test_a_string_is_plant_fails_its_own_output_and_the_rest_are_written():
    good_plant = {"is_plant": True, "visible_parts": ["foliage"], "rationale": "a shrub"}
    good_junk = {"is_plant": False, "visible_parts": [], "rationale": "a blob"}
    replies = {
        _OIDS[0]: good_plant,
        _OIDS[1]: {**good_junk, "is_plant": "false"},
        _OIDS[2]: good_junk,
    }

    def classify_fn(species, prompt, b64):
        return scope.parse_scope(_resp(replies[species]))

    work = [{"output_id": oid, "species": oid, "prompt": "p"} for oid in _OIDS]
    with SessionLocal() as db:
        db.query(ModelScope).filter(ModelScope.output_id.in_(_OIDS)).delete(False)
        db.commit()
        res = scope_judge.run_batch(
            db,
            classify_fn=classify_fn,
            sheet_b64=lambda oid: "ZmFrZQ==",
            work=work,
            judge_model="scope-types-test",
        )
        rows = {
            s.output_id: s.is_plant
            for s in db.query(ModelScope).filter(ModelScope.output_id.in_(_OIDS)).all()
        }
    assert res == {"written": 2, "skipped": 0, "errors": 1}
    # the bad reply is stored as nothing, so the next run asks about that output again
    assert rows == {_OIDS[0]: True, _OIDS[2]: False}


# ------------------------------------------------------------------ rationale


@pytest.mark.parametrize(
    "value, type_name",
    [(["a", "b"], "list"), ({"why": "x"}, "dict"), (True, "bool"), (3, "int"), (0.5, "float")],
)
def test_a_non_string_rationale_is_refused_by_name(value, type_name):
    """Regression: parse_scope returned the rationale as sent, and ModelScope's insert failed on
    it with a driver binding error that named no tool or field."""
    with pytest.raises(ValueError) as exc:
        scope.parse_scope(_reply(rationale=value))
    assert str(exc.value) == f"record_scope: 'rationale' is {type_name}, not a string"


@pytest.mark.parametrize("payload", [{"rationale": None}, {}])
def test_a_null_or_omitted_rationale_is_none_given(payload):
    base = {"is_plant": True, "visible_parts": ["fruit"]}
    out = scope.parse_scope(_resp({**base, **payload}))
    assert out == {"is_plant": True, "visible_parts": ["fruit"], "rationale": ""}


def test_a_list_rationale_fails_its_own_output_and_the_rest_are_written():
    good = {"is_plant": True, "visible_parts": ["foliage"], "rationale": "a shrub"}
    replies = {
        _OIDS[0]: good,
        _OIDS[1]: {**good, "rationale": ["a", "b"]},
        _OIDS[2]: {**good, "rationale": "another shrub"},
    }

    def classify_fn(species, prompt, b64):
        return scope.parse_scope(_resp(replies[species]))

    work = [{"output_id": oid, "species": oid, "prompt": "p"} for oid in _OIDS]
    with SessionLocal() as db:
        db.query(ModelScope).filter(ModelScope.output_id.in_(_OIDS)).delete(False)
        db.commit()
        res = scope_judge.run_batch(
            db,
            classify_fn=classify_fn,
            sheet_b64=lambda oid: "ZmFrZQ==",
            work=work,
            judge_model="scope-types-test",
        )
        rows = {
            s.output_id: s.rationale
            for s in db.query(ModelScope).filter(ModelScope.output_id.in_(_OIDS)).all()
        }
    assert res == {"written": 2, "skipped": 0, "errors": 1}
    assert rows == {_OIDS[0]: "a shrub", _OIDS[2]: "another shrub"}
