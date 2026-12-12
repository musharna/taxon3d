"""`completeness.score_outputs`, pinned to exact values (nightly mutation survivors, #195).

test_completeness_batch.py checks the scored count and one row's category and score, and that a
raising output is counted and named. Nothing checked the whole summary, the skip for a taxon with
no inventory, that a repeated output is scored once, what each failure records, which sheet is
asked for, or the judge model and scorer version stored on the row. Each skipped or failing item
is placed BEFORE a good one, so a skip that stopped the loop would fail the test.

A private in-memory database per test; the judge is a stand-in client that returns a canned
checklist, so there is no network and no render.
"""

from __future__ import annotations

import base64
import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.completeness import score_outputs
from app.judge import JUDGE_MODEL
from app.models import Base, Category, Completeness, Generator, ModelOutput, Task

PINE = "Pinus sylvestris"  # required: vegetative_axis, foliage; optional: reproductive_cone

_ALL = {
    "organs_present": [
        {"key": "vegetative_axis", "status": "present"},
        {"key": "foliage", "status": "present"},
        {"key": "reproductive_cone", "status": "absent"},
    ],
    "note": "a whole pine",
}
_HALF = {
    "organs_present": [
        {"key": "vegetative_axis", "status": "present"},
        {"key": "foliage", "status": "absent"},
    ],
    "note": "bare stem",
}


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = Session(engine)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _outputs(db, n) -> list[int]:
    cat = Category(slug="c", name="C")
    gen = Generator(slug="g", name="G", paradigm="")
    db.add_all([cat, gen])
    db.flush()
    task = Task(category_id=cat.id, title="t", prompt="p")
    db.add(task)
    db.flush()
    ids = []
    for i in range(n):
        o = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"{i}.glb")
        db.add(o)
        db.flush()
        ids.append(o.id)
    db.commit()
    return ids


class _Block:
    type = "tool_use"
    name = "record_completeness"

    def __init__(self, inp):
        self.input = inp


class _Resp:
    def __init__(self, inp):
        self.content = [_Block(inp)]


class _Client:
    """Answers each call with the checklist keyed by the sheet bytes it was sent."""

    def __init__(self, by_sheet):
        self.by_sheet = by_sheet
        self.sheets = []
        self.messages = self

    def create(self, **kw):
        data = kw["messages"][0]["content"][1]["source"]["data"]
        self.sheets.append(data)
        return _Resp(self.by_sheet[base64.b64decode(data)])


def _row(db, oid):
    r = db.query(Completeness).filter_by(output_id=oid).one()
    return (r.category, r.score, json.loads(r.checklist_json), r.judge_model, r.scorer_version)


def test_a_batch_skips_dedupes_records_failures_and_scores_the_rest(db):
    a, b, c, d = _outputs(db, 4)
    asked = []

    def sheet_for(oid):
        asked.append(oid)
        if oid == b:
            raise RuntimeError("render failed")
        return f"sheet-{oid}".encode()

    client = _Client(
        {
            f"sheet-{c}".encode(): {"organs_present": "not a list", "note": ""},
            f"sheet-{a}".encode(): _ALL,
            f"sheet-{d}".encode(): _HALF,
        }
    )
    work = [
        {"output_id": a, "taxon": PINE},
        {"output_id": a, "taxon": PINE},  # repeated: scored once
        {"output_id": 777, "taxon": "Testus nullus"},  # no inventory: skipped
        {"output_id": b, "taxon": PINE},  # sheet raises
        {"output_id": 778, "taxon": "Testus alter"},  # a second skip: the count adds up
        {"output_id": c, "taxon": PINE},  # judge reply malformed
        {"output_id": d, "taxon": PINE},
    ]
    summary = score_outputs(db, work, client=client, sheet_for=sheet_for, scorer_version="sv-3")
    db.commit()
    assert summary == {
        "scored": 2,
        "skipped_no_inventory": 2,
        "errors": 2,
        "failures": [
            {"output_id": b, "error": "RuntimeError('render failed')"},
            {
                "output_id": c,
                "error": "ValueError(\"record_completeness: 'organs_present' is str, not an "
                'array")',
            },
        ],
    }
    assert asked == [a, b, c, d]
    assert _row(db, a) == ("complete", 1.0, _ALL, JUDGE_MODEL, "sv-3")
    assert _row(db, d) == ("isolated-organ", 0.5, _HALF, JUDGE_MODEL, "sv-3")
    assert {r.output_id for r in db.query(Completeness).all()} == {a, d}


def test_a_skipped_output_seen_again_is_not_rescored(db):
    """The dedupe keys on output id before the inventory check, so an id first met under an
    uncovered taxon is not scored when it comes round again under a covered one."""
    (a,) = _outputs(db, 1)
    client = _Client({b"s": _ALL})
    summary = score_outputs(
        db,
        [{"output_id": a, "taxon": "Testus nullus"}, {"output_id": a, "taxon": PINE}],
        client=client,
        sheet_for=lambda oid: b"s",
        scorer_version="v",
    )
    assert summary == {"scored": 0, "skipped_no_inventory": 1, "errors": 0, "failures": []}
    assert client.sheets == []


def test_an_empty_batch_is_all_zero(db):
    assert score_outputs(db, [], client=None, sheet_for=None, scorer_version="v") == {
        "scored": 0,
        "skipped_no_inventory": 0,
        "errors": 0,
        "failures": [],
    }


def test_a_clean_batch_has_no_failures_and_writes_every_row(db):
    a, b = _outputs(db, 2)
    client = _Client({b"s": _ALL})
    summary = score_outputs(
        db,
        [{"output_id": a, "taxon": PINE}, {"output_id": b, "taxon": PINE}],
        client=client,
        sheet_for=lambda oid: b"s",
        scorer_version="v1",
    )
    db.commit()
    assert summary == {"scored": 2, "skipped_no_inventory": 0, "errors": 0, "failures": []}
    assert _row(db, a) == ("complete", 1.0, _ALL, JUDGE_MODEL, "v1")
    assert _row(db, b) == ("complete", 1.0, _ALL, JUDGE_MODEL, "v1")
