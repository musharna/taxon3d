"""Hypothesis properties of scripts/score_structure_batch.run_batch against a reference model.

Each example builds a private in-memory database with a random mix of outputs (non-procedural,
procedural with a declared record, procedural with no record, procedural with a corrupt
meta_json), some already carrying an OrganMetric row, and a fake scorer whose answer per call is
drawn too (scored, no reference, raises, returns None, returns a card with neither fidelity nor
note). The tally, the number of scorer calls and the committed rows must match what the module's
docstring promises, computed independently below. No scorer, network or GPU is reached.
"""

from __future__ import annotations

import argparse
import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session

from app.models import Base, Category, Generator, ModelOutput, OrganMetric, Task

from scripts.score_structure_batch import _non_negative_int, run_batch

SETTINGS = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

KINDS = ("api", "maize", "uncovered", "corrupt")
OUTCOMES = ("scored", "no_ref", "raise", "none", "bad")
SOURCE = {
    "api": ("api:hunyuan", json.dumps({"variant": "maize"})),
    "maize": ("procedural:agrigen", json.dumps({"variant": "maize"})),
    "uncovered": ("procedural:agrigen", json.dumps({"variant": "no-such-variant"})),
    "corrupt": ("procedural:agrigen", "{not json"),
}
PRE = {"status": "scored", "botanical_fidelity": 0.125, "note": "pre-existing"}

output_spec = st.tuples(st.sampled_from(KINDS), st.booleans(), st.sampled_from(OUTCOMES))


def _db():
    engine = create_engine("sqlite://")

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    return engine


def _seed(engine, specs):
    with Session(engine) as db:
        cat = Category(slug="ssbp", name="Plants")
        db.add(cat)
        db.flush()
        task = Task(category_id=cat.id, title="ssbp", prompt="p")
        gen = Generator(slug="ssbp", name="P")
        db.add_all([task, gen])
        db.flush()
        ids = []
        for i, (kind, pre, _outcome) in enumerate(specs):
            source, meta = SOURCE[kind]
            o = ModelOutput(
                task_id=task.id,
                generator_id=gen.id,
                asset_path=f"ssbp/{i}.glb",
                source=source,
                meta_json=meta,
            )
            db.add(o)
            db.flush()
            if pre:
                db.add(OrganMetric(output_id=o.id, **PRE))
            ids.append(o.id)
        db.commit()
    return ids


def _card(outcome):
    if outcome == "scored":
        return {"species": "zea_mays", "botanical_fidelity": 0.5, "n_attributes": 1}
    if outcome == "no_ref":
        return {"species": "zea_mays", "botanical_fidelity": None, "note": "no reference"}
    if outcome == "raise":
        raise RuntimeError("scorer down")
    if outcome == "none":
        return None
    return {"species": "zea_mays"}  # neither fidelity nor note → error


STATUS = {"scored": "scored", "no_ref": "no_reference"}


def _model(specs, ids, *, only_missing, max_calls):
    """The documented behaviour, written out: (tally, outcomes the scorer is asked for in
    order, {output_id: status} for every row the run writes)."""
    tally = {"scored": 0, "no_reference": 0, "errors": 0, "skipped": 0, "skipped_existing": 0}
    asked, written = [], {}
    for oid, (kind, pre, outcome) in zip(ids, specs, strict=True):
        if only_missing and pre:
            tally["skipped_existing"] += 1
            continue
        if max_calls is not None and len(asked) >= max_calls:
            break
        if kind in ("api", "uncovered"):
            tally["skipped"] += 1
        elif kind == "corrupt":
            tally["errors"] += 1
            written[oid] = "error"
        else:
            asked.append(outcome)
            status = STATUS.get(outcome, "error")
            tally["errors" if status == "error" else status] += 1
            written[oid] = status
    return tally, asked, written


def _run(engine, specs, ids, *, only_missing, max_calls):
    plan = _model(specs, ids, only_missing=only_missing, max_calls=max_calls)[1]
    asked = []

    def scorer(_record):
        outcome = plan[len(asked)]
        asked.append(outcome)
        return _card(outcome)

    with Session(engine) as db:
        tally = run_batch(db, scorer=scorer, only_missing=only_missing, max_calls=max_calls)
    return tally, asked


def _rows(engine):
    with Session(engine) as db:
        return {
            m.output_id: (m.status, m.botanical_fidelity, m.note)
            for m in db.execute(select(OrganMetric)).scalars()
        }


@SETTINGS
@given(
    specs=st.lists(output_spec, max_size=8),
    only_missing=st.booleans(),
    max_calls=st.one_of(st.none(), st.integers(min_value=0, max_value=9)),
)
def test_tally_calls_and_rows_match_the_documented_model(specs, only_missing, max_calls):
    engine = _db()
    try:
        ids = _seed(engine, specs)
        before = _rows(engine)
        want_tally, want_asked, written = _model(
            specs, ids, only_missing=only_missing, max_calls=max_calls
        )
        tally, asked = _run(engine, specs, ids, only_missing=only_missing, max_calls=max_calls)

        assert tally == want_tally
        assert asked == want_asked
        if max_calls is not None:
            assert len(asked) <= max_calls
        if max_calls is None:
            assert sum(tally.values()) == len(specs)  # every output classified exactly once

        after = _rows(engine)
        assert {oid: row[0] for oid, row in after.items() if oid in written} == written
        for oid, row in before.items():  # a row the run did not write is untouched
            if oid not in written:
                assert after[oid] == row
        assert set(after) == set(before) | set(written)
    finally:
        engine.dispose()


@SETTINGS
@given(specs=st.lists(output_spec, max_size=8), chunk=st.integers(min_value=1, max_value=3))
def test_chunked_only_missing_runs_reach_the_same_end_state_as_one_run(specs, chunk):
    """--only-missing --max K, repeated until a run makes no scorer call, asks the scorer about
    each scoreable output exactly once, and the next run asks about none."""
    engine = _db()
    try:
        ids = _seed(engine, specs)
        current, total = list(specs), []
        for _ in range(len(specs) + 2):
            _t, _a, written = _model(current, ids, only_missing=True, max_calls=chunk)
            _tally, asked = _run(engine, current, ids, only_missing=True, max_calls=chunk)
            total += asked
            # a row written this run is a pre-existing row for the next one
            current = [(k, pre or oid in written, o) for oid, (k, pre, o) in zip(ids, current)]
            if not asked:
                break
        want = [o for (k, pre, o) in specs if k == "maize" and not pre]
        assert total == want

        _tally, asked = _run(engine, current, ids, only_missing=True, max_calls=None)
        assert asked == []
    finally:
        engine.dispose()


@SETTINGS
@given(n=st.integers(min_value=-(10**12), max_value=10**12))
def test_max_parser_accepts_exactly_the_non_negative_integers(n):
    if n >= 0:
        assert _non_negative_int(str(n)) == n
    else:
        with pytest.raises(argparse.ArgumentTypeError):
            _non_negative_int(str(n))


@pytest.mark.parametrize("raw", ["", "1.5", "abc", "٣x", "1e3"])
def test_max_parser_rejects_non_integers(raw):
    with pytest.raises(argparse.ArgumentTypeError):
        _non_negative_int(raw)
