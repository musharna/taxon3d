# tests/test_scope_judge_properties.py
"""Invariants of scripts/scope_judge.py, checked with Hypothesis, plus its CLI wiring.

run_batch's documented contract: no paid classify call for an output already scoped for this
judge_model, one ModelScope row per (output, judge_model), a cap that bounds rows written, a
bad output counted as an error without stopping the batch, and counts that add up. A fake
session stands in for the DB so Hypothesis can run hundreds of batches in about a second; the
real-DB paths are covered in tests/test_scope_judge.py and tests/test_scope_judge_sheet.py.

main() is driven in-process with the Anthropic client and the Playwright capture factory
replaced: no network, no browser, no API spend. Every Hypothesis test is derandomized and
writes no example database, as in tests/test_property_fuzz.py."""

from __future__ import annotations

import io
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

from app import judge, scope
from app.database import SessionLocal, init_db
from app.models import ModelScope, TraitRubric
from scripts import scope_judge
from tests.factories import make_outputs

_SETTINGS = settings(
    derandomize=True,
    database=None,
    max_examples=300,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


class FakeSession:
    """The four Session calls run_batch makes, with commit/rollback semantics: added rows are
    visible to a later existing_scoped only once committed; a rollback discards them."""

    def __init__(self, rows=()):
        self.rows = list(rows)
        self.pending: list = []
        self.commits = 0
        self.rollbacks = 0

    def execute(self, _stmt):
        rows = list(self.rows)
        return NS(scalars=lambda: iter(rows))

    def add(self, obj):
        self.pending.append(obj)

    def commit(self):
        self.rows.extend(self.pending)
        self.pending = []
        self.commits += 1

    def rollback(self):
        self.pending = []
        self.rollbacks += 1


_parts = st.lists(st.sampled_from(scope.SCOPE_PARTS), unique=True)
_models = st.sampled_from(["judge-a", "judge-b"])


@st.composite
def _batches(draw):
    oids = st.integers(min_value=1, max_value=12)
    work_oids = draw(st.lists(oids, max_size=20))
    existing = draw(st.lists(st.tuples(oids, _models), unique=True, max_size=10))
    return {
        "work": [{"output_id": o, "species": "Sp", "prompt": f"p{o}"} for o in work_oids],
        "existing": existing,
        "judge_model": draw(_models),
        "sheet_fail": draw(st.sets(oids, max_size=4)),
        "classify_fail": draw(st.sets(oids, max_size=4)),
        "max_outputs": draw(st.none() | st.integers(min_value=-2, max_value=20)),
        "is_plant": draw(st.booleans()),
        "parts": draw(_parts),
    }


def _run(b):
    db = FakeSession(
        ModelScope(output_id=o, judge_model=m, is_plant=True, parts_json="[]", rationale="")
        for o, m in b["existing"]
    )
    calls: list[int] = []
    stored_before_call: list[bool] = []

    def stored(oid):
        return any(r.output_id == oid and r.judge_model == b["judge_model"] for r in db.rows)

    def sheet_b64(oid):
        if oid in b["sheet_fail"]:
            raise RuntimeError("render failed")
        return f"sheet-{oid}"

    def classify_fn(species, prompt, b64):
        oid = int(b64.removeprefix("sheet-"))
        assert prompt == f"p{oid}" and species == "Sp"
        calls.append(oid)
        stored_before_call.append(stored(oid))
        if oid in b["classify_fail"]:
            raise ValueError("no record_scope tool_use block in response")
        return {"is_plant": b["is_plant"], "visible_parts": b["parts"], "rationale": "r"}

    res = scope_judge.run_batch(
        db,
        classify_fn=classify_fn,
        sheet_b64=sheet_b64,
        work=b["work"],
        judge_model=b["judge_model"],
        max_outputs=b["max_outputs"],
    )
    return db, res, calls, stored_before_call


@_SETTINGS
@given(_batches())
def test_run_batch_never_respends_and_never_duplicates_a_row(b):
    db, res, calls, stored_before_call = _run(b)
    # the paid call is never made for an output already scoped under this judge_model
    assert not any(stored_before_call)
    new = db.rows[len(b["existing"]) :]
    # one row per (output, judge_model): nothing that would trip uq_model_scope
    keys = [(r.output_id, r.judge_model) for r in db.rows]
    assert len(keys) == len(set(keys))
    assert all(r.judge_model == b["judge_model"] for r in new)
    assert res["written"] == len(new)
    # no half-written row survives a failure
    assert db.pending == []
    assert all(r.output_id not in b["classify_fail"] | b["sheet_fail"] for r in new)


@_SETTINGS
@given(_batches())
def test_run_batch_counts_add_up_and_the_cap_bounds_writes(b):
    db, res, calls, _ = _run(b)
    assert all(v >= 0 for v in res.values())
    cap = b["max_outputs"]
    if cap is None:
        # every work item is accounted for exactly once
        assert res["written"] + res["skipped"] + res["errors"] == len(b["work"])
    else:
        assert res["written"] <= max(cap, 0)
        assert res["written"] + res["skipped"] + res["errors"] <= len(b["work"])
    # an error is exactly one rolled-back item; a write is exactly one commit
    assert db.rollbacks == res["errors"]
    assert db.commits == res["written"]
    # classify was called for every write, and for every classify failure that was reached
    assert len(calls) == res["written"] + sum(1 for c in calls if c in b["classify_fail"])


@_SETTINGS
@given(_batches())
def test_run_batch_stores_what_the_classifier_said(b):
    db, res, _, _ = _run(b)
    for r in db.rows[len(b["existing"]) :]:
        assert r.is_plant is b["is_plant"]
        assert json.loads(r.parts_json) == b["parts"]
        assert r.rationale == "r"


@_SETTINGS
@given(_batches())
def test_run_batch_is_resumable(b):
    # a second run over the same session writes nothing it already wrote, and calls classify
    # only for outputs that failed the first time
    b = {**b, "max_outputs": None}
    db, first, _, _ = _run(b)
    calls: list[int] = []

    def classify_fn(species, prompt, b64):
        calls.append(int(b64.removeprefix("sheet-")))
        return {"is_plant": True, "visible_parts": [], "rationale": ""}

    second = scope_judge.run_batch(
        db,
        classify_fn=classify_fn,
        sheet_b64=lambda oid: f"sheet-{oid}",
        work=b["work"],
        judge_model=b["judge_model"],
    )
    failed = b["sheet_fail"] | b["classify_fail"]
    assert set(calls) <= failed
    assert second["written"] == len(set(calls))
    keys = [(r.output_id, r.judge_model) for r in db.rows]
    assert len(keys) == len(set(keys))


@_SETTINGS
@given(st.lists(st.tuples(st.integers(1, 8), _models), max_size=15), _models)
def test_existing_scoped_is_exactly_the_rows_for_that_judge(rows, model):
    db = FakeSession(NS(output_id=o, judge_model=m) for o, m in rows)
    assert scope_judge.existing_scoped(db, model) == {o for o, m in rows if m == model}


@_SETTINGS
@given(
    st.lists(
        st.tuples(st.integers(1, 6), st.text(max_size=8), st.text(max_size=8)),
        max_size=15,
    )
)
def test_enumerate_outputs_dedupes_keeping_first_occurrence(rows):
    work = [{"output_id": o, "species": s, "prompt": p, "traits": [1]} for o, s, p in rows]
    import scripts.trait_judge as tj

    orig = tj.enumerate_work
    tj.enumerate_work = lambda db, task_ids: list(work)
    try:
        got = scope_judge.enumerate_outputs(None, [1])
    finally:
        tj.enumerate_work = orig
    first: dict[int, dict] = {}
    for w in work:
        first.setdefault(w["output_id"], w)
    assert [g["output_id"] for g in got] == list(first)
    for g in got:
        f = first[g["output_id"]]
        assert g == {"output_id": f["output_id"], "species": f["species"], "prompt": f["prompt"]}


# --------------------------------------------------------------------------- #
# Real DB: enumerate_outputs over trait_judge's work list, and main()          #
# --------------------------------------------------------------------------- #


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (20, 120, 40)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def task_with_rubric():
    init_db()
    with SessionLocal() as db:
        outs = make_outputs(db, 2)
        tid = outs[0].task_id
        rubric = TraitRubric(
            taxon="Solanum lycopersicum",
            task_id=tid,
            traits_json=json.dumps([{"key": "habit", "trait_class": "habit"}]),
        )
        db.add(rubric)
        db.commit()
        oids = [o.id for o in outs]
        rid = rubric.id
    yield tid, oids
    with SessionLocal() as db:
        db.query(ModelScope).filter(ModelScope.output_id.in_(oids)).delete(False)
        db.query(TraitRubric).filter(TraitRubric.id == rid).delete(False)
        db.commit()


def test_enumerate_outputs_on_a_real_task_dedupes_repeated_task_ids(task_with_rubric):
    tid, oids = task_with_rubric
    with SessionLocal() as db:
        got = scope_judge.enumerate_outputs(db, [tid, tid])
    assert [g["output_id"] for g in got] == oids
    assert {g["species"] for g in got} == {"Solanum lycopersicum"}
    assert {g["prompt"] for g in got} == {"p"}


def _argv(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["scope_judge.py", *args])


def test_main_dry_run_counts_and_makes_no_calls(task_with_rubric, monkeypatch, capsys):
    tid, oids = task_with_rubric
    with SessionLocal() as db:
        db.add(ModelScope(output_id=oids[0], judge_model=scope_judge.JUDGE_MODEL))
        db.commit()

    def boom(*a, **k):
        raise AssertionError("dry run must not build an API client or a browser")

    monkeypatch.setattr("app.llm.anthropic_client", boom)
    monkeypatch.setattr("scripts.judge_capture.browser_capture_multi_factory", boom)
    _argv(monkeypatch, "--dry-run", "--tasks", f" {tid}, ,")
    assert scope_judge.main() == 0
    out = capsys.readouterr().out
    assert "scope-judge: 2 outputs; 1 need a call (≈ API calls); 1 already scoped" in out


def test_main_default_tasks_are_every_rubric_task(task_with_rubric, monkeypatch, capsys):
    tid, _ = task_with_rubric
    seen_task_ids: list = []

    def fake_enumerate(db, task_ids):
        seen_task_ids.extend(task_ids)
        return []

    monkeypatch.setattr(scope_judge, "enumerate_outputs", fake_enumerate)
    with SessionLocal() as db:
        db.add(TraitRubric(taxon="orphan", task_id=None, traits_json="[]"))
        db.commit()
    _argv(monkeypatch, "--dry-run")
    try:
        assert scope_judge.main() == 0
    finally:
        with SessionLocal() as db:
            db.query(TraitRubric).filter(TraitRubric.taxon == "orphan").delete(False)
            db.commit()
    assert tid in seen_task_ids and None not in seen_task_ids


def _tool_response(is_plant, parts, rationale):
    block = NS(
        type="tool_use",
        name="record_scope",
        input={"is_plant": is_plant, "visible_parts": parts, "rationale": rationale},
    )
    return NS(content=[block])


def test_main_classifies_and_persists_through_mocked_client_and_browser(
    task_with_rubric, monkeypatch, capsys
):
    tid, oids = task_with_rubric
    requests: list[dict] = []

    class Messages:
        def create(self, **kw):
            requests.append(kw)
            return _tool_response(True, ["fruit", "not-a-part", "fruit"], "one fruit")

    monkeypatch.setattr("app.llm.anthropic_client", lambda: NS(messages=Messages()))
    monkeypatch.setattr(
        "scripts.judge_capture.browser_capture_multi_factory",
        lambda: lambda glb_abs, azimuths, elev: [_png() for _ in azimuths],
    )
    _argv(monkeypatch, "--tasks", str(tid), "--max", "1")
    assert scope_judge.main() == 0
    assert "{'written': 1, 'skipped': 0, 'errors': 0}" in capsys.readouterr().out
    assert len(requests) == 1
    assert requests[0]["model"] == judge.JUDGE_MODEL
    assert requests[0]["tool_choice"] == {"type": "tool", "name": "record_scope"}
    with SessionLocal() as db:
        rows = db.query(ModelScope).filter(ModelScope.output_id.in_(oids)).all()
    assert [(r.output_id, r.judge_model) for r in rows] == [(oids[0], judge.JUDGE_MODEL)]
    assert json.loads(rows[0].parts_json) == ["fruit"] and rows[0].rationale == "one fruit"


def test_running_the_file_as_a_script_exits_with_mains_status(monkeypatch, capsys):
    _argv(monkeypatch, "--dry-run", "--tasks", "987654321")
    path = Path(scope_judge.__file__)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(path), run_name="__main__")
    assert exc.value.code == 0
    assert "scope-judge: 0 outputs; 0 need a call" in capsys.readouterr().out
