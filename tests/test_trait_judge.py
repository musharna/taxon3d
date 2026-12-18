from __future__ import annotations

import json
import sys
from pathlib import Path

import scripts.trait_judge as tj

from app.database import SessionLocal, init_db
from app.models import Category, Generator, ModelOutput, Task, TraitRubric, TraitVerdict
from tests.factories import cascade_delete


def setup_module(_m):
    init_db()


def _seed(db):
    db.query(TraitVerdict).filter(TraitVerdict.judge_model == "stub").delete(False)
    cascade_delete(db, ModelOutput, ModelOutput.asset_path.like("tj/%"))
    db.query(TraitRubric).filter_by(taxon="TJ").delete(False)
    db.query(Task).filter_by(title="tj-task").delete(False)
    cascade_delete(db, Generator, Generator.slug.like("tj-%"))
    db.query(Category).filter_by(slug="tj-cat").delete(False)
    db.commit()
    cat = Category(slug="tj-cat", name="C")
    db.add(cat)
    db.flush()
    task = Task(category_id=cat.id, title="tj-task", prompt="p")
    db.add(task)
    db.flush()
    db.add(
        TraitRubric(
            taxon="TJ",
            task_id=task.id,
            traits_json=json.dumps([{"key": "habit", "trait_class": "habit", "expected": "herb"}]),
        )
    )
    g = Generator(slug="tj-g", name="G")
    db.add(g)
    db.flush()
    o = ModelOutput(
        task_id=task.id,
        generator_id=g.id,
        asset_path="tj/a.glb",
        asset_format="glb",
        source="api:fal:trellis",
    )
    db.add(o)
    db.flush()
    db.commit()
    return task, o


def test_run_batch_writes_verdicts_and_is_resumable():
    import scripts.trait_judge as tj

    with SessionLocal() as db:
        task, o = _seed(db)
        work = tj.enumerate_work(db, [task.id])
        assert len(work) == 1

        calls = {"check": 0, "sheet": 0}

        def check_fn(species, prompt, sheet_b64, traits):
            calls["check"] += 1
            return [
                {
                    "trait_key": "habit",
                    "trait_class": "habit",
                    "verdict": "present_correct",
                    "rationale": "ok",
                }
            ]

        def sheet_b64(oid):
            calls["sheet"] += 1
            return "x"

        res = tj.run_batch(
            db, check_fn=check_fn, sheet_b64=sheet_b64, work=work, judge_model="stub"
        )
        assert res["written"] == 1
        assert calls["check"] == 1
        assert db.query(TraitVerdict).filter_by(output_id=o.id, judge_model="stub").count() == 1
        # resumable AND no re-spend: a full re-run must skip the paid check_fn/sheet entirely
        res2 = tj.run_batch(
            db, check_fn=check_fn, sheet_b64=sheet_b64, work=work, judge_model="stub"
        )
        assert res2["written"] == 0 and res2["skipped"] >= 1
        assert calls["check"] == 1  # NOT called again — spend avoided, not just dedup at write
        assert calls["sheet"] == 1


# ---------------------------------------------------------------------------------------------
# Regression tests from the 2026-12-15 correctness review of scripts/trait_judge.py. Every
# test below was seen failing on the unfixed module; each has a positive control beside it.
# Nothing here renders, opens a browser or calls the API: sheet_b64, check_fn, the renderer
# and the Anthropic client are all stubs.
# ---------------------------------------------------------------------------------------------

import base64  # noqa: E402
import logging  # noqa: E402
import uuid  # noqa: E402

import pytest  # noqa: E402

from app import config  # noqa: E402
from tests.factories import make_outputs  # noqa: E402

GOOD_TRAITS = [{"key": "habit", "trait_class": "habit", "expected": "herb"}]


def _task_with_rubric(db, traits_json, n_outputs=1):
    """A fresh task holding `n_outputs` plain outputs and one rubric with `traits_json`."""
    outs = make_outputs(db, n_outputs)
    rubric = TraitRubric(taxon=f"TJ-{uuid.uuid4().hex[:8]}", task_id=outs[0].task_id)
    rubric.traits_json = traits_json
    db.add(rubric)
    db.commit()
    return outs[0].task_id, rubric, outs


def _verdict(key="habit", trait_class="habit", verdict="present_correct"):
    return {"trait_key": key, "trait_class": trait_class, "verdict": verdict, "rationale": "r"}


def _model():
    """A judge_model unique to one test, so its verdict rows are never another test's."""
    return f"stub-{uuid.uuid4().hex[:8]}"


@pytest.mark.parametrize(
    "traits_json",
    [
        '{"key": "habit", "trait_class": "habit"}',  # an object, not a list: iterates its keys
        "5",  # a bare number: not iterable
        '"habit"',  # a bare string: iterates characters
        '["habit"]',  # a list of strings, not of trait objects
        '[{"trait_class": "habit", "expected": "herb"}]',  # a trait with no key
        '[{"key": 3, "trait_class": "habit"}]',  # a non-string key
        '[{"key": "habit", "expected": "herb"}]',  # no trait_class to store with the verdict
    ],
)
def test_a_malformed_rubric_is_left_out_named_and_the_other_tasks_are_judged(traits_json, caplog):
    """`t["key"]` ran over every queued trait outside run_batch's per-output try, so one rubric
    whose traits_json parsed but was not a list of trait objects raised KeyError/TypeError and
    ended the whole batch (and the --dry-run count). That rubric's task is now left out of the
    work list with an ERROR naming the rubric; the other tasks are judged as before."""
    model = _model()
    with SessionLocal() as db:
        bad_tid, bad_rubric, _ = _task_with_rubric(db, traits_json)
        good_tid, _, (good_out,) = _task_with_rubric(db, json.dumps(GOOD_TRAITS))
        with caplog.at_level(logging.ERROR):
            work = tj.enumerate_work(db, [bad_tid, good_tid])
        assert [w["task_id"] for w in work] == [good_tid]
        assert any(
            rec.levelno == logging.ERROR and f"trait rubric {bad_rubric.id}" in rec.getMessage()
            for rec in caplog.records
        )
        res = tj.run_batch(
            db,
            check_fn=lambda *a: [_verdict()],
            sheet_b64=lambda oid: "x",
            task_ids=[bad_tid, good_tid],
            judge_model=model,
        )
        assert res == {"written": 1, "skipped": 0, "errors": 0}
        assert (
            db.query(TraitVerdict).filter_by(output_id=good_out.id, judge_model=model).count() == 1
        )


def test_a_rubric_that_does_not_parse_is_logged_not_silently_skipped(caplog):
    """`except ValueError: traits = []` read a corrupt rubric as one with no traits, so its
    task's outputs were never judged and nothing said why. It is still left out of the work
    (the batch goes on), but now with an ERROR naming the rubric."""
    with SessionLocal() as db:
        bad_tid, bad_rubric, _ = _task_with_rubric(db, '[{"key": "a"')
        good_tid, _, _ = _task_with_rubric(db, json.dumps(GOOD_TRAITS))
        with caplog.at_level(logging.ERROR):
            work = tj.enumerate_work(db, [bad_tid, good_tid])
    assert [w["task_id"] for w in work] == [good_tid]
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any(f"trait rubric {bad_rubric.id}" in m and "not valid JSON" in m for m in errors)


@pytest.mark.parametrize("traits_json", ["[]", "{}", "", None])
def test_a_rubric_with_no_traits_is_skipped_quietly(traits_json, caplog):
    """Positive control for the two tests above: an empty rubric (the factories write "{}")
    is "nothing to judge", not a corrupt row — left out without an ERROR."""
    with SessionLocal() as db:
        tid, _, _ = _task_with_rubric(db, "[]")
        db.query(TraitRubric).filter_by(task_id=tid).update({"traits_json": traits_json or ""})
        db.commit()
        with caplog.at_level(logging.ERROR):
            assert tj.enumerate_work(db, [tid]) == []
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_a_task_named_twice_queues_each_output_once():
    """`--tasks 7,7`, or the default scope when one task has two rubrics, queued every output
    of that task twice: the dry-run doubled its call estimate, and an output whose first call
    left a trait unrecorded was sent to the paid judge a second time in the same run."""
    with SessionLocal() as db:
        tid, _, outs = _task_with_rubric(db, json.dumps(GOOD_TRAITS), n_outputs=2)
        db.add(TraitRubric(taxon="TJ-second", task_id=tid, traits_json=json.dumps(GOOD_TRAITS)))
        db.commit()
        work = tj.enumerate_work(db, [tid, tid])
    assert sorted(w["output_id"] for w in work) == sorted(o.id for o in outs)


def test_dry_run_counts_a_repeated_task_once(monkeypatch, capsys):
    with SessionLocal() as db:
        tid, _, _ = _task_with_rubric(db, json.dumps(GOOD_TRAITS), n_outputs=2)
    monkeypatch.setattr(sys, "argv", ["trait_judge", "--tasks", f"{tid},{tid}", "--dry-run"])
    assert tj.main() == 0
    out = capsys.readouterr().out
    assert "→ 2 outputs; 2 outputs need a call" in out
    assert "2 uncovered (output,trait) verdict rows" in out


@pytest.mark.parametrize(
    "check_fn",
    [
        pytest.param(lambda *a: [], id="judge-recorded-no-trait"),
        pytest.param(lambda *a: 1 / 0, id="judge-raised-after-the-call"),
    ],
)
def test_max_caps_paid_calls_even_when_a_call_writes_nothing(check_fn):
    """--max ("cap outputs judged this run") counted only outputs that WROTE a verdict, so a
    judge that answered without a usable trait, or whose answer failed to parse after the paid
    call, never moved the counter: `--max 1` sent every queued output to the paid API."""
    calls = []

    def counting(*a):
        calls.append(a)
        return check_fn(*a)

    with SessionLocal() as db:
        tid, _, _ = _task_with_rubric(db, json.dumps(GOOD_TRAITS), n_outputs=3)
        tj.run_batch(
            db,
            check_fn=counting,
            sheet_b64=lambda oid: "x",
            task_ids=[tid],
            judge_model=_model(),
            max_outputs=1,
        )
    assert len(calls) == 1


def test_max_counts_judged_outputs_and_not_render_failures():
    """Positive control: --max still admits N judged outputs, and an output whose sheet failed
    to render (no paid call made) does not use up the cap."""
    calls = []
    with SessionLocal() as db:
        tid, _, outs = _task_with_rubric(db, json.dumps(GOOD_TRAITS), n_outputs=4)
        first = outs[0].id

        def sheet(oid):
            if oid == first:
                raise RuntimeError("render failed")
            return "x"

        res = tj.run_batch(
            db,
            check_fn=lambda *a: calls.append(a) or [_verdict()],
            sheet_b64=sheet,
            task_ids=[tid],
            judge_model=_model(),
            max_outputs=2,
        )
    assert len(calls) == 2
    assert res == {"written": 2, "skipped": 0, "errors": 1}


def test_an_output_whose_verdicts_are_rolled_back_counts_none_written():
    """A bad row part-way through one output's verdicts rolled the output back, but `written`
    had already counted the rows before it and `seen` kept their keys: the summary reported
    verdicts that were never stored, and the same run then skipped those keys as stored."""
    model = _model()
    with SessionLocal() as db:
        tid, _, (out,) = _task_with_rubric(
            db,
            json.dumps(GOOD_TRAITS + [{"key": "leaf", "trait_class": "leaf", "expected": "x"}]),
        )
        item = tj.enumerate_work(db, [tid])[0]
        replies = iter(
            [
                [_verdict(), {"trait_key": "leaf", "verdict": "absent"}],  # no trait_class
                [_verdict(), _verdict(key="leaf", trait_class="leaf")],  # the retry
            ]
        )
        res = tj.run_batch(
            db,
            check_fn=lambda *a: next(replies),
            sheet_b64=lambda oid: "x",
            work=[item, item],
            judge_model=model,
        )
        stored = db.query(TraitVerdict).filter_by(output_id=out.id, judge_model=model).count()
    assert stored == 2
    assert res == {"written": 2, "skipped": 0, "errors": 1}


def test_a_verdict_a_concurrent_run_stored_first_is_an_error_not_a_write():
    """Two runs over the same scope race on uq_trait_verdict: existing_keys is read once, so a
    row another run commits after that read fails this run's commit. The output was counted as
    written although its rows were rolled back."""
    model = _model()
    with SessionLocal() as db:
        tid, rubric, (out,) = _task_with_rubric(db, json.dumps(GOOD_TRAITS))
        rubric_id, oid = rubric.id, out.id

        def racing_check(*a):
            with SessionLocal() as other:
                other.add(
                    TraitVerdict(
                        output_id=oid,
                        rubric_id=rubric_id,
                        trait_key="habit",
                        trait_class="habit",
                        verdict="absent",
                        judge_model=model,
                    )
                )
                other.commit()
            return [_verdict()]

        res = tj.run_batch(
            db, check_fn=racing_check, sheet_b64=lambda o: "x", task_ids=[tid], judge_model=model
        )
    assert res == {"written": 0, "skipped": 0, "errors": 1}


def _sheet_path(oid):
    from app import judge_render

    return Path(config.ASSET_DIR) / judge_render.contact_sheet_path(oid, tj.GRID_CONDITION)


def test_real_sheet_provider_refuses_a_stale_sheet_when_the_re_render_failed(monkeypatch):
    """render_contact_sheets re-renders a sheet older than its mesh and, on a capture failure,
    records it and leaves the old file in place. The provider asked only whether a non-empty
    file existed, so it sent the VLM a picture of the mesh as it was BEFORE its last rewrite —
    the stale-sheet bug sheet_is_current exists to prevent — and stored verdicts on it."""
    from app import judge_render

    oid = 990_000_001
    path = _sheet_path(oid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"sheet of the old mesh")
    monkeypatch.setattr(
        judge_render,
        "render_contact_sheets",
        lambda db, ids, cond, capture_multi: {
            "rendered": 0,
            "errors": 1,
            "failures": [{"oid": oid, "error": "TimeoutError: load timed out"}],
        },
    )
    try:
        sheet_b64 = tj._real_sheet_b64_factory(db=None, capture_multi=None)
        with pytest.raises(RuntimeError, match=rf"output {oid}: TimeoutError: load timed out"):
            sheet_b64(oid)
    finally:
        path.unlink()


def test_real_sheet_provider_serves_a_rendered_or_current_sheet(monkeypatch):
    """Positive control: no failure for this output (rendered now, or the cached sheet is
    current) serves the file; a failure recorded for ANOTHER output does not block it."""
    from app import judge_render

    oid = 990_000_002
    seen_calls = []

    def fake_render(db, ids, cond, capture_multi):
        seen_calls.append((ids, cond, capture_multi))
        _sheet_path(oid).parent.mkdir(parents=True, exist_ok=True)
        _sheet_path(oid).write_bytes(b"PNG")
        return {"rendered": 1, "errors": 1, "failures": [{"oid": oid + 1, "error": "x"}]}

    monkeypatch.setattr(judge_render, "render_contact_sheets", fake_render)
    try:
        assert tj._real_sheet_b64_factory("DB", "CAP")(oid) == base64.b64encode(b"PNG").decode()
        assert seen_calls == [([oid], "multi4", "CAP")]
    finally:
        _sheet_path(oid).unlink()


@pytest.mark.parametrize("content", [None, b""], ids=["missing", "empty"])
def test_real_sheet_provider_raises_when_no_sheet_was_written(monkeypatch, content):
    from app import judge_render

    oid = 990_000_003
    if content is not None:
        _sheet_path(oid).parent.mkdir(parents=True, exist_ok=True)
        _sheet_path(oid).write_bytes(content)
    monkeypatch.setattr(
        judge_render,
        "render_contact_sheets",
        lambda *a, **k: {"rendered": 0, "errors": 0, "failures": []},
    )
    try:
        with pytest.raises(RuntimeError, match=rf"output {oid}: no sheet written"):
            tj._real_sheet_b64_factory(None, None)(oid)
    finally:
        _sheet_path(oid).unlink(missing_ok=True)


# ---- enumerate_work's filters and main(), table-driven (coverage of the remaining paths) -----


@pytest.mark.parametrize(
    ("change", "queued"),
    [
        pytest.param({}, True, id="plain-output"),
        pytest.param({"is_gold": True}, False, id="gold"),
        pytest.param({"source": "crops3d"}, False, id="reference-scan"),
        pytest.param({"source": "ROSE-X:ct"}, False, id="reference-scan-prefix-any-case"),
        pytest.param({"meta_json": json.dumps({"untextured": True})}, False, id="untextured"),
        pytest.param({"meta_json": json.dumps({"untextured": False})}, True, id="textured"),
        pytest.param({"meta_json": "{not json"}, False, id="unreadable-meta"),
    ],
)
def test_enumerate_work_queues_only_judgeable_outputs(change, queued):
    with SessionLocal() as db:
        tid, rubric, (out,) = _task_with_rubric(db, json.dumps(GOOD_TRAITS))
        for k, v in change.items():
            setattr(out, k, v)
        db.commit()
        work = tj.enumerate_work(db, [tid])
        task = db.get(Task, tid)
        expected = [
            {
                "output_id": out.id,
                "task_id": tid,
                "rubric_id": rubric.id,
                "species": rubric.taxon,
                "prompt": task.prompt,
                "traits": GOOD_TRAITS,
            }
        ]
    assert work == (expected if queued else [])


def test_enumerate_work_skips_a_task_with_no_rubric_and_a_rubric_with_no_task():
    from tests.factories import foreign_keys_suspended

    with SessionLocal() as db:
        (bare,) = make_outputs(db, 1)
        ghost_tid = 2_000_000_000
        with foreign_keys_suspended(db):
            db.add(TraitRubric(taxon="TJ-orphan", task_id=ghost_tid, traits_json="[]"))
            db.query(TraitRubric).filter_by(taxon="TJ-orphan").update(
                {"traits_json": json.dumps(GOOD_TRAITS)}
            )
        try:
            assert tj.enumerate_work(db, [bare.task_id, ghost_tid]) == []
            assert tj.enumerate_work(db, []) == []
        finally:
            db.query(TraitRubric).filter_by(taxon="TJ-orphan").delete(False)
            db.commit()


def test_existing_keys_reads_every_stored_verdict():
    model = _model()
    with SessionLocal() as db:
        tid, rubric, (out,) = _task_with_rubric(db, json.dumps(GOOD_TRAITS))
        assert (out.id, "habit", model) not in tj.existing_keys(db)
        db.add(
            TraitVerdict(
                output_id=out.id,
                rubric_id=rubric.id,
                trait_key="habit",
                trait_class="habit",
                verdict="absent",
                judge_model=model,
            )
        )
        db.commit()
        assert (out.id, "habit", model) in tj.existing_keys(db)


def test_run_batch_skips_stored_keys_and_writes_the_rest_of_a_partly_judged_output():
    model = _model()
    two = GOOD_TRAITS + [{"key": "leaf", "trait_class": "leaf", "expected": "x"}]
    with SessionLocal() as db:
        tid, _, (out,) = _task_with_rubric(db, json.dumps(two))
        first = tj.run_batch(
            db,
            check_fn=lambda *a: [_verdict()],  # the judge left `leaf` unrecorded
            sheet_b64=lambda o: "x",
            task_ids=[tid],
            judge_model=model,
        )
        assert first == {"written": 1, "skipped": 0, "errors": 0}
        second = tj.run_batch(
            db,
            check_fn=lambda *a: [_verdict(), _verdict(key="leaf", trait_class="leaf")],
            sheet_b64=lambda o: "x",
            task_ids=[tid],
            judge_model=model,
        )
        assert second == {"written": 1, "skipped": 1, "errors": 0}
        rows = db.query(TraitVerdict).filter_by(output_id=out.id, judge_model=model).all()
    assert sorted((v.trait_key, v.trait_class, v.rationale) for v in rows) == [
        ("habit", "habit", "r"),
        ("leaf", "leaf", "r"),
    ]


def test_run_batch_passes_the_work_row_to_the_judge_and_a_missing_rationale_is_empty():
    model = _model()
    with SessionLocal() as db:
        tid, rubric, (out,) = _task_with_rubric(db, json.dumps(GOOD_TRAITS))
        got = []

        def check_fn(species, prompt, b64, traits):
            got.append((species, prompt, b64, traits))
            return [{"trait_key": "habit", "trait_class": "habit", "verdict": "absent"}]

        tj.run_batch(
            db,
            check_fn=check_fn,
            sheet_b64=lambda oid: f"sheet-{oid}",
            task_ids=[tid],
            judge_model=model,
        )
        (row,) = db.query(TraitVerdict).filter_by(output_id=out.id, judge_model=model).all()
        assert got == [(rubric.taxon, "p", f"sheet-{out.id}", GOOD_TRAITS)]
        assert (row.rubric_id, row.verdict, row.rationale) == (rubric.id, "absent", "")


def test_main_wires_the_real_judge_and_renderer_without_calling_either(monkeypatch, capsys):
    """main() end to end with the Anthropic client, the browser capture and the renderer
    replaced: the judge gets the client, the work row and the sheet; --max is honoured."""
    import app.llm
    import app.traits
    import scripts.judge_capture

    client = object()
    judged = []

    def fake_check_traits(c, *, species, prompt, sheet_b64, traits):
        judged.append((c, species, prompt, sheet_b64, traits))
        return [_verdict()]

    monkeypatch.setattr(app.llm, "anthropic_client", lambda: client)
    monkeypatch.setattr(scripts.judge_capture, "browser_capture_multi_factory", lambda: "CAP")
    monkeypatch.setattr(app.traits, "check_traits", fake_check_traits)
    factories = []

    def fake_factory(db, capture_multi):
        factories.append(capture_multi)
        return lambda oid: f"sheet-{oid}"

    monkeypatch.setattr(tj, "_real_sheet_b64_factory", fake_factory)
    with SessionLocal() as db:
        tid, rubric, outs = _task_with_rubric(db, json.dumps(GOOD_TRAITS), n_outputs=2)
        taxon = rubric.taxon
    monkeypatch.setattr(sys, "argv", ["trait_judge", "--tasks", f" {tid} ,", "--max", "1"])
    try:
        assert tj.main() == 0
        out = capsys.readouterr().out
        assert "→ 2 outputs; 2 outputs need a call" in out
        assert "{'written': 1, 'skipped': 0, 'errors': 0}" in out
        assert factories == ["CAP"]
        assert judged == [(client, taxon, "p", f"sheet-{outs[0].id}", GOOD_TRAITS)]
    finally:
        with SessionLocal() as db:
            db.query(TraitVerdict).filter(TraitVerdict.output_id.in_([o.id for o in outs])).delete(
                False
            )
            db.commit()


def test_main_dry_run_with_no_tasks_scopes_every_rubric_task(monkeypatch, capsys):
    with SessionLocal() as db:
        tid, _, _ = _task_with_rubric(db, json.dumps(GOOD_TRAITS))
    monkeypatch.setattr(sys, "argv", ["trait_judge", "--dry-run"])
    assert tj.main() == 0
    out = capsys.readouterr().out
    scope = out.split("tasks=", 1)[1].split(" →", 1)[0]
    assert tid in json.loads(scope)


def test_running_the_script_as_main_exits_with_mains_status(monkeypatch):
    import runpy

    monkeypatch.setattr(sys, "argv", ["trait_judge", "--tasks", "0", "--dry-run"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(tj.__file__, run_name="__main__")
    assert exc.value.code == 0
