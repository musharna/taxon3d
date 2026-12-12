"""`commission.run_batch`, the loop over (model, task) cells behind every commission sweep.

Its tests ran one or two cells that all passed first time and read a count or two, so 77 of its
184 mutants survived mutmut (#195): the counts for each outcome, the one-shot passes, the
heartbeat's numbers, which cells are skipped, left out or cut off by `max_calls`, the rows each
cell writes (script, protocol, one-shot status, rounds), the default number of repair rounds, and
what a dispatch failure or an account failure does to the run could all change unseen.

Here the model and the sandbox are stand-ins that record every call and answer from a script
keyed by model and taxon; each test gets a private in-memory database and compares the whole
counts dict, the whole heartbeat log, every call and every row with literals. Nothing is billed,
started or fetched.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import trimesh
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import commission
from app.models import Base, CommissionAttempt, ModelOutput

_BOX = trimesh.creation.box().export(file_type="glb")
_ZEA, _AMANITA, _DANAUS = ("Zea mays", 10), ("Amanita muscaria", 20), ("Danaus plexippus", 30)
_PROMPT = {
    10: commission.build_prompt("Zea mays", "maize (corn)"),
    20: commission.build_prompt("Amanita muscaria", "fly agaric"),
    30: commission.build_prompt("Danaus plexippus", "monarch butterfly"),
}
_TASK_OF_PROMPT = {p: t for t, p in _PROMPT.items()}


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def _zeros(**counts) -> dict:
    base = {
        "ok": 0,
        "error": 0,
        "script_error": 0,
        "timeout": 0,
        "invalid_mesh": 0,
        "skipped": 0,
        "dispatch_failed": 0,
        "pass_oneshot": 0,
    }
    return {**base, **counts}


class _Harness:
    """complete_fn + run_fn. `plan[(model, task_id)]` is the list of outcomes, one per round:
    a status string ("ok" exports a box), or an exception for the model call to raise."""

    def __init__(self, plan: dict):
        self.plan = {k: list(v) for k, v in plan.items()}
        self.calls: list[tuple] = []  # ("complete", model, task, round) / ("run", script, name)
        self.rounds: dict = {}

    def complete(self, model_id, prompt):
        task = _TASK_OF_PROMPT.get(prompt)
        if task is None:  # a repair prompt: its first paragraph is the original ask
            task = next(t for p, t in _TASK_OF_PROMPT.items() if prompt.startswith(p + "\n\n---"))
        n = self.rounds[(model_id, task)] = self.rounds.get((model_id, task), 0) + 1
        self.calls.append(("complete", model_id, task, n, prompt == _PROMPT[task]))
        outcome = self.plan[(model_id, task)][n - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return f"```python\n# {model_id} {task} {n} {outcome}\n```"

    def run(self, script, out_glb):
        out_glb = Path(out_glb)
        self.calls.append(("run", script, out_glb.name, out_glb.parent.is_dir()))
        status = script.rsplit(" ", 1)[1]
        if status == "ok":
            out_glb.write_bytes(_BOX)
            return {
                "status": "ok",
                "stderr": "",
                "duration_ms": 5,
                "glb_path": str(out_glb),
                "mesh_stats": {"vertices": 8},
            }
        return {"status": status, "stderr": f"{status}Error: x", "duration_ms": 7, "glb_path": None}


def _batch(db, harness, tmp_path, *, roster, taxon_tasks, events=None, **kwargs):
    return commission.run_batch(
        db,
        complete_fn=harness.complete,
        run_fn=harness.run,
        roster=roster,
        taxon_tasks=taxon_tasks,
        asset_dir=tmp_path / "assets",
        on_progress=None if events is None else (lambda *e: events.append(e)),
        **kwargs,
    )


def _rows(db) -> list[tuple]:
    return [
        (a.model_id, a.task_id, a.protocol, a.status, a.status_oneshot, a.rounds, a.output_id)
        for a in db.query(CommissionAttempt).order_by(CommissionAttempt.id)
    ]


def _seed(db, model_id, task_id, protocol, status="ok"):
    db.add(CommissionAttempt(model_id=model_id, task_id=task_id, protocol=protocol, status=status))
    db.flush()


def test_every_cell_is_attempted_model_by_model_and_each_first_time_pass_is_counted(db, tmp_path):
    h = _Harness({(m, t): ["ok"] for m in ("a/m", "b/m") for t in (10, 20)})
    events: list = []

    counts = _batch(
        db, h, tmp_path, roster=["a/m", "b/m"], taxon_tasks=[_ZEA, _AMANITA], events=events
    )

    assert counts == _zeros(ok=4, pass_oneshot=4)
    assert events == [
        (1, 4, "a/m", 10, "ok"),
        (2, 4, "a/m", 20, "ok"),
        (3, 4, "b/m", 10, "ok"),
        (4, 4, "b/m", 20, "ok"),
    ]
    assert h.calls == [
        ("complete", "a/m", 10, 1, True),
        ("run", "# a/m 10 1 ok", "out.glb", True),
        ("complete", "a/m", 20, 1, True),
        ("run", "# a/m 20 1 ok", "out.glb", True),
        ("complete", "b/m", 10, 1, True),
        ("run", "# b/m 10 1 ok", "out.glb", True),
        ("complete", "b/m", 20, 1, True),
        ("run", "# b/m 20 1 ok", "out.glb", True),
    ]
    assert _rows(db) == [
        ("a/m", 10, "repair", "ok", "ok", 1, 1),
        ("a/m", 20, "repair", "ok", "ok", 1, 2),
        ("b/m", 10, "repair", "ok", "ok", 1, 3),
        ("b/m", 20, "repair", "ok", "ok", 1, 4),
    ]
    # each mesh was copied out of its throwaway directory before that directory went
    assert [o.asset_path for o in db.query(ModelOutput).order_by(ModelOutput.id)] == [
        "commissioned/openrouter-a-m_10.glb",
        "commissioned/openrouter-a-m_20.glb",
        "commissioned/openrouter-b-m_10.glb",
        "commissioned/openrouter-b-m_20.glb",
    ]
    assert (tmp_path / "assets/commissioned/openrouter-b-m_20.glb").read_bytes() == _BOX


def test_every_outcome_is_counted_under_its_final_status_and_rows_carry_both(db, tmp_path):
    h = _Harness(
        {
            ("a/m", 10): ["script_error", "ok"],  # repaired: ok, but not a one-shot pass
            ("a/m", 20): ["invalid_mesh", "timeout"],  # still failing when the rounds run out
            ("a/m", 30): ["ok"],
            ("b/m", 10): [RuntimeError("Server error '503'")],  # dispatch failure: no row
            ("b/m", 20): ["weird", "weird"],  # a status the counts do not start with
            ("b/m", 30): ["error", "weird"],
        }
    )
    events: list = []

    counts = _batch(
        db,
        h,
        tmp_path,
        roster=["a/m", "b/m"],
        taxon_tasks=[_ZEA, _AMANITA, _DANAUS],
        events=events,
        max_repairs=1,
        protocol="lift",
    )

    assert counts == _zeros(ok=2, timeout=1, dispatch_failed=1, pass_oneshot=1, weird=2)
    assert events == [
        (1, 6, "a/m", 10, "ok"),
        (2, 6, "a/m", 20, "timeout"),
        (3, 6, "a/m", 30, "ok"),
        (4, 6, "b/m", 10, "dispatch_failed"),
        (5, 6, "b/m", 20, "weird"),
        (6, 6, "b/m", 30, "weird"),
    ]
    assert _rows(db) == [
        ("a/m", 10, "lift", "ok", "script_error", 2, 1),
        ("a/m", 20, "lift", "timeout", "invalid_mesh", 2, None),
        ("a/m", 30, "lift", "ok", "ok", 1, 2),
        ("b/m", 20, "lift", "weird", "weird", 2, None),
        ("b/m", 30, "lift", "weird", "error", 2, None),
    ]
    # each row keeps the script of its last round
    assert [a.script for a in db.query(CommissionAttempt).order_by(CommissionAttempt.id)] == [
        "# a/m 10 2 ok",
        "# a/m 20 2 timeout",
        "# a/m 30 1 ok",
        "# b/m 20 2 weird",
        "# b/m 30 2 weird",
    ]
    assert [c[:4] for c in h.calls if c[0] == "complete"] == [
        ("complete", "a/m", 10, 1),
        ("complete", "a/m", 10, 2),
        ("complete", "a/m", 20, 1),
        ("complete", "a/m", 20, 2),
        ("complete", "a/m", 30, 1),
        ("complete", "b/m", 10, 1),
        ("complete", "b/m", 20, 1),
        ("complete", "b/m", 20, 2),
        ("complete", "b/m", 30, 1),
        ("complete", "b/m", 30, 2),
    ]


def test_by_default_a_failing_script_gets_two_repair_rounds(db, tmp_path):
    h = _Harness({("a/m", 10): ["error", "error", "error", "ok"]})

    counts = _batch(db, h, tmp_path, roster=["a/m"], taxon_tasks=[_ZEA])

    assert counts == _zeros(error=1)
    assert _rows(db) == [("a/m", 10, "repair", "error", "error", 3, None)]
    assert h.rounds == {("a/m", 10): 3}


def test_each_dispatch_failure_is_counted_and_heartbeat_and_the_run_goes_on(db, tmp_path):
    h = _Harness(
        {
            ("a/m", 10): [ConnectionError("reset")],
            ("a/m", 20): ["ok"],
            ("a/m", 30): [TimeoutError("read timeout")],
        }
    )
    events: list = []

    counts = _batch(
        db, h, tmp_path, roster=["a/m"], taxon_tasks=[_ZEA, _AMANITA, _DANAUS], events=events
    )

    assert counts == _zeros(ok=1, pass_oneshot=1, dispatch_failed=2)
    assert events == [
        (1, 3, "a/m", 10, "dispatch_failed"),
        (2, 3, "a/m", 20, "ok"),
        (3, 3, "a/m", 30, "dispatch_failed"),
    ]
    assert _rows(db) == [("a/m", 20, "repair", "ok", "ok", 1, 1)]  # a failure writes no row


def test_cells_already_measured_under_the_protocol_are_skipped_and_not_heartbeat(db, tmp_path):
    _seed(db, "a/m", 10, "repair", status="script_error")  # measured, even though it failed
    _seed(db, "b/m", 20, "repair")
    _seed(db, "a/m", 20, "legacy")  # another protocol's row does not count
    h = _Harness({("a/m", 20): ["ok"], ("b/m", 10): ["ok"]})
    events: list = []

    counts = _batch(
        db, h, tmp_path, roster=["a/m", "b/m"], taxon_tasks=[_ZEA, _AMANITA], events=events
    )

    assert counts == _zeros(ok=2, pass_oneshot=2, skipped=2)
    assert events == [(1, 2, "a/m", 20, "ok"), (2, 2, "b/m", 10, "ok")]
    assert h.rounds == {("a/m", 20): 1, ("b/m", 10): 1}


def test_a_cell_listed_twice_is_attempted_once_and_then_skipped(db, tmp_path):
    h = _Harness({("a/m", 10): ["ok"], ("a/m", 20): ["ok"]})

    counts = _batch(db, h, tmp_path, roster=["a/m"], taxon_tasks=[_ZEA, _AMANITA, _ZEA])

    assert counts == _zeros(ok=2, pass_oneshot=2, skipped=1)
    assert h.rounds == {("a/m", 10): 1, ("a/m", 20): 1}
    assert _rows(db) == [
        ("a/m", 10, "repair", "ok", "ok", 1, 1),
        ("a/m", 20, "repair", "ok", "ok", 1, 2),
    ]


def test_a_protocol_only_skips_its_own_rows(db, tmp_path):
    _seed(db, "a/m", 10, "repair")
    h = _Harness({("a/m", 10): ["ok"]})

    assert _batch(db, h, tmp_path, roster=["a/m"], taxon_tasks=[_ZEA], protocol="lift") == _zeros(
        ok=1, pass_oneshot=1
    )
    assert _batch(db, h, tmp_path, roster=["a/m"], taxon_tasks=[_ZEA]) == _zeros(skipped=1)


def test_a_pairs_filter_attempts_only_the_named_cells_and_counts_no_others(db, tmp_path):
    h = _Harness({("a/m", 20): ["ok"], ("b/m", 10): ["ok"]})
    events: list = []

    counts = _batch(
        db,
        h,
        tmp_path,
        roster=["a/m", "b/m"],
        taxon_tasks=[_ZEA, _AMANITA],
        events=events,
        pairs={("a/m", 20), ("b/m", 10), ("c/m", 10)},
    )

    assert counts == _zeros(ok=2, pass_oneshot=2)  # left-out cells are not "skipped"
    assert events == [(1, 2, "a/m", 20, "ok"), (2, 2, "b/m", 10, "ok")]
    assert h.rounds == {("a/m", 20): 1, ("b/m", 10): 1}


def test_max_calls_stops_after_that_many_recorded_cells(db, tmp_path):
    _seed(db, "a/m", 10, "repair")
    h = _Harness(
        {
            ("a/m", 20): [RuntimeError("transient")],  # not recorded, so not counted
            ("a/m", 30): ["ok"],
            ("b/m", 10): ["timeout", "timeout", "timeout"],
            ("b/m", 20): ["ok"],
        }
    )
    events: list = []

    counts = _batch(
        db,
        h,
        tmp_path,
        roster=["a/m", "b/m"],
        taxon_tasks=[_ZEA, _AMANITA, _DANAUS],
        events=events,
        max_calls=2,
    )

    assert counts == _zeros(ok=1, timeout=1, skipped=1, dispatch_failed=1, pass_oneshot=1)
    assert events == [
        (1, 5, "a/m", 20, "dispatch_failed"),
        (2, 5, "a/m", 30, "ok"),
        (3, 5, "b/m", 10, "timeout"),
    ]
    assert h.rounds == {("a/m", 20): 1, ("a/m", 30): 1, ("b/m", 10): 3}


def test_max_calls_of_zero_attempts_nothing(db, tmp_path):
    h = _Harness({("a/m", 10): ["ok"]})

    assert _batch(db, h, tmp_path, roster=["a/m"], taxon_tasks=[_ZEA], max_calls=0) == _zeros()
    assert h.calls == [] and _rows(db) == []
    assert _batch(db, h, tmp_path, roster=["a/m"], taxon_tasks=[_ZEA], max_calls=1) == _zeros(
        ok=1, pass_oneshot=1
    )


def test_an_account_failure_stops_the_run_and_records_nothing(db, tmp_path):
    billing = RuntimeError("Client error '402 Payment Required' for url")
    h = _Harness(
        {("a/m", 10): ["ok"], ("a/m", 20): ["ok"], ("b/m", 10): [billing], ("b/m", 20): ["ok"]}
    )
    events: list = []

    with pytest.raises(commission.HarnessError) as caught:
        _batch(db, h, tmp_path, roster=["a/m", "b/m"], taxon_tasks=[_ZEA, _AMANITA], events=events)

    assert str(caught.value) == (
        "account failure calling 'b/m': Client error '402 Payment Required' for url. Nothing was "
        "recorded. This is OUR account, not the model — recording it would publish a billing "
        "problem as the model's score. Top up / fix credentials and re-run (the run is "
        "resumable)."
    )
    assert caught.value.__cause__ is billing
    assert _rows(db) == [
        ("a/m", 10, "repair", "ok", "ok", 1, 1),
        ("a/m", 20, "repair", "ok", "ok", 1, 2),
    ]
    assert events == [(1, 4, "a/m", 10, "ok"), (2, 4, "a/m", 20, "ok")]
    assert ("b/m", 20) not in h.rounds  # nothing after the stop


def test_a_harness_error_from_the_sandbox_stops_the_run_unchanged(db, tmp_path):
    ours = commission.HarnessError("our export failed")

    def run(script, out_glb):
        raise ours

    with pytest.raises(commission.HarnessError) as caught:
        commission.run_batch(
            db,
            complete_fn=lambda m, p: "x = 1",
            run_fn=run,
            roster=["a/m"],
            taxon_tasks=[_ZEA],
            asset_dir=tmp_path,
        )

    assert caught.value is ours
    assert _rows(db) == []
    # the same cell with a sandbox that runs is recorded
    h = _Harness({("a/m", 10): ["ok"]})
    assert _batch(db, h, tmp_path, roster=["a/m"], taxon_tasks=[_ZEA]) == _zeros(
        ok=1, pass_oneshot=1
    )
    assert _rows(db) == [("a/m", 10, "repair", "ok", "ok", 1, 1)]
