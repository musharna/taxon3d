"""scripts/commission_arena.py: the CLI that bills an LLM call and a sandboxed Blender run per cell.

Every test runs `main()` on a private in-memory database (the suite's shared file holds rubrics
other tests commit, so a plan count read from it depends on test order). Nothing here reaches the
network, a GPU or Blender: the LLM call is a recording stand-in, and `subprocess.run` inside
`app.commission` is a stand-in that keeps the stdlib's timeout semantics and writes a real GLB.
"""

from __future__ import annotations

import subprocess

import pytest
import trimesh
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import commission
from app.models import Base, Category, CommissionAttempt, Task, TraitRubric
from scripts import commission_arena

TAXON = "Zea mays"
OTHER = "Rosa"


@pytest.fixture
def db_factory(monkeypatch):
    """A private in-memory database every `SessionLocal()` in main() opens a session on."""
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(commission_arena, "SessionLocal", factory)
    yield factory
    engine.dispose()


def _rubric_task(db, taxon: str) -> int:
    cat = Category(slug=f"c-{taxon}", name="c")
    db.add(cat)
    db.flush()
    t = Task(category_id=cat.id, title=taxon, prompt=f"a {taxon}")
    db.add(t)
    db.flush()
    db.add(TraitRubric(taxon=taxon, task_id=t.id, traits_json="[]"))
    db.commit()
    return t.id


def _attempt(db, *, model_id: str, task_id: int, status: str, protocol: str) -> None:
    db.add(
        CommissionAttempt(
            task_id=task_id, model_id=model_id, status=status, protocol=protocol, rounds=1
        )
    )
    db.commit()


class FakeBlender:
    """Stands in for `subprocess.run` inside app.commission.

    It keeps the one stdlib behaviour these tests depend on: `timeout <= 0` raises
    TimeoutExpired before the child does anything (checked against the real subprocess.run in
    test_fake_blender_keeps_the_stdlib_timeout_semantics). A real run writes a box GLB to OUT_GLB
    and exits 0, as Blender does after a model script that built a mesh."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, cmd, *, timeout=None, env=None, **_kw):
        self.calls.append(list(cmd))
        if timeout is not None and timeout <= 0:
            raise subprocess.TimeoutExpired(cmd, timeout)
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="Blender 4.2.0", stderr="")
        trimesh.creation.box().export(env["OUT_GLB"])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """The paid and sandboxed edges replaced: the LLM call records (model, prompt) and returns a
    script, and Blender is FakeBlender. Returns (llm_calls, blender)."""
    llm_calls: list[tuple[str, str]] = []
    blender = FakeBlender()

    def fake_complete(post, model_id, prompt, *, api_key, temperature=None, **_kw):
        llm_calls.append((model_id, prompt))
        return "```python\nimport bpy\n```"

    monkeypatch.setattr(commission, "openrouter_complete", fake_complete)
    monkeypatch.setattr(commission.subprocess, "run", blender)
    monkeypatch.setattr(commission_arena.config, "ASSET_DIR", tmp_path / "assets")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-a-real-key")
    return llm_calls, blender


def _rows(factory) -> list[tuple[str, int, str, str]]:
    with factory() as db:
        return sorted(
            (a.model_id, a.task_id, a.status, a.protocol) for a in db.query(CommissionAttempt).all()
        )


def test_fake_blender_keeps_the_stdlib_timeout_semantics():
    """The stand-in's `timeout <= 0` branch is what the real subprocess.run does."""
    for t in (0, -5):
        with pytest.raises(subprocess.TimeoutExpired):
            subprocess.run(["true"], capture_output=True, text=True, timeout=t)
        with pytest.raises(subprocess.TimeoutExpired):
            FakeBlender()(["blender"], timeout=t, env={})


# ---------------------------------------------------------------------------------------------
# --timeout: a non-positive wall clock files every cell as the MODEL timing out
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["0", "-1"])
def test_a_non_positive_timeout_is_refused_before_anything_is_billed_or_recorded(
    db_factory, harness, bad, capsys
):
    """`subprocess.run(timeout=0)` raises TimeoutExpired at once, so `--timeout 0` used to bill
    every cell's unaided call AND both repair calls, then record a `timeout` row per cell against
    the model (the pair then reads as attempted and is never re-run)."""
    llm_calls, blender = harness
    with db_factory() as db:
        _rubric_task(db, TAXON)
    with pytest.raises(SystemExit) as exc:
        commission_arena.main(["--roster", "m1", "--sandbox-prefix", "", "--timeout", bad])
    assert exc.value.code == 2
    assert "--timeout" in capsys.readouterr().err
    assert llm_calls == [] and blender.calls == []
    assert _rows(db_factory) == []


def test_a_positive_timeout_runs_and_records_the_cell(db_factory, harness):
    llm_calls, blender = harness
    with db_factory() as db:
        tid = _rubric_task(db, TAXON)
    assert commission_arena.main(["--roster", "m1", "--sandbox-prefix", "", "--timeout", "1"]) == 0
    assert [m for m, _ in llm_calls] == ["m1"]
    assert blender.calls[0] == ["blender", "--version"]
    assert _rows(db_factory) == [("m1", tid, "ok", "repair")]


# ---------------------------------------------------------------------------------------------
# --max / --max-repairs: a negative count was silently read as zero
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["--max", "--max-repairs"])
def test_a_negative_count_is_refused(db_factory, harness, flag, capsys):
    """`--max-repairs -1` ran `range(-1)` (no repairs) while every row was still stamped with the
    repair protocol; `--max -1` made run_batch return before its first cell, after the plan line
    had promised every one of them. Both now stop at the parser."""
    llm_calls, blender = harness
    with db_factory() as db:
        _rubric_task(db, TAXON)
    with pytest.raises(SystemExit) as exc:
        commission_arena.main(["--roster", "m1", "--sandbox-prefix", "", flag, "-1"])
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err
    assert llm_calls == [] and blender.calls == [] and _rows(db_factory) == []


def test_zero_repairs_is_the_documented_unaided_protocol(db_factory, harness, monkeypatch):
    """--max-repairs 0 "reproduces the old unaided-only protocol": a failing script is recorded
    after exactly one call."""
    llm_calls, _ = harness
    with db_factory() as db:
        tid = _rubric_task(db, TAXON)

    def no_mesh(cmd, **kw):  # Blender exits 0 and the script built nothing
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(commission.subprocess, "run", no_mesh)
    rc = commission_arena.main(["--roster", "m1", "--sandbox-prefix", "", "--max-repairs", "0"])
    assert rc == 0
    assert len(llm_calls) == 1
    assert _rows(db_factory) == [("m1", tid, "invalid_mesh", "repair")]


def test_max_zero_attempts_nothing_but_still_plans(db_factory, harness, capsys):
    llm_calls, _ = harness
    with db_factory() as db:
        _rubric_task(db, TAXON)
    assert commission_arena.main(["--roster", "m1", "--sandbox-prefix", "", "--max", "0"]) == 0
    out = capsys.readouterr().out
    assert "commission plan: 1 models x 1 tasks; 1 calls needed" in out
    assert llm_calls == [] and _rows(db_factory) == []


# ---------------------------------------------------------------------------------------------
# --roster with a model named twice
# ---------------------------------------------------------------------------------------------


def test_a_model_named_twice_is_planned_and_billed_once(db_factory, harness, capsys, monkeypatch):
    """`--roster m1,m1` used to plan two calls for one cell, and when the first call failed to
    dispatch (no row, so the pair stays retryable) the second roster entry billed the same cell
    again in the same run."""
    llm_calls, _ = harness

    def flaky(post, model_id, prompt, *, api_key, temperature=None, **_kw):
        llm_calls.append((model_id, prompt))
        raise RuntimeError("connection reset by peer")  # transient: not an account failure

    monkeypatch.setattr(commission, "openrouter_complete", flaky)
    with db_factory() as db:
        _rubric_task(db, TAXON)
    assert commission_arena.main(["--roster", "m1, m1,m1", "--sandbox-prefix", ""]) == 0
    out = capsys.readouterr().out
    assert "commission plan: 1 models x 1 tasks; 1 calls needed" in out
    assert [m for m, _ in llm_calls] == ["m1"]
    assert "[1/1] m1 task=" in out and "[2/" not in out
    assert _rows(db_factory) == []


def test_distinct_models_keep_their_order_and_each_runs(db_factory, harness, capsys):
    llm_calls, _ = harness
    with db_factory() as db:
        tid = _rubric_task(db, TAXON)
    assert commission_arena.main(["--roster", "b,a,b, ,a", "--sandbox-prefix", ""]) == 0
    assert "commission plan: 2 models x 1 tasks; 2 calls needed" in capsys.readouterr().out
    assert [m for m, _ in llm_calls] == ["b", "a"]
    assert _rows(db_factory) == [("a", tid, "ok", "repair"), ("b", tid, "ok", "repair")]


def test_plan_counts_each_cell_once_for_a_repeated_model(db_factory):
    with db_factory() as db:
        _rubric_task(db, TAXON)
        assert commission_arena.plan(db, roster=["m1", "m1", "m2"]) == {
            "tasks": 1,
            "roster": 2,
            "calls_needed": 2,
        }


# ---------------------------------------------------------------------------------------------
# --rerun-failed-of under the protocol it reads from
# ---------------------------------------------------------------------------------------------


def test_rerunning_failed_cells_under_their_own_protocol_is_refused(db_factory, harness, capsys):
    """Every failed cell of protocol P already has a row under P, so `--rerun-failed-of P` with
    `--protocol P` (the default `repair`, the help text's own example) skipped every cell it
    selected: it announced the re-measurement, preflighted Blender and exited 0 having measured
    nothing."""
    llm_calls, blender = harness
    with db_factory() as db:
        tid = _rubric_task(db, TAXON)
        _attempt(db, model_id="m1", task_id=tid, status="script_error", protocol="repair")
    with pytest.raises(SystemExit) as exc:
        commission_arena.main(
            ["--roster", "m1", "--sandbox-prefix", "", "--rerun-failed-of", "repair"]
        )
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--rerun-failed-of" in err and "--protocol" in err
    assert llm_calls == [] and blender.calls == []
    assert _rows(db_factory) == [("m1", tid, "script_error", "repair")]


def test_rerunning_failed_cells_under_a_fresh_protocol_measures_just_those(
    db_factory, harness, capsys
):
    llm_calls, _ = harness
    with db_factory() as db:
        t1 = _rubric_task(db, TAXON)
        t2 = _rubric_task(db, OTHER)
        _attempt(db, model_id="m1", task_id=t1, status="script_error", protocol="repair")
        _attempt(db, model_id="m1", task_id=t2, status="ok", protocol="repair")
        _attempt(db, model_id="m2", task_id=t1, status="ok", protocol="repair")
    rc = commission_arena.main(
        [
            "--roster",
            "m1,m2",
            "--sandbox-prefix",
            "",
            "--rerun-failed-of",
            "repair",
            "--protocol",
            "repair-v2",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "re-measuring 1 failed cells from protocol 'repair'" in out
    assert "commission plan: 1 models x 2 tasks; 1 calls needed" in out
    assert [m for m, _ in llm_calls] == ["m1"]
    assert ("m1", t1, "ok", "repair-v2") in _rows(db_factory)
    assert len(_rows(db_factory)) == 4


def test_rerun_with_no_failed_cells_returns_before_planning(db_factory, harness, capsys):
    llm_calls, blender = harness
    with db_factory() as db:
        tid = _rubric_task(db, TAXON)
        _attempt(db, model_id="m1", task_id=tid, status="ok", protocol="repair")
    rc = commission_arena.main(
        ["--roster", "m1", "--rerun-failed-of", "repair", "--protocol", "repair-v2"]
    )
    assert rc == 0
    assert "no failed cells under protocol 'repair'" in capsys.readouterr().out
    assert llm_calls == [] and blender.calls == []


# ---------------------------------------------------------------------------------------------
# the gates before the first paid call
# ---------------------------------------------------------------------------------------------


def test_dry_run_plans_without_a_key_or_blender(db_factory, harness, monkeypatch, capsys):
    llm_calls, blender = harness
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with db_factory() as db:
        _rubric_task(db, TAXON)
        _rubric_task(db, OTHER)
    assert commission_arena.main(["--roster", "m1,m2", "--dry-run"]) == 0
    assert capsys.readouterr().out == "commission plan: 2 models x 2 tasks; 4 calls needed\n"
    assert llm_calls == [] and blender.calls == []


def test_a_missing_key_stops_before_blender_or_any_call(db_factory, harness, monkeypatch, capsys):
    llm_calls, blender = harness
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with db_factory() as db:
        _rubric_task(db, TAXON)
    assert commission_arena.main(["--roster", "m1"]) == 2
    assert capsys.readouterr().err == "OPENROUTER_API_KEY not set\n"
    assert llm_calls == [] and blender.calls == [] and _rows(db_factory) == []


def test_a_sandbox_that_cannot_run_blender_stops_before_any_call(db_factory, harness, monkeypatch):
    llm_calls, _ = harness
    seen = []

    def broken_wrapper(cmd, **_kw):
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="no user session")

    monkeypatch.setattr(commission.subprocess, "run", broken_wrapper)
    with db_factory() as db:
        _rubric_task(db, TAXON)
    with pytest.raises(commission.HarnessError, match="sandbox preflight FAILED"):
        commission_arena.main(
            ["--roster", "m1", "--sandbox-prefix", "heavy-run unshare -rn", "--blender-bin", "b4"]
        )
    assert seen == [["heavy-run", "unshare", "-rn", "b4", "--version"]]
    assert llm_calls == [] and _rows(db_factory) == []


def test_the_run_wires_prefix_blender_temperature_and_crop(db_factory, harness, monkeypatch):
    llm_calls, blender = harness
    temps = []

    def fake_complete(post, model_id, prompt, *, api_key, temperature=None, **_kw):
        temps.append((model_id, api_key, temperature))
        llm_calls.append((model_id, prompt))
        return "import bpy"

    monkeypatch.setattr(commission, "openrouter_complete", fake_complete)
    with db_factory() as db:
        _rubric_task(db, TAXON)
        t2 = _rubric_task(db, OTHER)
    rc = commission_arena.main(
        [
            "--roster",
            "m1",
            "--sandbox-prefix",
            "heavy-run",
            "--blender-bin",
            "b4",
            "--crop",
            "ROS",
            "--temperature",
            "0.7",
        ]
    )
    assert rc == 0
    assert temps == [("m1", "sk-test-not-a-real-key", 0.7)]
    assert blender.calls[0] == ["heavy-run", "b4", "--version"]
    assert blender.calls[1][:4] == ["heavy-run", "b4", "--background", "--python"]
    assert _rows(db_factory) == [("m1", t2, "ok", "repair")]


def test_a_crop_that_matches_nothing_exits_naming_it(db_factory, harness):
    with db_factory() as db:
        _rubric_task(db, TAXON)
    with pytest.raises(SystemExit, match="--crop 'quercus' matched no taxon with a task"):
        commission_arena.main(["--roster", "m1", "--crop", "quercus", "--dry-run"])


def test_an_unbalanced_quote_in_the_sandbox_prefix_is_refused_by_the_parser(
    db_factory, harness, capsys
):
    """--sandbox-prefix is read as shell words, so an unclosed quote is a usage error before any
    call is billed; str.split used to hand Blender a wrapper named "'/opt/my" instead."""
    llm_calls, blender = harness
    with db_factory() as db:
        _rubric_task(db, TAXON)
    with pytest.raises(SystemExit) as exc:
        commission_arena.main(["--roster", "m1", "--sandbox-prefix", "'/opt/my tools/heavy-run"])
    assert exc.value.code == 2
    assert "--sandbox-prefix" in capsys.readouterr().err
    assert llm_calls == [] and blender.calls == [] and _rows(db_factory) == []
    # positive control: the same path, quoted, reaches the preflight as one argv element
    assert (
        commission_arena.main(["--roster", "m1", "--sandbox-prefix", "'/opt/my tools/w' -x"]) == 0
    )
    assert blender.calls[0] == ["/opt/my tools/w", "-x", "blender", "--version"]
