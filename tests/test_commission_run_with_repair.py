"""`commission.run_with_repair`, one model on one task: the unaided script, then repair rounds.

The nightly (#195) listed 7 of its mutants alive, and mutmut leaves 14 of its 69: its tests
counted calls and read the final status, so the default number of repair rounds, the prompt and
model each repair is asked with, the script and path each run is given, and what a run with no
status or no stderr is taken as could change unseen.

Here the model and the sandbox are stand-ins that record every call whole and answer from a
script. Each test compares the whole log of calls and the whole result with literals. The two
mutants left are equivalent: `run.get("stderr", None) or ""` and `run.get("stderr") or ""` give
the same text as `run.get("stderr", "") or ""` for every run.
"""

from __future__ import annotations

from pathlib import Path

from app import commission

_OUT = Path("/tmp/never-written/out.glb")


class _Model:
    """complete_fn: records (model_id, prompt) and answers with the next scripted reply."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def __call__(self, model_id, prompt):
        self.calls.append((model_id, prompt))
        return self.replies.pop(0)


class _Sandbox:
    """run_fn: records (script, out_glb) and returns the next scripted run dict."""

    def __init__(self, *runs: dict):
        self.runs = list(runs)
        self.calls: list[tuple[str, Path]] = []

    def __call__(self, script, out_glb):
        self.calls.append((script, out_glb))
        return self.runs.pop(0)


def _fenced(code: str) -> str:
    return f"Here:\n```python\n{code}\n```\nDone."


_OK = {"status": "ok", "stderr": "", "glb_path": "/x.glb"}


def test_a_script_that_works_first_time_costs_one_call_and_one_run():
    model = _Model(_fenced("build()"))
    sandbox = _Sandbox(_OK)

    result = commission.run_with_repair(
        complete_fn=model, run_fn=sandbox, model_id="vendor/m", prompt="ASK", out_glb=_OUT
    )

    assert result == {"run": _OK, "script": "build()", "rounds": 1, "status_oneshot": "ok"}
    assert model.calls == [("vendor/m", "ASK")]
    assert sandbox.calls == [("build()", _OUT)]


def test_each_failure_is_handed_back_with_its_script_and_stderr_until_one_works():
    first = {"status": "script_error", "stderr": "TypeError: one"}
    second = {"status": "invalid_mesh", "stderr": "ValueError: two"}
    model = _Model(_fenced("v1()"), _fenced("v2()"), _fenced("v3()"))
    sandbox = _Sandbox(first, second, _OK)

    result = commission.run_with_repair(
        complete_fn=model, run_fn=sandbox, model_id="m", prompt="ASK", out_glb=_OUT
    )

    assert result == {"run": _OK, "script": "v3()", "rounds": 3, "status_oneshot": "script_error"}
    assert model.calls == [
        ("m", "ASK"),
        ("m", commission.repair_prompt("ASK", "v1()", "TypeError: one")),
        ("m", commission.repair_prompt("ASK", "v2()", "ValueError: two")),
    ]
    assert sandbox.calls == [("v1()", _OUT), ("v2()", _OUT), ("v3()", _OUT)]


def test_by_default_two_repairs_are_allowed_and_the_last_failure_is_kept():
    runs = [{"status": "error", "stderr": f"Err{n}Error: x"} for n in range(4)]
    model = _Model(*(_fenced(f"s{n}()") for n in range(4)))
    sandbox = _Sandbox(*runs)

    result = commission.run_with_repair(
        complete_fn=model, run_fn=sandbox, model_id="m", prompt="ASK", out_glb=_OUT
    )

    assert result == {"run": runs[2], "script": "s2()", "rounds": 3, "status_oneshot": "error"}
    assert len(model.calls) == 3 and len(sandbox.calls) == 3


def test_max_repairs_bounds_the_rounds_and_zero_means_the_unaided_attempt_only():
    failing = {"status": "timeout", "stderr": "wall-clock timeout"}
    model = _Model(_fenced("a()"), _fenced("b()"))
    sandbox = _Sandbox(failing, failing)

    one = commission.run_with_repair(
        complete_fn=model, run_fn=sandbox, model_id="m", prompt="P", out_glb=_OUT, max_repairs=1
    )
    assert one == {"run": failing, "script": "b()", "rounds": 2, "status_oneshot": "timeout"}

    model, sandbox = _Model(_fenced("c()")), _Sandbox(failing)
    none = commission.run_with_repair(
        complete_fn=model, run_fn=sandbox, model_id="m", prompt="P", out_glb=_OUT, max_repairs=0
    )
    assert none == {"run": failing, "script": "c()", "rounds": 1, "status_oneshot": "timeout"}


def test_a_run_with_no_status_counts_as_error_and_no_stderr_as_empty():
    bare: dict = {}
    model = _Model(_fenced("a()"), _fenced("b()"))
    sandbox = _Sandbox(bare, _OK)

    result = commission.run_with_repair(
        complete_fn=model, run_fn=sandbox, model_id="m", prompt="ASK", out_glb=_OUT
    )

    assert result == {"run": _OK, "script": "b()", "rounds": 2, "status_oneshot": "error"}
    assert model.calls[1] == ("m", commission.repair_prompt("ASK", "a()", ""))


def test_a_stderr_of_none_is_handed_back_as_empty():
    model = _Model(_fenced("a()"), _fenced("b()"))
    sandbox = _Sandbox({"status": "error", "stderr": None}, _OK)

    commission.run_with_repair(
        complete_fn=model, run_fn=sandbox, model_id="m", prompt="ASK", out_glb=_OUT
    )

    assert model.calls[1] == ("m", commission.repair_prompt("ASK", "a()", ""))
