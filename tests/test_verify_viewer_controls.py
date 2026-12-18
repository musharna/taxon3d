"""Tests for scripts/archive/verify_viewer_controls.py that need no browser.

A fake page stands in for Playwright's: it records every call and answers each of the script's
JS steps from a table, so each check's reading, refusal and report is compared with a literal.
The same behaviours are checked against the real viewer.js in Chromium by
tests/test_verify_viewer_controls_browser.py where a browser is available.
"""

from __future__ import annotations

import contextlib
import io
import runpy
import sys
import types
from collections import Counter
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scripts.archive import verify_viewer_controls as vvc

SCRIPT = Path(vvc.__file__)
R, F, FLAG = vvc.RESET_LABEL, vvc.FULLSCREEN_LABEL, vvc.FLAG_LABEL

GOOD_RESET = {
    "movedTheta": 1.4,
    "movedPhi": 0.9,
    "theta": 0.0,
    "phi": 1.3089969389957472,
    "bBefore": "0rad 1.3089969389957472rad 2.2m",
    "bAfter": "0rad 1.3089969389957472rad 2.2m",
}
STEP = {
    vvc.READY_JS: "ready",
    vvc.TOOLBAR_JS: "toolbar",
    vvc.RESET_JS: "reset",
    vvc.FULLSCREEN_JS: "fullscreen",
}


class FakePage:
    """Answers each step from `answers` (a value, or an exception to raise).

    Keys: ready, toolbar, reset, enter, exit. Fullscreen enter and exit share one JS function
    and are told apart by the state it is asked to wait for.
    """

    def __init__(self, goto_error: Exception | None = None, **answers):
        self.answers = {
            "ready": "ready",
            "toolbar": {"a": [R, F], "b": [R, F]},
            "reset": dict(GOOD_RESET),
            "enter": "ok",
            "exit": "ok",
            **answers,
        }
        self.goto_error = goto_error
        self.calls: list[tuple] = []

    def goto(self, url, **kw):
        self.calls.append(("goto", url, kw))
        if self.goto_error is not None:
            raise self.goto_error

    def evaluate(self, js, *arg):
        step = STEP[js]
        if step == "fullscreen":
            step = {"slot": "enter", "none": "exit"}[arg[0][1]]
        self.calls.append((step, *arg))
        answer = self.answers[step]
        if isinstance(answer, Exception):
            raise answer
        return answer


FS_ENTER = ("enter", [F, "slot", 5000])
FS_EXIT = ("exit", [F, "none", 5000])
GOTO = ("goto", "http://h/", {"wait_until": "networkidle", "timeout": 20000})
ALL_CALLS = [GOTO, ("ready",), ("toolbar",), ("reset", R), FS_ENTER, FS_EXIT]


# --------------------------------------------------------------------------- run_checks


def test_a_good_page_passes_after_every_step():
    page = FakePage()
    assert vvc.run_checks(page, "http://h") == []
    assert page.calls == ALL_CALLS


def test_the_internal_instance_flag_button_is_allowed():
    page = FakePage(toolbar={"a": [R, F, FLAG], "b": [R, F, FLAG]})
    assert vvc.run_checks(page, "http://h") == []


def test_a_slot_with_two_buttons_but_not_reset_and_fullscreen_fails():
    """The old count-only check passed any two buttons; the labels are what is promised."""
    page = FakePage(toolbar={"a": [F, F], "b": [R, F]})
    assert vvc.run_checks(page, "http://h") == [
        "slot A toolbar: expected one 'Reset view' and one 'Fullscreen' .viewer-ctl "
        "(plus at most one curator flag), got ['Fullscreen', 'Fullscreen']"
    ]


def test_a_pair_that_is_not_mesh_skips_without_further_steps():
    page = FakePage(ready="not-mesh-pair")
    assert vvc.run_checks(page, "http://h") is None
    assert page.calls == [GOTO, ("ready",)]


def test_a_load_timeout_is_reported_and_the_checks_still_run():
    page = FakePage(ready="load-timeout")
    assert vvc.run_checks(page, "http://h") == ["model-viewers not loaded: load-timeout"]
    assert page.calls == ALL_CALLS


def test_an_unreachable_app_is_one_failure_and_nothing_else_is_tried():
    page = FakePage(goto_error=TimeoutError("net::ERR_CONNECTION_REFUSED"))
    assert vvc.run_checks(page, "http://h") == [
        "could not load http://h/: TimeoutError: net::ERR_CONNECTION_REFUSED"
    ]
    assert page.calls == [GOTO]


def test_a_raising_step_is_that_steps_failure_and_the_rest_still_run():
    page = FakePage(reset=RuntimeError("Page.evaluate: TypeError: x is null"))
    assert vvc.run_checks(page, "http://h") == [
        "Reset raised RuntimeError: Page.evaluate: TypeError: x is null"
    ]
    assert page.calls == ALL_CALLS


def test_a_missing_reset_button_is_named():
    page = FakePage(toolbar={"a": [F], "b": [R, F]}, reset={"missing": "button"})
    assert vvc.run_checks(page, "http://h") == [
        "slot A toolbar: expected one 'Reset view' and one 'Fullscreen' .viewer-ctl "
        "(plus at most one curator flag), got ['Fullscreen']",
        "Reset not checked: #slot-a has no 'Reset view' button",
    ]
    assert page.calls == ALL_CALLS


def test_a_missing_model_viewer_is_named():
    page = FakePage(reset={"missing": "model-viewer"})
    assert vvc.run_checks(page, "http://h") == [
        "Reset not checked: #slot-a or #slot-b has no model-viewer"
    ]


def test_a_slot_missing_from_the_page_fails_its_toolbar():
    page = FakePage(toolbar={"a": [R, F], "b": None})
    assert vvc.run_checks(page, "http://h") == [
        "slot B toolbar: expected one 'Reset view' and one 'Fullscreen' .viewer-ctl "
        "(plus at most one curator flag), got []"
    ]


@pytest.mark.parametrize(
    ("enter", "expected"),
    [
        ("timeout", ["Fullscreen did not enter on #slot-a (timeout)"]),
        ("error", ["Fullscreen did not enter on #slot-a (error)"]),
        ("changed", ["Fullscreen did not enter on #slot-a (changed)"]),
        ("no-button", ["Fullscreen not checked: #slot-a has no 'Fullscreen' button"]),
        (RuntimeError("closed"), ["Fullscreen enter raised RuntimeError: closed"]),
    ],
)
def test_a_failed_enter_is_reported_once_and_exit_is_not_clicked(enter, expected):
    """A second click after a failed enter would toggle the page INTO fullscreen."""
    page = FakePage(enter=enter)
    assert vvc.run_checks(page, "http://h") == expected
    assert page.calls == ALL_CALLS[:-1]


@pytest.mark.parametrize(
    ("exit_", "expected"),
    [
        ("ok", []),
        ("timeout", ["Fullscreen did not exit (timeout)"]),
        ("changed", ["Fullscreen did not exit (changed)"]),
        (RuntimeError("closed"), ["Fullscreen exit raised RuntimeError: closed"]),
    ],
)
def test_exit_is_checked_after_a_real_enter(exit_, expected):
    page = FakePage(exit=exit_)
    assert vvc.run_checks(page, "http://h") == expected
    assert page.calls == ALL_CALLS


def test_failures_from_every_step_are_all_reported_in_order():
    page = FakePage(
        ready="load-timeout",
        toolbar={"a": [R], "b": []},
        reset={**GOOD_RESET, "theta": 1.0},
        enter="timeout",
    )
    assert vvc.run_checks(page, "http://h") == [
        "model-viewers not loaded: load-timeout",
        "slot A toolbar: expected one 'Reset view' and one 'Fullscreen' .viewer-ctl "
        "(plus at most one curator flag), got ['Reset view']",
        "slot B toolbar: expected one 'Reset view' and one 'Fullscreen' .viewer-ctl "
        "(plus at most one curator flag), got []",
        "Reset did not restore default framing: theta=1.0 phi=1.3089969389957472",
        "Fullscreen did not enter on #slot-a (timeout)",
    ]


# --------------------------------------------------------------------------- toolbar_problem


@pytest.mark.parametrize(
    ("labels", "ok"),
    [
        ([R, F], True),
        ([F, R], True),
        ([R, F, FLAG], True),
        ([FLAG, F, R], True),
        ([], False),
        (None, False),
        ([R], False),
        ([F], False),
        ([R, R, F], False),
        ([R, F, F], False),
        ([R, F, FLAG, FLAG], False),
        ([R, F, None], False),
        ([R, F, "Share"], False),
        ([R, F, ""], False),
        (["reset view", F], False),
    ],
)
def test_toolbar_problem_table(labels, ok):
    problem = vvc.toolbar_problem("A", labels)
    if ok:
        assert problem is None
    else:
        assert problem == (
            "slot A toolbar: expected one 'Reset view' and one 'Fullscreen' .viewer-ctl "
            f"(plus at most one curator flag), got {list(labels or [])}"
        )


LABELS = st.lists(st.sampled_from([R, F, FLAG, None, "", "Share", "Reset"]), max_size=6)


@settings(derandomize=True, max_examples=300)
@given(LABELS)
def test_toolbar_passes_exactly_when_reset_and_fullscreen_are_there_once(labels):
    c = Counter(labels)
    expected = c[R] == 1 and c[F] == 1 and c[FLAG] <= 1 and set(c) <= {R, F, FLAG}
    assert (vvc.toolbar_problem("B", labels) is None) is expected


@settings(derandomize=True, max_examples=200)
@given(LABELS, st.randoms(use_true_random=False))
def test_toolbar_verdict_does_not_depend_on_button_order(labels, rnd):
    shuffled = list(labels)
    rnd.shuffle(shuffled)
    assert (vvc.toolbar_problem("A", labels) is None) == (
        vvc.toolbar_problem("A", shuffled) is None
    )


# --------------------------------------------------------------------------- reset_problems


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, []),
        ({"theta": 0.05}, []),
        ({"theta": -0.05}, []),
        (
            {"theta": 0.0500001},
            ["Reset did not restore default framing: theta=0.0500001 phi=1.309"],
        ),
        ({"phi": 1.35}, []),
        ({"phi": 1.36}, ["Reset did not restore default framing: theta=0.0 phi=1.36"]),
        ({"phi": 1.25}, ["Reset did not restore default framing: theta=0.0 phi=1.25"]),
        ({"movedTheta": 0.1}, []),
        (
            {"movedTheta": 0.0999},
            [
                "precondition failed: camera did not leave default before Reset (theta=0.0999, phi=0.9)"
            ],
        ),
        (
            {"movedPhi": 1.309 - 0.0999},
            [
                "precondition failed: camera did not leave default before Reset "
                f"(theta=1.4, phi={1.309 - 0.0999})"
            ],
        ),
        (
            {"bAfter": "0rad 1.309rad 2m"},
            [
                "Reset on A propagated to B (should not): before=0rad 1.309rad 2.2m after=0rad 1.309rad 2m"
            ],
        ),
    ],
)
def test_reset_problems_boundaries(change, expected):
    reading = {
        "movedTheta": 1.4,
        "movedPhi": 0.9,
        "theta": 0.0,
        "phi": 1.309,
        "bBefore": "0rad 1.309rad 2.2m",
        "bAfter": "0rad 1.309rad 2.2m",
        **change,
    }
    assert vvc.reset_problems(reading) == expected


ANGLE = st.floats(min_value=-7, max_value=7, allow_nan=False)


@settings(derandomize=True, max_examples=300)
@given(ANGLE, ANGLE, ANGLE, ANGLE, st.booleans())
def test_reset_problems_matches_each_tolerance(moved_theta, moved_phi, theta, phi, b_moved):
    reading = {
        "movedTheta": moved_theta,
        "movedPhi": moved_phi,
        "theta": theta,
        "phi": phi,
        "bBefore": "b0",
        "bAfter": "b1" if b_moved else "b0",
    }
    fails = vvc.reset_problems(reading)
    moved = abs(moved_theta) >= 0.1 and abs(moved_phi - 1.309) >= 0.1
    reset = abs(theta) <= 0.05 and abs(phi - 1.309) <= 0.05
    assert [f.split(":")[0] for f in fails] == (
        ([] if moved else ["precondition failed"])
        + ([] if reset else ["Reset did not restore default framing"])
        + (["Reset on A propagated to B (should not)"] if b_moved else [])
    )


# --------------------------------------------------------------------------- step isolation

OUTCOMES = {
    "ready": st.sampled_from(["ready", "load-timeout", RuntimeError("r")]),
    "toolbar": st.sampled_from(
        [{"a": [R, F], "b": [R, F]}, {"a": [R, F, FLAG], "b": [F]}, RuntimeError("t")]
    ),
    "reset": st.sampled_from(
        [GOOD_RESET, {**GOOD_RESET, "phi": 0.2}, {"missing": "button"}, RuntimeError("s")]
    ),
    "enter": st.sampled_from(["ok", "timeout", "no-button", RuntimeError("e")]),
    "exit": st.sampled_from(["ok", "timeout", RuntimeError("x")]),
}


@settings(derandomize=True, max_examples=300)
@given(st.fixed_dictionaries(OUTCOMES))
def test_no_step_can_stop_a_later_one(outcomes):
    """Whatever each step does, every later step is still tried and the run still reports."""
    page = FakePage(**outcomes)
    fails = vvc.run_checks(page, "http://h")
    expected_calls = ALL_CALLS if outcomes["enter"] == "ok" else ALL_CALLS[:-1]
    assert page.calls == expected_calls
    good = (
        outcomes["ready"] == "ready"
        and outcomes["toolbar"] == {"a": [R, F], "b": [R, F]}
        and outcomes["reset"] == GOOD_RESET
        and outcomes["enter"] == "ok"
        and outcomes["exit"] == "ok"
    )
    assert (fails == []) is good
    attempted = ["ready", "toolbar", "reset", "enter"] + (
        ["exit"] if outcomes["enter"] == "ok" else []
    )
    raised = [step for step in attempted if isinstance(outcomes[step], Exception)]
    assert sum(" raised RuntimeError: " in f for f in fails) == len(raised)


# --------------------------------------------------------------------------- main / __main__


class FakeBrowser:
    def __init__(self, page):
        self.page = page
        self.closed = False
        self.new_page_kw = None

    def new_page(self, **kw):
        self.new_page_kw = kw
        return self.page

    def close(self):
        self.closed = True


def _fake_playwright(monkeypatch, page) -> dict:
    """Install a `playwright.sync_api` whose browser serves `page`; returns what it saw."""
    seen: dict = {"browser": FakeBrowser(page), "exited": False}

    class Chromium:
        def launch(self, **kw):
            seen["launch_kw"] = kw
            return seen["browser"]

    class Manager:
        def __enter__(self):
            return types.SimpleNamespace(chromium=Chromium())

        def __exit__(self, *exc):
            seen["exited"] = True
            return False

    mod = types.ModuleType("playwright.sync_api")
    mod.sync_playwright = Manager
    monkeypatch.setitem(sys.modules, "playwright", types.ModuleType("playwright"))
    monkeypatch.setitem(sys.modules, "playwright.sync_api", mod)
    return seen


@pytest.mark.parametrize(
    ("page", "code", "out"),
    [
        (FakePage(), 0, "FAILURES: NONE — viewer-controls checks pass\n"),
        (
            FakePage(ready="not-mesh-pair"),
            0,
            "SKIP: current pair is not GLB/GLB — reload to get a mesh pair\n",
        ),
        (
            FakePage(enter="timeout"),
            1,
            "FAILURES: ['Fullscreen did not enter on #slot-a (timeout)']\n",
        ),
    ],
)
def test_main_reports_and_closes_the_browser(monkeypatch, capsys, page, code, out):
    seen = _fake_playwright(monkeypatch, page)
    assert vvc.main("http://h") == code
    assert capsys.readouterr().out == out
    assert seen["launch_kw"] == {"args": ["--no-sandbox"]}
    assert seen["browser"].new_page_kw == {"viewport": {"width": 1440, "height": 1000}}
    assert seen["browser"].closed and seen["exited"]
    assert page.calls[0] == GOTO


def test_main_closes_the_browser_when_a_check_crashes(monkeypatch):
    seen = _fake_playwright(monkeypatch, FakePage())

    def boom(page, base):
        raise KeyError("bug")

    monkeypatch.setattr(vvc, "run_checks", boom)
    with pytest.raises(KeyError):
        vvc.main("http://h")
    assert seen["browser"].closed and seen["exited"]


def test_main_defaults_to_the_documented_port(monkeypatch, capsys):
    page = FakePage()
    _fake_playwright(monkeypatch, page)
    assert vvc.main() == 0
    assert page.calls[0][1] == "http://127.0.0.1:8099/"


def test_running_the_file_exits_with_mains_status(monkeypatch):
    page = FakePage(reset={**GOOD_RESET, "bAfter": "moved"})
    _fake_playwright(monkeypatch, page)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code == 1
    assert out.getvalue() == (
        "FAILURES: ['Reset on A propagated to B (should not): before="
        "0rad 1.3089969389957472rad 2.2m after=moved']\n"
    )


def test_importing_the_module_starts_no_browser(monkeypatch):
    """Importing used to launch Chromium and call sys.exit at import time."""
    mod = types.ModuleType("playwright.sync_api")

    def refuse(*a, **kw):
        raise AssertionError("import must not start Playwright")

    mod.sync_playwright = refuse
    monkeypatch.setitem(sys.modules, "playwright.sync_api", mod)
    ns = runpy.run_path(str(SCRIPT), run_name="not_main")
    assert ns["BASE"] == "http://127.0.0.1:8099"
