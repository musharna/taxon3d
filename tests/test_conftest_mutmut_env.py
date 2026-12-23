"""`conftest.pytest_configure` in a mutmut run: what the environment and the process title hold."""

import os
import sys
from types import SimpleNamespace

import pytest

import conftest


@pytest.fixture
def calls(monkeypatch):
    """A mutmut run, with `setproctitle` recording its calls in order."""
    seen = []
    fake = SimpleNamespace(getproctitle=lambda: seen.append("get"), setproctitle=seen.append)
    monkeypatch.setitem(sys.modules, "mutmut", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "setproctitle", fake)
    return seen


def test_the_stats_marker_is_not_inherited_by_child_processes(monkeypatch, calls):
    monkeypatch.setenv("MUTANT_UNDER_TEST", "stats")
    conftest.pytest_configure(None)
    assert "MUTANT_UNDER_TEST" not in os.environ
    assert calls == ["get"]


@pytest.mark.parametrize("name", ["app.auth.x_exchange_code__mutmut_1", "fail", ""])
def test_a_named_mutant_reaches_child_processes_and_titles_its_worker(monkeypatch, calls, name):
    monkeypatch.setenv("MUTANT_UNDER_TEST", name)
    conftest.pytest_configure(None)
    assert os.environ["MUTANT_UNDER_TEST"] == name
    assert calls == (["get", f"mutmut: {name}"] if "__mutmut_" in name else ["get"])


def test_outside_a_mutmut_run_the_hook_does_nothing(monkeypatch, calls):
    monkeypatch.delitem(sys.modules, "mutmut")
    monkeypatch.setenv("MUTANT_UNDER_TEST", "stats")
    conftest.pytest_configure(None)
    assert os.environ["MUTANT_UNDER_TEST"] == "stats"
    assert calls == []


def test_no_generated_test_id_changes_when_mutmut_collects_again(request):
    """pytest escapes the backslashes of an `ids=` name once more per session in one process."""
    changing = [
        item.nodeid
        for item in request.session.items
        if "\\" in item.nodeid
        and any(mark.kwargs.get("ids") for mark in item.iter_markers("parametrize"))
    ]
    assert changing == []
