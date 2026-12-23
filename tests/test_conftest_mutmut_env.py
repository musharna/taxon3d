"""The mutation run's environment, as the processes the tests start inherit it."""

import os

import pytest

import conftest


def test_the_stats_marker_is_not_inherited_by_child_processes(monkeypatch):
    monkeypatch.setenv("MUTANT_UNDER_TEST", "stats")
    conftest.pytest_configure(None)
    assert "MUTANT_UNDER_TEST" not in os.environ


@pytest.mark.parametrize("name", ["app.auth.x_exchange_code__mutmut_1", "fail", ""])
def test_a_named_mutant_still_reaches_child_processes(monkeypatch, name):
    monkeypatch.setenv("MUTANT_UNDER_TEST", name)
    conftest.pytest_configure(None)
    assert os.environ["MUTANT_UNDER_TEST"] == name
