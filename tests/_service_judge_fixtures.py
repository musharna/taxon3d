"""Shared set-up for the VLM-judge board tests in `tests/test_service_*_exact.py` (#195).

`plain_config` pins every config value the judge boards read, so a test's numbers do not move
with an environment variable or a new entry in a hidden-generator list. Each test file declares
its own `db` fixture on `tests/_service_db.new_db()`.
"""

from __future__ import annotations

from app import config, judge


def plain_config(monkeypatch) -> None:
    monkeypatch.setattr(config, "APP_HIDDEN_GENERATOR_SLUGS", frozenset({"hid"}))
    monkeypatch.setattr(config, "APP_HIDDEN_SOURCES", frozenset())
    monkeypatch.setattr(config, "APP_HIDDEN_PARADIGMS", frozenset())
    monkeypatch.setattr(config, "BT_BOOTSTRAP", 17)
    monkeypatch.setattr(config, "JUDGE_PRIOR_FRAC", 0.375)
    monkeypatch.setattr(config, "JUDGE_PRIOR_FLOOR", 0.625)
    monkeypatch.setattr(judge, "JUDGE_MODEL", "default-judge")
