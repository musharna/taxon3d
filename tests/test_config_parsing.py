"""Regression tests for app.config's per-kind parsers, beyond the audit's own xfails.

The 2026-12-19 fix replaced each variable's ad-hoc parse with one parser per kind (switch,
number, enumerated choice, path). tests/test_audit_config.py holds the audit's cases; these
cover the siblings the same causes reached that no audit test named. Each was seen failing on
the code before the fix, and each sits beside a positive control.
"""

from __future__ import annotations

import pytest

from tests.test_audit_config import DATA, DEFAULTS, PUBLIC, _load

# The switches whose default is ON in the configuration given: an unrecognised spelling must
# not turn them off. (A default-off switch reads an unknown spelling as off either way, which
# tests/test_audit_config.py pins with "2" and "y".)
DEFAULT_ON = [
    ("BIO3D_COOKIE_SECURE", "COOKIE_SECURE", PUBLIC),
    ("BIO3D_INTERNAL_PAGES", "INTERNAL_PAGES_ENABLED", {}),
]


@pytest.mark.parametrize(("var", "attr", "env"), DEFAULT_ON, ids=[r[0] for r in DEFAULT_ON])
def test_an_unrecognised_spelling_leaves_a_default_on_switch_on(monkeypatch, var, attr, env):
    # positive control: the switch is on by default here, and a recognised "off" turns it off
    assert getattr(_load(monkeypatch, env), attr) is True
    assert getattr(_load(monkeypatch, {**env, var: " No "}), attr) is False
    assert getattr(_load(monkeypatch, {**env, var: "on"}), attr) is True


def test_a_blank_db_path_is_treated_as_unset(monkeypatch):
    # positive control: a real value is used as given
    assert _load(monkeypatch, {"BIO3D_DB_PATH": "/srv/x.db"}).DB_PATH.as_posix() == "/srv/x.db"
    cfg = _load(monkeypatch, {"BIO3D_DB_PATH": ""})
    assert (cfg.DB_PATH, cfg.DATABASE_URL) == (DATA / "arena.db", DEFAULTS["DATABASE_URL"])


@pytest.mark.parametrize(
    ("var", "attr"),
    [("BIO3D_CAPTCHA_PROVIDER", "CAPTCHA_PROVIDER"), ("BIO3D_STORAGE_BACKEND", "STORAGE_BACKEND")],
)
def test_an_unknown_choice_is_refused_even_when_its_feature_is_off(monkeypatch, var, attr):
    # positive control: unset, each takes its documented default
    assert getattr(_load(monkeypatch), attr) == DEFAULTS[attr]
    with pytest.raises(ValueError) as exc:
        _load(monkeypatch, {var: "other"})
    assert str(exc.value).startswith(f"{var} must be one of ")
    assert str(exc.value).endswith(", got 'other'")
