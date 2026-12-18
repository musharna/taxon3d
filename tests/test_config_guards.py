"""Regression tests for two app.config guards whose predicates could not see what they guard.

1. The public-deploy guard on BIO3D_PUBLIC_BASE_URL compared the value with the localhost
   default only, so a value that was SET but empty ("", whitespace, or "/", which `rstrip("/")`
   turns into "") passed it. README promises that a public deploy "refuses to start" without a
   base URL; this one booted and advertised relative share cards, canonical links, sitemap
   entries and an OAuth `redirect_uri` of "/auth/callback".
2. `is_safe_test_db_target` matched its throwaway markers against the whole URL, so a password
   (`postgresql://arena:my_test_pw@prod/study`) or a query parameter (`?sslrootcert=/tmp/ca.pem`)
   could declare a real database a disposable test target. Its docstring says a value is safe
   only when it is in memory or "clearly under a temp/test path"; neither is a path.

Every refusal sits beside a positive control that the valid input still passes.
"""

from __future__ import annotations

import importlib

import pytest

from app import config

PUBLIC = {"BIO3D_RECON_SCORER_URL": "", "BIO3D_ADMIN_TOKEN": "a-real-secret"}
INTERNAL = {"BIO3D_RECON_SCORER_URL": "http://127.0.0.1:8800"}


@pytest.fixture(autouse=True)
def _restore_config():
    """Reload config from the real environment after monkeypatch has undone each test's env."""
    yield
    importlib.reload(config)


def _reload(monkeypatch, env: dict[str, str]):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return importlib.reload(config)


# --- 1. public base URL --------------------------------------------------------------------


@pytest.mark.parametrize("value", ["", "   ", "/", "//", " / ", "\n", "  http://127.0.0.1:8000/ "])
def test_public_deploy_refuses_a_base_url_that_is_set_but_names_no_origin(monkeypatch, value):
    with pytest.raises(RuntimeError) as exc:
        _reload(monkeypatch, {**PUBLIC, "BIO3D_PUBLIC_BASE_URL": value})
    assert str(exc.value).startswith(
        "Refusing to start a PUBLIC deploy without a real public base URL. Set "
        "BIO3D_PUBLIC_BASE_URL to the https:// domain"
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://arena.example", "https://arena.example"),
        ("https://arena.example/", "https://arena.example"),
        (" https://arena.example/\n", "https://arena.example"),
    ],
)
def test_public_deploy_accepts_a_real_base_url_and_trims_it(monkeypatch, value, expected):
    cfg = _reload(monkeypatch, {**PUBLIC, "BIO3D_PUBLIC_BASE_URL": value})
    assert cfg.PUBLIC_BASE_URL == expected
    # the trimmed value is what every link is built from
    assert f"{cfg.PUBLIC_BASE_URL}/auth/callback" == f"{expected}/auth/callback"


def test_internal_deploy_keeps_an_empty_base_url_as_it_was(monkeypatch):
    # The guard is scoped to the public deploy; an internal instance is not refused and still
    # reads an empty base URL as "" (relative links), exactly as before.
    cfg = _reload(monkeypatch, {**INTERNAL, "BIO3D_PUBLIC_BASE_URL": ""})
    assert cfg.PUBLIC_BASE_URL == ""
    assert cfg.IS_PUBLIC_DEPLOY is False


# --- 2. is_safe_test_db_target --------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        # the password carries the marker; the database is a real one
        "postgresql://arena:my_test_pw@db.prod/bio3d_study",
        "postgresql://arena:s3cr.test.x@db.prod/bio3d_study",
        "postgresql://arena:x-tests-y@db.prod/bio3d_study",
        "postgresql://arena:p/tmp/x@db.prod/bio3d_study",
        "postgresql://arena:a:memory:b@db.prod/bio3d_study",
        "postgresql://arena:bio3d_test_pw@db.prod/bio3d_study",
        "postgresql+psycopg://:pw.test.x@db.prod/bio3d_study",
        # a query parameter carries the marker
        "postgresql://arena@db.prod/bio3d_study?sslrootcert=/tmp/root.crt",
        "postgresql://arena@/bio3d_study?host=/tmp/",
        "sqlite:////srv/bio3d/data/arena-prod.db?x=bio3d_test_1",
        "sqlite:////srv/bio3d/data/arena-prod.db?mode=ro&x=.test",
    ],
)
def test_credentials_and_query_parameters_never_mark_a_db_as_throwaway(value):
    assert config.is_safe_test_db_target(value) is False


@pytest.mark.parametrize(
    "value",
    [
        # the same URLs pointed at a throwaway database still pass
        "postgresql://arena:my_test_pw@db.prod/bio3d_test_x",
        "postgresql://arena:pw@localhost/test",
        # a database named "tests" is a whole test token once the query no longer abuts it
        "postgresql://arena:pw@localhost:5432/tests?sslmode=disable",
        "sqlite:////tmp/arena.db?mode=ro",
        "sqlite:///:memory:",
        "sqlite:///file::memory:?cache=shared",
        "sqlite:///./test_arena.db?timeout=5",
        # a plain path is not a URL: '?' and '@' in it are part of the path
        "/tmp/a?b/arena.db",
        "/home/u/scratch@x/tests/arena.db",
    ],
)
def test_a_throwaway_database_path_still_passes(value):
    assert config.is_safe_test_db_target(value) is True


def test_a_plain_path_is_read_whole():
    # No scheme, so nothing is cut off as credentials or a query: the marker after '@' or '?'
    # is part of the path and still counts, and a path without one is still refused.
    assert config.is_safe_test_db_target("/srv/data@x/tests/arena.db") is True
    assert config.is_safe_test_db_target("/srv/data?x/tmp/arena.db") is True
    assert config.is_safe_test_db_target("/srv/data@x/prod/arena.db") is False
    assert config.is_safe_test_db_target("/srv/data?x/prod/arena.db") is False
