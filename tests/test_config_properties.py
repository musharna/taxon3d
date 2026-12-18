"""Property and table-driven tests for app.config's invariants.

Hypothesis runs derandomized with no example database, as tests/test_property_fuzz.py does, so
a run is the same run every time. Module-level settings are read once at import, so the tests
that check them set the environment and reload the module, and the autouse fixture reloads it
again from the real environment afterwards.
"""

from __future__ import annotations

import importlib
import os
from contextlib import contextmanager
from urllib.parse import unquote

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy.engine import make_url

from app import config

PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
RELOADS = settings(PROPS, max_examples=40)

PUBLIC = {"BIO3D_RECON_SCORER_URL": "", "BIO3D_ADMIN_TOKEN": "a-real-secret"}
INTERNAL = {"BIO3D_RECON_SCORER_URL": "http://127.0.0.1:8800"}


@pytest.fixture(autouse=True)
def _restore_config():
    yield
    importlib.reload(config)


@contextmanager
def _env(**values: str | None):
    """Set (str) or unset (None) env vars for one block, restoring them afterwards. Hypothesis
    runs many examples inside one test call, so monkeypatch's per-test undo is too coarse."""
    saved = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --- is_safe_test_db_target -----------------------------------------------------------------

USER = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", max_size=8)
HOST = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789.-", min_size=1, max_size=10)
# Random text almost never spells a marker, so half the draws splice one in.
MARKER = st.sampled_from(["", "_test_", ".tests", "-test", "/tmp/", ":memory:", "bio3d_test_"])


def _with_marker(text: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    return st.builds(lambda a, m, b: a + m + b, text, MARKER, text)


# SQLAlchemy reads a password as `[^@]*`; anything else may appear in it.
PASSWORD = _with_marker(st.text(max_size=8)).filter(lambda s: "@" not in s)
QUERY = _with_marker(st.text(max_size=12))
# a database name/path SQLAlchemy reads up to the first '?'
DATABASE = st.text(max_size=16).filter(lambda s: "?" not in s)
SCHEME = st.sampled_from(["postgresql", "postgresql+psycopg", "postgres", "sqlite", "mysql"])


@PROPS
@given(SCHEME, USER, PASSWORD, HOST, DATABASE)
def test_a_password_never_decides_whether_a_db_is_throwaway(scheme, user, pw, host, db):
    with_pw = f"{scheme}://{user}:{pw}@{host}/{db}"
    without = f"{scheme}://{user}@{host}/{db}"
    # SQLAlchemy reads the generated URL with this password (percent-decoded), host and database
    url = make_url(with_pw)
    assert (url.password, url.host, url.database) == (unquote(pw), host, db)
    assert config.is_safe_test_db_target(with_pw) is config.is_safe_test_db_target(without)


@PROPS
@given(SCHEME, USER, HOST, DATABASE, QUERY)
def test_a_query_string_never_decides_whether_a_db_is_throwaway(scheme, user, host, db, query):
    base = f"{scheme}://{user}@{host}/{db}"
    assert config.is_safe_test_db_target(f"{base}?{query}") is config.is_safe_test_db_target(base)


@PROPS
@given(SCHEME, USER, PASSWORD, HOST, QUERY)
def test_a_throwaway_database_passes_whatever_the_credentials_and_query(
    scheme, user, pw, host, query
):
    for db in ("bio3d_test_1", "test", "tests", "tmp/x/test.db", ":memory:"):
        assert config.is_safe_test_db_target(f"{scheme}://{user}:{pw}@{host}/{db}?{query}")


@PROPS
@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8))
def test_test_counts_only_as_a_whole_path_token(word):
    expected = word in ("test", "tests", "tmp")  # "/tmp/" is the temp-directory marker
    assert config.is_safe_test_db_target(f"/srv/{word}/arena.db") is expected
    assert config.is_safe_test_db_target(f"sqlite:////srv/{word}/arena.db") is expected
    assert config.is_safe_test_db_target(f"postgresql://u:p@h/{word}") is (
        word in ("test", "tests")
    )


@PROPS
@given(st.text(max_size=30))
def test_anything_under_tmp_is_throwaway_and_the_answer_is_a_bool(rest):
    assert config.is_safe_test_db_target("/tmp/" + rest) is True
    assert config.is_safe_test_db_target(rest) in (True, False)


@pytest.mark.parametrize("value", [None, ""])
def test_unset_is_safe(value):
    assert config.is_safe_test_db_target(value) is True


# --- normalize_database_url ------------------------------------------------------------------


@PROPS
@given(st.sampled_from(["postgresql://", "postgres://"]), st.text(max_size=30))
def test_a_bare_postgres_url_is_pointed_at_psycopg_and_nothing_else_changes(prefix, rest):
    assert config.normalize_database_url(prefix + rest) == "postgresql+psycopg://" + rest


@PROPS
@given(st.text(max_size=40))
def test_a_non_bare_postgres_url_is_returned_unchanged(url):
    if url.startswith(("postgresql://", "postgres://")):
        url = "x" + url
    assert config.normalize_database_url(url) == url


@PROPS
@given(st.sampled_from(["postgresql://", "postgres://"]), USER, PASSWORD, HOST, DATABASE)
def test_a_normalized_provider_url_names_the_installed_driver(prefix, user, pw, host, db):
    url = make_url(config.normalize_database_url(f"{prefix}{user}:{pw}@{host}/{db}"))
    assert url.drivername == "postgresql+psycopg"
    assert (url.password, url.host, url.database) == (unquote(pw), host, db)


# --- _valid_semantic_mode / hf_dataset_url ---------------------------------------------------


@PROPS
@given(st.one_of(st.sampled_from(["off", "advisory", "gate"]), st.text(max_size=12)))
def test_valid_semantic_mode_returns_a_known_mode_and_names_any_other(mode):
    if mode in ("off", "advisory", "gate"):
        assert config._valid_semantic_mode(mode) == mode
    else:
        with pytest.raises(ValueError) as exc:
            config._valid_semantic_mode(mode)
        assert str(exc.value).endswith(f"got {mode!r}")


@PROPS
@given(st.text(max_size=20))
def test_hf_dataset_url_is_empty_exactly_when_no_repo_is_set(repo):
    saved = config.HF_DATASET_REPO
    try:
        config.HF_DATASET_REPO = repo
        url = config.hf_dataset_url()
    finally:
        config.HF_DATASET_REPO = saved
    assert url == (f"https://huggingface.co/datasets/{repo}" if repo else "")


@pytest.mark.parametrize(
    ("env", "repo", "url"),
    [
        (None, "", ""),
        ("", "", ""),
        ("  /owner/name/ ", "owner/name", "https://huggingface.co/datasets/owner/name"),
        ("owner/name", "owner/name", "https://huggingface.co/datasets/owner/name"),
    ],
)
def test_hf_dataset_repo_is_trimmed_at_import(env, repo, url):
    with _env(BIO3D_HF_DATASET_REPO=env):
        cfg = importlib.reload(config)
    assert (cfg.HF_DATASET_REPO, cfg.hf_dataset_url()) == (repo, url)


# --- PUBLIC_BASE_URL guard (reloads) ---------------------------------------------------------


@RELOADS
@given(
    st.text(alphabet=" \t\n", max_size=3),
    st.sampled_from(["", "/", "//", "http://127.0.0.1:8000", "http://127.0.0.1:8000/"]),
    st.text(alphabet=" \t\n", max_size=3),
)
def test_a_public_deploy_refuses_an_empty_or_localhost_base_url_however_padded(lead, core, tail):
    # Only padding around nothing, slashes or the dev default; a value with text between its
    # slashes (`/ /`, `localhost`) is not checked for being an origin at all, which is listed
    # for the owner rather than changed here.
    with _env(**PUBLIC, BIO3D_PUBLIC_BASE_URL=lead + core + tail), pytest.raises(RuntimeError):
        importlib.reload(config)


@RELOADS
@given(
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789.-", min_size=1, max_size=12),
    st.text(alphabet=" \t\n", max_size=2),
    st.text(alphabet="/", max_size=3),
)
def test_a_public_deploy_keeps_a_real_origin_trimmed(host, pad, slashes):
    with _env(**PUBLIC, BIO3D_PUBLIC_BASE_URL=f"{pad}https://{host}{slashes}{pad}"):
        cfg = importlib.reload(config)
    assert cfg.PUBLIC_BASE_URL == f"https://{host}"
    assert cfg.COOKIE_SECURE is True


# --- boolean and list settings (table-driven) -----------------------------------------------


@pytest.mark.parametrize(
    ("deploy", "base", "cookie_env", "expected"),
    [
        # no override: the public deploy is Secure whatever the URL says
        (PUBLIC, "http://arena.example", None, True),
        # no override: an internal instance follows its base URL's scheme
        (INTERNAL, "https://arena.example", None, True),
        (INTERNAL, "http://arena.example", None, False),
        # an explicit setting wins in both directions, case- and space-insensitively
        (PUBLIC, "https://arena.example", "false", False),
        (PUBLIC, "https://arena.example", " FALSE ", False),
        (INTERNAL, "http://arena.example", "1", True),
        (INTERNAL, "http://arena.example", " Yes ", True),
        (INTERNAL, "http://arena.example", "on", False),  # not one of 1/true/yes
        # set but blank is not an override
        (INTERNAL, "https://arena.example", "   ", True),
    ],
)
def test_cookie_secure(deploy, base, cookie_env, expected):
    with _env(**deploy, BIO3D_PUBLIC_BASE_URL=base, BIO3D_COOKIE_SECURE=cookie_env):
        cfg = importlib.reload(config)
    assert cfg.COOKIE_SECURE is expected


@pytest.mark.parametrize(
    ("deploy", "pages_env", "expected"),
    [
        (INTERNAL, None, True),
        (PUBLIC, None, False),
        (PUBLIC, " TRUE ", True),
        (INTERNAL, "false", False),
        (INTERNAL, "no", False),
        (PUBLIC, "", False),  # blank falls back to the deploy signal
    ],
)
def test_internal_pages_follow_the_deploy_unless_overridden(deploy, pages_env, expected):
    env = {**deploy, "BIO3D_PUBLIC_BASE_URL": "https://arena.example"}
    with _env(**env, BIO3D_INTERNAL_PAGES=pages_env):
        cfg = importlib.reload(config)
    assert (cfg.INTERNAL_PAGES_ENABLED, cfg.SCORING_ENABLED) == (expected, deploy is INTERNAL)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, frozenset({"internal"})),
        ("", frozenset()),
        (" , ,", frozenset()),
        (" a , b,,a ", frozenset({"a", "b"})),
    ],
)
def test_excluded_cohorts_are_a_trimmed_set_and_blank_means_none(raw, expected):
    with _env(BIO3D_EXCLUDED_COHORTS=raw):
        cfg = importlib.reload(config)
    assert cfg.EXCLUDED_COHORTS == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, "gate"), ("GATE", "gate"), ("Advisory", "advisory"), ("off", "off")],
)
def test_semantic_mode_is_read_case_insensitively(raw, expected):
    with _env(BIO3D_SEMANTIC_ADMISSIBILITY_MODE=raw):
        cfg = importlib.reload(config)
    assert cfg.SEMANTIC_ADMISSIBILITY_MODE == expected


def test_an_unknown_semantic_mode_fails_at_import():
    with _env(BIO3D_SEMANTIC_ADMISSIBILITY_MODE="gated"), pytest.raises(ValueError, match="gated"):
        importlib.reload(config)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("postgres://u:p@h/d", "postgresql+psycopg://u:p@h/d"),
        ("postgresql+psycopg2://u:p@h/d", "postgresql+psycopg2://u:p@h/d"),
    ],
)
def test_database_url_is_normalized_at_import(raw, expected):
    with _env(BIO3D_DATABASE_URL=raw):
        cfg = importlib.reload(config)
    assert cfg.DATABASE_URL == expected


# --- the other two boot guards (table-driven) -----------------------------------------------


@pytest.mark.parametrize(
    ("deploy", "token", "refused", "expected"),
    [
        (PUBLIC, None, True, None),
        (PUBLIC, "  ", True, None),
        (PUBLIC, " changeme-admin-token ", True, None),
        (PUBLIC, " s3cret ", False, "s3cret"),
        (INTERNAL, None, False, "changeme-admin-token"),
        (INTERNAL, " ", False, "changeme-admin-token"),
        (INTERNAL, "s3cret", False, "s3cret"),
    ],
)
def test_admin_token(deploy, token, refused, expected):
    env = {**deploy, "BIO3D_PUBLIC_BASE_URL": "https://arena.example", "BIO3D_ADMIN_TOKEN": token}
    with _env(**env):
        if refused:
            with pytest.raises(RuntimeError, match="BIO3D_ADMIN_TOKEN"):
                importlib.reload(config)
            return
        cfg = importlib.reload(config)
    assert cfg.ADMIN_TOKEN == expected


@pytest.mark.parametrize(
    ("required", "site", "secret", "refused"),
    [
        ("true", "site", "secret", False),
        ("true", " ", "secret", True),
        ("YES", "site", None, True),
        ("1", None, None, True),
        ("false", None, None, False),
        (None, None, None, False),
    ],
)
def test_captcha_switch_needs_both_keys(required, site, secret, refused):
    with _env(
        BIO3D_REQUIRE_CAPTCHA=required,
        BIO3D_CAPTCHA_SITE_KEY=site,
        BIO3D_CAPTCHA_SECRET=secret,
    ):
        if refused:
            with pytest.raises(RuntimeError, match="BIO3D_CAPTCHA_SITE_KEY"):
                importlib.reload(config)
            return
        cfg = importlib.reload(config)
    assert cfg.REQUIRE_CAPTCHA is (required in ("true", "YES", "1"))
