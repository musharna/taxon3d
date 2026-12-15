"""Configuration and environment audit: every key app.config exposes, every env var it reads.

app.config is read once at import, so most of what can go wrong (a default, a parse, a precedence
rule, a boot guard and its message) only happens during that import. These tests exec a FRESH
copy of app/config.py under a controlled environment instead of reloading the shared
`app.config`: nothing another module already captured is disturbed, and no test can leak a
half-configured module into the rest of the run. The repo's .env loader is replaced for each
load, so a developer's own .env cannot change what these tests see.

Nothing here reaches the network, a GPU, Blender or a subprocess: boto3, anthropic and the
captcha siteverify POST are all stand-ins.

Tests marked xfail(strict=True) reproduce a bug found by this audit. Each keeps a positive
control that the valid path works, and each will turn into an XPASS (a failure) once fixed.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import types
from pathlib import Path

import pytest

from app import config, envfile

REPO = Path(__file__).resolve().parent.parent
CONFIG_SRC = REPO / "app" / "config.py"
# Captured before any test patches it: _load swaps envfile.load_env_file for each probe.
_REAL_LOAD_ENV_FILE = envfile.load_env_file

PUBLIC = {
    "BIO3D_RECON_SCORER_URL": "",
    "BIO3D_ADMIN_TOKEN": "a-real-secret",
    "BIO3D_PUBLIC_BASE_URL": "https://arena.example",
}

ADMIN_TOKEN_ERROR = (
    "Refusing to start a PUBLIC deploy without a real admin token. "
    "Set BIO3D_ADMIN_TOKEN to a secret value (not the local default "
    "'changeme-admin-token'). A public deploy is one with an empty "
    "BIO3D_RECON_SCORER_URL; set that if this is meant to be the internal instance."
)
BASE_URL_ERROR = (
    "Refusing to start a PUBLIC deploy without a real public base URL. Set "
    "BIO3D_PUBLIC_BASE_URL to the https:// domain this instance is served on — it is "
    "what share cards, canonical links and the sitemap advertise. A public deploy is one "
    "with an empty BIO3D_RECON_SCORER_URL; set that if this is the internal instance."
)
_DEV = "http://127.0.0.1:8000"
CAPTCHA_ERROR = (
    "BIO3D_REQUIRE_CAPTCHA is on but the captcha is not configured. Set BOTH "
    "BIO3D_CAPTCHA_SITE_KEY (public, renders the widget) and BIO3D_CAPTCHA_SECRET "
    "(private, verifies the token), or leave BIO3D_REQUIRE_CAPTCHA unset."
)


def _load(monkeypatch, env: dict[str, str] | None = None, *, loader=None) -> types.ModuleType:
    """Exec a fresh app/config.py with ONLY `env` set among the BIO3D_* variables."""
    for key in list(os.environ):
        if key.startswith("BIO3D_"):
            monkeypatch.delenv(key)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    # config does `from .envfile import load_env_file` at exec time, so this is what it calls.
    monkeypatch.setattr(envfile, "load_env_file", loader or (lambda root, environ=None: []))
    spec = importlib.util.spec_from_file_location("app._audit_config_probe", CONFIG_SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _env_file_at(monkeypatch, root: Path, seen_roots: list | None = None):
    """A loader that runs the REAL load_env_file against `root` instead of the repo.

    It stages into a copy of the environment and applies what it loaded through monkeypatch, so
    the shell-wins rule is the real one and nothing the file sets outlives the test."""

    def load(repo_root, environ=None):
        if seen_roots is not None:
            seen_roots.append(repo_root)
        staged = dict(os.environ)
        loaded = _REAL_LOAD_ENV_FILE(root, staged)
        for key in loaded:
            monkeypatch.setenv(key, staged[key])
        return loaded

    return load


def _boot_error(monkeypatch, env: dict[str, str]) -> str:
    with pytest.raises(RuntimeError) as exc:
        _load(monkeypatch, env)
    return str(exc.value)


# --- every key and its default ---------------------------------------------------------------

DATA = REPO / "data"
DEFAULTS = {
    "ROOT": REPO,
    "DATA_DIR": DATA,
    "ASSET_DIR": DATA / "assets",
    "DB_PATH": DATA / "arena.db",
    "DATABASE_URL": f"sqlite:///{DATA / 'arena.db'}",
    "RECON_SCORER_URL": "http://127.0.0.1:8800",
    "IS_PUBLIC_DEPLOY": False,
    "ADMIN_TOKEN": "changeme-admin-token",
    "ELO_K": 32.0,
    "BT_BOOTSTRAP": 200,
    "BT_CLUSTER_LEVEL": "voter",
    "JUDGE_PRIOR_FRAC": 0.25,
    "JUDGE_PRIOR_FLOOR": 0.5,
    "VOTE_RATE_LIMIT": 60,
    "VOTE_RATE_WINDOW": 60.0,
    "IP_VOTE_RATE_LIMIT": 300,
    "SUBMIT_MAX_BYTES": 52_428_800,
    "SUBMIT_RATE_LIMIT": 5,
    "SUBMIT_MAX_PENDING": 5,
    "TRUST_FORWARDED_FOR": False,
    "BEHIND_CLOUDFLARE": False,
    "TRUST_FLY_CLIENT_IP": False,
    "GOLD_RATE": 0.1,
    "GOLD_DEADLINE": 8,
    "TRUST_THRESHOLD": 0.5,
    "EXCLUDED_COHORTS": frozenset({"internal"}),
    "REQUIRE_CAPTCHA": False,
    "CAPTCHA_PROVIDER": "turnstile",
    "CAPTCHA_SITE_KEY": "",
    "CAPTCHA_SECRET": "",
    "POOL_EXCLUDED_COMPLETENESS_CATEGORIES": {"isolated-organ", "fragment"},
    "FLAG_HIDE_THRESHOLD": 1,
    "SEMANTIC_ADMISSIBILITY_MODE": "gate",
    "HF_CLIENT_ID": "",
    "HF_CLIENT_SECRET": "",
    "HF_DATASET_REPO": "",
    "STUDY_COMPLETION_CODE": "",
    "STUDY_REQUIRED_VOTES": 15,
    "STUDY_COMPLETION_URL": "",
    "PUBLIC_BASE_URL": "http://127.0.0.1:8000",
    "SITE_NAME": "Taxon3D",
    "SITE_TAGLINE": (
        "A blind benchmark arena for 3D generative models of real organisms — vote on which "
        "reconstruction best matches the real thing."
    ),
    "OG_IMAGE_PATH": "/static/og-default.png",
    "GOOGLE_SITE_VERIFICATION": "",
    "BING_SITE_VERIFICATION": "",
    "INDEXNOW_KEY": "",
    "CF_ANALYTICS_TOKEN": "",
    "COOKIE_SECURE": False,
    "STORAGE_BACKEND": "local",
    "S3_BUCKET": "",
    "S3_PREFIX": "",
    "S3_PUBLIC_BASE_URL": "",
    "S3_PRESIGN_TTL": 3600,
    "DB_POOL_SIZE": 5,
    "DB_MAX_OVERFLOW": 10,
    "REDIS_URL": "",
    "SCORING_ENABLED": True,
    "INTERNAL_PAGES_ENABLED": True,
    "GT_BUNDLE_DIR": Path.home() / ".local/share/bio3d/gt_bundle_prod",
    "GT_ASSET_SUBDIR": "gt",
    "RELEASES_DIR": DATA / "releases",
    "INPUT_REFERENCE_EXEMPT_SLUGS": {"hordeum_vulgare"},
    "APP_HIDDEN_GENERATOR_SLUGS": frozenset(
        {"agrigen", "demeter", "helios", "trellis", "hunyuan3d"}
    ),
    "APP_HIDDEN_SOURCES": frozenset({"found:xfrog", "frontier:partcrafter"}),
    "APP_HIDDEN_PARADIGMS": frozenset({"retrieval", "procedural_expert", "capture_scan"}),
    "ARENA_VOTE_PARADIGMS": frozenset({"image_recon", "text_native", "procedural_llm", "agentic"}),
}


def test_every_public_key_has_the_documented_default_and_its_type(monkeypatch):
    cfg = _load(monkeypatch)
    keys = {k for k in vars(cfg) if k.isupper() and not k.startswith("_")}
    # A key added to config without a row here fails this, so the table cannot silently rot.
    assert keys == set(DEFAULTS)
    actual = {k: getattr(cfg, k) for k in DEFAULTS}
    assert actual == DEFAULTS
    # == alone lets 32 pass for 32.0 and a set pass for a frozenset; the type is part of the value.
    assert {k: type(v) for k, v in actual.items()} == {k: type(v) for k, v in DEFAULTS.items()}
    # positive control: the probe really does read the environment it was given
    assert _load(monkeypatch, {"BIO3D_ELO_K": "7"}).ELO_K == 7.0


# --- every env var, overridden ---------------------------------------------------------------

# (variable, raw value, attribute, parsed value). Every BIO3D_* name config.py reads must be here.
OVERRIDES = [
    ("BIO3D_DATA_DIR", "/srv/d", "DATA_DIR", Path("/srv/d")),
    ("BIO3D_DB_PATH", "/srv/x.db", "DB_PATH", Path("/srv/x.db")),
    ("BIO3D_DATABASE_URL", "postgres://u:p@h/db", "DATABASE_URL", "postgresql+psycopg://u:p@h/db"),
    ("BIO3D_RECON_SCORER_URL", "http://scorer:9", "RECON_SCORER_URL", "http://scorer:9"),
    ("BIO3D_ADMIN_TOKEN", "  padded  ", "ADMIN_TOKEN", "padded"),
    ("BIO3D_ELO_K", "16.5", "ELO_K", 16.5),
    ("BIO3D_BT_BOOTSTRAP", "7", "BT_BOOTSTRAP", 7),
    ("BIO3D_BT_CLUSTER_LEVEL", "ballot", "BT_CLUSTER_LEVEL", "ballot"),
    ("BIO3D_JUDGE_PRIOR_FRAC", "0.75", "JUDGE_PRIOR_FRAC", 0.75),
    ("BIO3D_JUDGE_PRIOR_FLOOR", "2", "JUDGE_PRIOR_FLOOR", 2.0),
    ("BIO3D_VOTE_RATE_LIMIT", "9", "VOTE_RATE_LIMIT", 9),
    ("BIO3D_VOTE_RATE_WINDOW", "2.5", "VOTE_RATE_WINDOW", 2.5),
    ("BIO3D_IP_VOTE_RATE_LIMIT", "11", "IP_VOTE_RATE_LIMIT", 11),
    ("BIO3D_SUBMIT_MAX_BYTES", "1024", "SUBMIT_MAX_BYTES", 1024),
    ("BIO3D_SUBMIT_RATE_LIMIT", "2", "SUBMIT_RATE_LIMIT", 2),
    ("BIO3D_SUBMIT_MAX_PENDING", "3", "SUBMIT_MAX_PENDING", 3),
    ("BIO3D_TRUST_FORWARDED_FOR", "YES", "TRUST_FORWARDED_FOR", True),
    ("BIO3D_BEHIND_CLOUDFLARE", "True", "BEHIND_CLOUDFLARE", True),
    ("BIO3D_TRUST_FLY_CLIENT_IP", "1", "TRUST_FLY_CLIENT_IP", True),
    ("BIO3D_GOLD_RATE", "0.4", "GOLD_RATE", 0.4),
    ("BIO3D_GOLD_DEADLINE", "3", "GOLD_DEADLINE", 3),
    ("BIO3D_TRUST_THRESHOLD", "0.9", "TRUST_THRESHOLD", 0.9),
    ("BIO3D_EXCLUDED_COHORTS", " internal , ,pilot ", "EXCLUDED_COHORTS", {"internal", "pilot"}),
    ("BIO3D_REQUIRE_CAPTCHA", "yes", "REQUIRE_CAPTCHA", True),  # loaded with both keys set
    ("BIO3D_CAPTCHA_PROVIDER", "HCaptcha", "CAPTCHA_PROVIDER", "hcaptcha"),
    ("BIO3D_CAPTCHA_SITE_KEY", " site ", "CAPTCHA_SITE_KEY", "site"),
    ("BIO3D_CAPTCHA_SECRET", " shh ", "CAPTCHA_SECRET", "shh"),
    (
        "BIO3D_POOL_EXCLUDED_COMPLETENESS_CATEGORIES",
        "fragment, ,partial",
        "POOL_EXCLUDED_COMPLETENESS_CATEGORIES",
        {"fragment", "partial"},
    ),
    ("BIO3D_FLAG_HIDE_THRESHOLD", "4", "FLAG_HIDE_THRESHOLD", 4),
    ("BIO3D_SEMANTIC_ADMISSIBILITY_MODE", "ADVISORY", "SEMANTIC_ADMISSIBILITY_MODE", "advisory"),
    ("BIO3D_HF_CLIENT_ID", "cid", "HF_CLIENT_ID", "cid"),
    ("BIO3D_HF_CLIENT_SECRET", "csec", "HF_CLIENT_SECRET", "csec"),
    ("BIO3D_HF_DATASET_REPO", " /owner/name/ ", "HF_DATASET_REPO", "owner/name"),
    ("BIO3D_STUDY_COMPLETION_CODE", " C0DE ", "STUDY_COMPLETION_CODE", "C0DE"),
    ("BIO3D_STUDY_REQUIRED_VOTES", "20", "STUDY_REQUIRED_VOTES", 20),
    (
        "BIO3D_STUDY_COMPLETION_URL",
        " https://p.example/?cc=C ",
        "STUDY_COMPLETION_URL",
        "https://p.example/?cc=C",
    ),
    (
        "BIO3D_PUBLIC_BASE_URL",
        "https://arena.example//",
        "PUBLIC_BASE_URL",
        "https://arena.example",
    ),
    ("BIO3D_OG_IMAGE", "/static/x.png", "OG_IMAGE_PATH", "/static/x.png"),
    ("BIO3D_GOOGLE_SITE_VERIFICATION", " g ", "GOOGLE_SITE_VERIFICATION", "g"),
    ("BIO3D_BING_SITE_VERIFICATION", " b ", "BING_SITE_VERIFICATION", "b"),
    ("BIO3D_INDEXNOW_KEY", " k-1 ", "INDEXNOW_KEY", "k-1"),
    ("BIO3D_CF_ANALYTICS_TOKEN", " t ", "CF_ANALYTICS_TOKEN", "t"),
    ("BIO3D_COOKIE_SECURE", " TRUE ", "COOKIE_SECURE", True),
    ("BIO3D_STORAGE_BACKEND", "S3", "STORAGE_BACKEND", "s3"),
    ("BIO3D_S3_BUCKET", "bkt", "S3_BUCKET", "bkt"),
    ("BIO3D_S3_PREFIX", "pre/", "S3_PREFIX", "pre/"),
    (
        "BIO3D_S3_PUBLIC_BASE_URL",
        "https://cdn.example",
        "S3_PUBLIC_BASE_URL",
        "https://cdn.example",
    ),
    ("BIO3D_S3_PRESIGN_TTL", "60", "S3_PRESIGN_TTL", 60),
    ("BIO3D_DB_POOL_SIZE", "2", "DB_POOL_SIZE", 2),
    ("BIO3D_DB_MAX_OVERFLOW", "0", "DB_MAX_OVERFLOW", 0),
    ("BIO3D_REDIS_URL", "redis://cache:6379/0", "REDIS_URL", "redis://cache:6379/0"),
    ("BIO3D_INTERNAL_PAGES", " No ", "INTERNAL_PAGES_ENABLED", False),
    ("BIO3D_GT_BUNDLE_DIR", "/srv/gt", "GT_BUNDLE_DIR", Path("/srv/gt")),
]


def test_the_override_table_names_every_variable_config_reads():
    read = set(re.findall(r'os\.environ\.get\(\s*"(BIO3D_[A-Z0-9_]+)"', CONFIG_SRC.read_text()))
    assert len(read) == 53
    assert {row[0] for row in OVERRIDES} == read
    # positive control: the scan sees a variable read through a multi-line call
    assert "BIO3D_CAPTCHA_PROVIDER" in read


@pytest.mark.parametrize(
    ("var", "raw", "attr", "expected"), OVERRIDES, ids=[r[0] for r in OVERRIDES]
)
def test_each_variable_is_parsed_into_its_key(monkeypatch, var, raw, attr, expected):
    default = DEFAULTS[attr]
    extra = CAPTCHA_KEYS if var == "BIO3D_REQUIRE_CAPTCHA" else {}
    cfg = _load(monkeypatch, {var: raw, **extra})
    assert getattr(cfg, attr) == expected
    assert type(getattr(cfg, attr)) is type(default)
    # positive control: the override really moved the key off its default
    assert expected != default


# --- database destination: derivation and precedence -----------------------------------------


def test_database_url_beats_db_path_which_beats_data_dir(monkeypatch):
    only_dir = _load(monkeypatch, {"BIO3D_DATA_DIR": "/srv/d"})
    assert (only_dir.DB_PATH, only_dir.ASSET_DIR, only_dir.RELEASES_DIR, only_dir.DATABASE_URL) == (
        Path("/srv/d/arena.db"),
        Path("/srv/d/assets"),
        Path("/srv/d/releases"),
        "sqlite:////srv/d/arena.db",
    )
    dir_and_path = _load(monkeypatch, {"BIO3D_DATA_DIR": "/srv/d", "BIO3D_DB_PATH": "/srv/p.db"})
    assert (dir_and_path.DATA_DIR, dir_and_path.DATABASE_URL) == (
        Path("/srv/d"),
        "sqlite:////srv/p.db",
    )
    all_three = _load(
        monkeypatch,
        {
            "BIO3D_DATA_DIR": "/srv/d",
            "BIO3D_DB_PATH": "/srv/p.db",
            "BIO3D_DATABASE_URL": "postgresql://u:p@h/db?sslmode=require",
        },
    )
    assert (all_three.DB_PATH, all_three.DATABASE_URL) == (
        Path("/srv/p.db"),
        "postgresql+psycopg://u:p@h/db?sslmode=require",
    )


def test_a_repo_env_file_is_loaded_before_any_key_is_read_and_the_shell_wins(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("BIO3D_ELO_K=12\nBIO3D_GOLD_RATE=0.9\n")
    seen_roots = []
    cfg = _load(
        monkeypatch,
        {"BIO3D_GOLD_RATE": "0.3"},
        loader=_env_file_at(monkeypatch, tmp_path, seen_roots),
    )
    assert seen_roots == [REPO]  # config hands the loader its own repo root
    assert (cfg.ELO_K, cfg.GOLD_RATE) == (12.0, 0.3)
    # positive control: without the file the same shell value gives the default K
    assert _load(monkeypatch, {"BIO3D_GOLD_RATE": "0.3"}).ELO_K == 32.0


def test_an_env_file_naming_the_database_stops_config_import(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENROUTER_API_KEY=k\nBIO3D_DB_PATH=/srv/study.db\n")
    with pytest.raises(envfile.UnsafeEnvFile) as exc:
        _load(monkeypatch, loader=_env_file_at(monkeypatch, tmp_path))
    assert str(exc.value) == (
        f"{env_file} sets ['BIO3D_DB_PATH'] — a .env must never choose the database. The test "
        "suite drops and recreates every table, so a file that silently repoints it at the "
        "study DB destroys it. Set these in the shell, for the one command that needs them."
    )
    # positive control: the same file minus the database line loads
    env_file.write_text("BIO3D_ELO_K=5\n")
    cfg = _load(monkeypatch, loader=_env_file_at(monkeypatch, tmp_path))
    assert cfg.ELO_K == 5.0


def test_conftest_db_guard_matches_config_is_safe_test_db_target():
    import conftest

    samples = [
        None,
        "",
        ":memory:",
        "sqlite:////tmp/a.db",
        "x/bio3d_test_1/a.db",
        "./test.db",
        "tests/",
        "test_arena.db",
        "latest/a.db",
        "contest/a.db",
        "sqlite:///data/arena.db",
        "postgresql://u:p@prod/db",
        "sqlite:////srv/TEST/a.db",
    ]
    got = {s: conftest._is_safe_test_db_target(s) for s in samples}
    assert got == {s: config.is_safe_test_db_target(s) for s in samples}
    # positive control: the two sides disagree on nothing because both are discriminating
    assert got["sqlite:///data/arena.db"] is False and got["./test.db"] is True


# --- public-deploy boot guards ---------------------------------------------------------------


def test_public_deploy_is_signalled_by_a_blank_scorer_url_and_turns_scoring_off(monkeypatch):
    cfg = _load(monkeypatch, {**PUBLIC, "BIO3D_RECON_SCORER_URL": "   "})
    assert (cfg.IS_PUBLIC_DEPLOY, cfg.SCORING_ENABLED, cfg.INTERNAL_PAGES_ENABLED) == (
        True,
        False,
        False,
    )
    assert cfg.COOKIE_SECURE is True
    # positive control: any non-blank URL is the internal instance
    internal = _load(monkeypatch, {"BIO3D_RECON_SCORER_URL": "http://scorer:1"})
    assert (internal.IS_PUBLIC_DEPLOY, internal.SCORING_ENABLED) == (False, True)


@pytest.mark.parametrize(
    "token", [None, "", "   ", "changeme-admin-token", " changeme-admin-token "]
)
def test_public_deploy_refuses_a_missing_blank_or_published_admin_token(monkeypatch, token):
    env = {k: v for k, v in PUBLIC.items() if k != "BIO3D_ADMIN_TOKEN"}
    if token is not None:
        env["BIO3D_ADMIN_TOKEN"] = token
    assert _boot_error(monkeypatch, env) == ADMIN_TOKEN_ERROR
    # positive control: a real token boots and is stripped
    assert _load(monkeypatch, {**env, "BIO3D_ADMIN_TOKEN": " s3cr3t "}).ADMIN_TOKEN == "s3cr3t"


def test_the_admin_token_guard_runs_before_the_base_url_guard(monkeypatch):
    assert _boot_error(monkeypatch, {"BIO3D_RECON_SCORER_URL": ""}) == ADMIN_TOKEN_ERROR
    assert (
        _boot_error(monkeypatch, {"BIO3D_RECON_SCORER_URL": "", "BIO3D_ADMIN_TOKEN": "s"})
        == BASE_URL_ERROR
    )
    # positive control: both supplied, it boots
    assert _load(monkeypatch, PUBLIC).PUBLIC_BASE_URL == "https://arena.example"


@pytest.mark.parametrize("url", [None, "http://127.0.0.1:8000", "http://127.0.0.1:8000///"])
def test_public_deploy_refuses_the_dev_base_url(monkeypatch, url):
    env = {k: v for k, v in PUBLIC.items() if k != "BIO3D_PUBLIC_BASE_URL"}
    if url is not None:
        env["BIO3D_PUBLIC_BASE_URL"] = url
    assert _boot_error(monkeypatch, env) == BASE_URL_ERROR
    # positive control: the internal instance keeps the dev default without complaint
    internal = _load(monkeypatch, {"BIO3D_PUBLIC_BASE_URL": url} if url else {})
    assert internal.PUBLIC_BASE_URL == "http://127.0.0.1:8000"


@pytest.mark.xfail(
    strict=True,
    reason="a public deploy with BIO3D_PUBLIC_BASE_URL blank or '/' boots with PUBLIC_BASE_URL '' "
    "or whitespace, so canonical/og/sitemap URLs are relative",
)
def test_public_deploy_refuses_a_blank_base_url(monkeypatch):
    # positive control: the guard exists and fires on the dev default
    assert _boot_error(monkeypatch, {**PUBLIC, "BIO3D_PUBLIC_BASE_URL": _DEV}) == BASE_URL_ERROR
    booted = {}
    for blank in ("", "   ", "/"):
        try:
            booted[blank] = _load(
                monkeypatch, {**PUBLIC, "BIO3D_PUBLIC_BASE_URL": blank}
            ).PUBLIC_BASE_URL
        except RuntimeError as exc:
            assert "BIO3D_PUBLIC_BASE_URL" in str(exc)
    assert booted == {}


# --- cookie Secure and internal pages: explicit value vs derived default ----------------------


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({**PUBLIC}, True),  # public deploy: Secure by default
        ({**PUBLIC, "BIO3D_PUBLIC_BASE_URL": "http://arena.example"}, True),
        ({**PUBLIC, "BIO3D_COOKIE_SECURE": "false"}, False),  # explicit wins downwards
        ({**PUBLIC, "BIO3D_COOKIE_SECURE": "   "}, True),  # blank is "unset"
        ({}, False),  # local http dev
        ({"BIO3D_PUBLIC_BASE_URL": "https://internal.example"}, True),
        ({"BIO3D_PUBLIC_BASE_URL": "HTTPS://internal.example"}, False),  # startswith is exact
        ({"BIO3D_COOKIE_SECURE": "Yes"}, True),  # explicit wins upwards
        ({"BIO3D_PUBLIC_BASE_URL": "https://i.example", "BIO3D_COOKIE_SECURE": "0"}, False),
    ],
)
def test_cookie_secure_precedence(monkeypatch, env, expected):
    assert _load(monkeypatch, env).COOKIE_SECURE is expected


@pytest.mark.xfail(
    strict=True,
    reason="BIO3D_COOKIE_SECURE with an unrecognised value (e.g. 'on') silently turns Secure OFF, "
    "even on a public deploy that defaults it on",
)
def test_an_unrecognised_cookie_secure_value_does_not_disable_secure_on_a_public_deploy(
    monkeypatch,
):
    # positive control: the recognised spellings behave
    assert _load(monkeypatch, {**PUBLIC, "BIO3D_COOKIE_SECURE": "true"}).COOKIE_SECURE is True
    assert _load(monkeypatch, {**PUBLIC, "BIO3D_COOKIE_SECURE": "false"}).COOKIE_SECURE is False
    try:
        cfg = _load(monkeypatch, {**PUBLIC, "BIO3D_COOKIE_SECURE": "on"})
    except (RuntimeError, ValueError) as exc:
        assert "BIO3D_COOKIE_SECURE" in str(exc)
    else:
        assert cfg.COOKIE_SECURE is True


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, True),
        ({"BIO3D_INTERNAL_PAGES": "false"}, False),
        ({"BIO3D_INTERNAL_PAGES": " "}, True),  # blank falls back to SCORING_ENABLED
        ({**PUBLIC}, False),
        ({**PUBLIC, "BIO3D_INTERNAL_PAGES": "TRUE"}, True),
    ],
)
def test_internal_pages_follow_scoring_unless_set_explicitly(monkeypatch, env, expected):
    assert _load(monkeypatch, env).INTERNAL_PAGES_ENABLED is expected


# --- boolean switches ------------------------------------------------------------------------

FLAGS = ["BIO3D_TRUST_FORWARDED_FOR", "BIO3D_BEHIND_CLOUDFLARE", "BIO3D_TRUST_FLY_CLIENT_IP"]
FLAG_ATTR = {
    "BIO3D_TRUST_FORWARDED_FOR": "TRUST_FORWARDED_FOR",
    "BIO3D_BEHIND_CLOUDFLARE": "BEHIND_CLOUDFLARE",
    "BIO3D_TRUST_FLY_CLIENT_IP": "TRUST_FLY_CLIENT_IP",
    "BIO3D_REQUIRE_CAPTCHA": "REQUIRE_CAPTCHA",
}
CAPTCHA_KEYS = {"BIO3D_CAPTCHA_SITE_KEY": "site", "BIO3D_CAPTCHA_SECRET": "secret"}


@pytest.mark.parametrize("var", [*FLAGS, "BIO3D_REQUIRE_CAPTCHA"])
def test_boolean_switches_accept_exactly_one_true_yes_any_case(monkeypatch, var):
    got = {
        raw: getattr(_load(monkeypatch, {var: raw, **CAPTCHA_KEYS}), FLAG_ATTR[var])
        for raw in ("1", "true", "TRUE", "Yes", "0", "false", "no", "", "2", "y")
    }
    assert got == {
        "1": True,
        "true": True,
        "TRUE": True,
        "Yes": True,
        "0": False,
        "false": False,
        "no": False,
        "": False,
        "2": False,
        "y": False,
    }


@pytest.mark.xfail(
    strict=True,
    reason="REQUIRE_CAPTCHA/TRUST_FORWARDED_FOR/BEHIND_CLOUDFLARE/TRUST_FLY_CLIENT_IP do not strip "
    "their value, so ' true' reads False while COOKIE_SECURE and INTERNAL_PAGES read it True",
)
def test_boolean_switches_ignore_surrounding_whitespace_like_their_siblings(monkeypatch):
    # positive control: the two switches that strip read a padded value as True
    padded = _load(monkeypatch, {"BIO3D_COOKIE_SECURE": " true ", "BIO3D_INTERNAL_PAGES": "true\n"})
    assert (padded.COOKIE_SECURE, padded.INTERNAL_PAGES_ENABLED) == (True, True)
    misread = [
        var
        for var, attr in FLAG_ATTR.items()
        if getattr(_load(monkeypatch, {var: " true ", **CAPTCHA_KEYS}), attr) is not True
    ]
    assert misread == []


# --- captcha ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "keys",
    [
        {},
        {"BIO3D_CAPTCHA_SITE_KEY": "site"},
        {"BIO3D_CAPTCHA_SECRET": "secret"},
        {"BIO3D_CAPTCHA_SITE_KEY": "  ", "BIO3D_CAPTCHA_SECRET": "secret"},
    ],
)
def test_captcha_on_without_both_keys_refuses_to_boot(monkeypatch, keys):
    assert _boot_error(monkeypatch, {"BIO3D_REQUIRE_CAPTCHA": "true", **keys}) == CAPTCHA_ERROR
    # positive control: the same partial keys are fine with the switch off
    assert _load(monkeypatch, keys).REQUIRE_CAPTCHA is False
    assert _load(monkeypatch, {"BIO3D_REQUIRE_CAPTCHA": "true", **CAPTCHA_KEYS}).REQUIRE_CAPTCHA


@pytest.mark.parametrize(
    ("provider", "url"),
    [
        ("turnstile", "https://challenges.cloudflare.com/turnstile/v0/siteverify"),
        ("hcaptcha", "https://api.hcaptcha.com/siteverify"),
    ],
)
def test_verify_captcha_posts_the_secret_to_the_configured_provider(monkeypatch, provider, url):
    from app import integrity

    calls = []

    def fake_post(u, data):
        calls.append((u, data))
        return {"success": True}

    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", True)
    monkeypatch.setattr(config, "CAPTCHA_PROVIDER", provider)
    monkeypatch.setattr(config, "CAPTCHA_SECRET", "shh")
    assert integrity.verify_captcha("tok", _post=fake_post) is True
    assert calls == [(url, {"secret": "shh", "response": "tok"})]
    # positive control: switched off, nothing is posted and everything passes
    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", False)
    assert integrity.verify_captcha(None, _post=fake_post) is True
    assert len(calls) == 1


def test_the_widget_reads_captcha_config_live(monkeypatch):
    from app.web_common import templates

    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", True)
    monkeypatch.setattr(config, "CAPTCHA_PROVIDER", "hcaptcha")
    monkeypatch.setattr(config, "CAPTCHA_SITE_KEY", "pub")
    assert templates.env.globals["captcha"]() == {
        "enabled": True,
        "provider": "hcaptcha",
        "site_key": "pub",
    }
    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", False)
    assert templates.env.globals["captcha"]()["enabled"] is False


@pytest.mark.xfail(
    strict=True,
    reason="an unknown BIO3D_CAPTCHA_PROVIDER boots and silently becomes Turnstile in both the "
    "widget and siteverify, so another provider's keys reject every vote",
)
def test_an_unknown_captcha_provider_refuses_to_boot(monkeypatch):
    env = {"BIO3D_REQUIRE_CAPTCHA": "true", **CAPTCHA_KEYS}
    # positive control: both known providers boot
    assert _load(monkeypatch, {**env, "BIO3D_CAPTCHA_PROVIDER": "hcaptcha"}).CAPTCHA_PROVIDER == (
        "hcaptcha"
    )
    assert _load(monkeypatch, {**env, "BIO3D_CAPTCHA_PROVIDER": "Turnstile"}).CAPTCHA_PROVIDER == (
        "turnstile"
    )
    with pytest.raises((RuntimeError, ValueError), match="BIO3D_CAPTCHA_PROVIDER"):
        _load(monkeypatch, {**env, "BIO3D_CAPTCHA_PROVIDER": "h-captcha"})


@pytest.mark.xfail(
    strict=True,
    reason="deploy/.env.public.example and deploy/README.md set BIO3D_REQUIRE_CAPTCHA=true but "
    "never mention BIO3D_CAPTCHA_SITE_KEY, so the documented public env cannot boot",
)
def test_the_documented_public_env_boots(monkeypatch):
    example = envfile.parse_env_file((REPO / "deploy" / ".env.public.example").read_text())
    # positive control: the example IS a public, captcha-on configuration with a secret
    assert (example["BIO3D_RECON_SCORER_URL"], example["BIO3D_REQUIRE_CAPTCHA"]) == ("", "true")
    assert example["BIO3D_CAPTCHA_SECRET"] == "SET_FROM_CLOUDFLARE"
    cfg = _load(monkeypatch, example)
    assert (cfg.IS_PUBLIC_DEPLOY, cfg.REQUIRE_CAPTCHA) == (True, True)


# --- enumerated / validated values -----------------------------------------------------------


def test_semantic_mode_is_case_folded_but_not_stripped(monkeypatch):
    assert (
        _load(monkeypatch, {"BIO3D_SEMANTIC_ADMISSIBILITY_MODE": "Off"}).SEMANTIC_ADMISSIBILITY_MODE
        == "off"
    )
    with pytest.raises(ValueError) as exc:
        _load(monkeypatch, {"BIO3D_SEMANTIC_ADMISSIBILITY_MODE": "Gate "})
    assert str(exc.value) == (
        "BIO3D_SEMANTIC_ADMISSIBILITY_MODE must be one of off|advisory|gate, got 'gate '"
    )


def test_a_bt_cluster_level_typo_fails_loud_when_a_board_is_fit(monkeypatch, db_session):
    from app import service

    monkeypatch.setattr(config, "BT_CLUSTER_LEVEL", "voters")
    with pytest.raises(ValueError) as exc:
        service._scope_rows(db_session, criterion_id=1)
    assert (
        str(exc.value) == "BIO3D_BT_CLUSTER_LEVEL must be one of ['ballot', 'voter'], got 'voters'"
    )
    # positive control: both real levels fit
    for level in ("ballot", "voter"):
        monkeypatch.setattr(config, "BT_CLUSTER_LEVEL", level)
        assert isinstance(service._scope_rows(db_session, criterion_id=1), list)


NUMERIC = {
    "BIO3D_ELO_K": "32",
    "BIO3D_BT_BOOTSTRAP": "200",
    "BIO3D_JUDGE_PRIOR_FRAC": "0.25",
    "BIO3D_JUDGE_PRIOR_FLOOR": "0.5",
    "BIO3D_VOTE_RATE_LIMIT": "60",
    "BIO3D_VOTE_RATE_WINDOW": "60",
    "BIO3D_IP_VOTE_RATE_LIMIT": "300",
    "BIO3D_SUBMIT_MAX_BYTES": "1000",
    "BIO3D_SUBMIT_RATE_LIMIT": "5",
    "BIO3D_SUBMIT_MAX_PENDING": "5",
    "BIO3D_GOLD_RATE": "0.1",
    "BIO3D_GOLD_DEADLINE": "8",
    "BIO3D_TRUST_THRESHOLD": "0.5",
    "BIO3D_FLAG_HIDE_THRESHOLD": "1",
    "BIO3D_STUDY_REQUIRED_VOTES": "15",
    "BIO3D_S3_PRESIGN_TTL": "3600",
    "BIO3D_DB_POOL_SIZE": "5",
    "BIO3D_DB_MAX_OVERFLOW": "10",
}


def test_a_malformed_number_stops_import(monkeypatch):
    with pytest.raises(ValueError) as exc:
        _load(monkeypatch, {"BIO3D_VOTE_RATE_LIMIT": "60/min"})
    assert str(exc.value) == "invalid literal for int() with base 10: '60/min'"
    with pytest.raises(ValueError) as exc:
        _load(monkeypatch, {"BIO3D_GOLD_RATE": "10%"})
    assert str(exc.value) == "could not convert string to float: '10%'"
    # positive control: every numeric variable accepts its documented form
    assert _load(monkeypatch, NUMERIC).VOTE_RATE_LIMIT == 60


@pytest.mark.xfail(
    strict=True,
    reason="a malformed numeric BIO3D_* value crashes config import with a bare int()/float() "
    "ValueError that never names the variable",
)
def test_a_malformed_number_names_its_variable(monkeypatch):
    # positive control: all valid together
    assert _load(monkeypatch, NUMERIC).S3_PRESIGN_TTL == 3600
    unnamed = []
    for var in NUMERIC:
        try:
            _load(monkeypatch, {var: "twelve"})
        except ValueError as exc:
            if var not in str(exc):
                unnamed.append(var)
    assert unnamed == []


@pytest.mark.xfail(
    strict=True,
    reason="BIO3D_DATA_DIR='' becomes Path('.'), so the database and assets land in the working "
    "directory instead of the default (GT_BUNDLE_DIR treats '' as unset)",
)
def test_a_blank_data_dir_is_treated_as_unset(monkeypatch):
    # positive control: the sibling path variable already treats blank as unset
    assert (
        _load(monkeypatch, {"BIO3D_GT_BUNDLE_DIR": ""}).GT_BUNDLE_DIR == DEFAULTS["GT_BUNDLE_DIR"]
    )
    try:
        cfg = _load(monkeypatch, {"BIO3D_DATA_DIR": ""})
    except (RuntimeError, ValueError) as exc:
        assert "BIO3D_DATA_DIR" in str(exc)
    else:
        assert (cfg.DATA_DIR, cfg.DATABASE_URL) == (DATA, DEFAULTS["DATABASE_URL"])


def test_hf_dataset_url_is_derived_at_call_time(monkeypatch):
    monkeypatch.setattr(config, "HF_DATASET_REPO", "o/n")
    assert config.hf_dataset_url() == "https://huggingface.co/datasets/o/n"
    monkeypatch.setattr(config, "HF_DATASET_REPO", "")
    assert config.hf_dataset_url() == ""


# --- consumers that read config at call time -------------------------------------------------


class _FakeS3Client:
    pass


def _fake_boto3(monkeypatch):
    made = []
    fake = types.SimpleNamespace(client=lambda name: made.append(name) or _FakeS3Client())
    monkeypatch.setitem(sys.modules, "boto3", fake)
    return made


def test_storage_backend_selection(monkeypatch, tmp_path):
    from app import storage

    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    monkeypatch.setattr(config, "STORAGE_BACKEND", "local")
    local = storage._make_backend()
    assert (type(local).__name__, local.remote) == ("LocalStorageBackend", False)

    made = _fake_boto3(monkeypatch)
    monkeypatch.setattr(config, "STORAGE_BACKEND", "s3")
    monkeypatch.setattr(config, "S3_BUCKET", "")
    with pytest.raises(ValueError) as exc:
        storage._make_backend()
    assert str(exc.value) == "S3 storage requires BIO3D_S3_BUCKET"

    monkeypatch.setattr(config, "S3_BUCKET", "bkt")
    monkeypatch.setattr(config, "S3_PREFIX", "/rel/")
    monkeypatch.setattr(config, "S3_PUBLIC_BASE_URL", "https://cdn.example/")
    monkeypatch.setattr(config, "S3_PRESIGN_TTL", 60)
    s3 = storage._make_backend()
    assert (s3.remote, s3.bucket, s3.prefix, s3.public_base_url, s3.presign_ttl) == (
        True,
        "bkt",
        "rel",
        "https://cdn.example",
        60,
    )
    assert made == ["s3"]
    assert s3.url_for("a/b.glb") == "https://cdn.example/rel/a/b.glb"


@pytest.mark.xfail(
    strict=True,
    reason="an unrecognised BIO3D_STORAGE_BACKEND (e.g. 'r2', the provider the deploy uses) "
    "silently selects local disk instead of failing",
)
def test_an_unknown_storage_backend_is_refused(monkeypatch, tmp_path):
    from app import storage

    _fake_boto3(monkeypatch)
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    monkeypatch.setattr(config, "S3_BUCKET", "bkt")
    # positive control: the documented value, in any case, selects S3
    cfg = _load(monkeypatch, {"BIO3D_STORAGE_BACKEND": "S3"})
    monkeypatch.setattr(config, "STORAGE_BACKEND", cfg.STORAGE_BACKEND)
    assert storage._make_backend().remote is True
    with pytest.raises((RuntimeError, ValueError), match="BIO3D_STORAGE_BACKEND"):
        cfg = _load(monkeypatch, {"BIO3D_STORAGE_BACKEND": "r2"})
        monkeypatch.setattr(config, "STORAGE_BACKEND", cfg.STORAGE_BACKEND)
        storage._make_backend()


def test_database_pool_settings_reach_only_server_engines(monkeypatch):
    from app import database

    monkeypatch.setattr(config, "DB_POOL_SIZE", 2)
    monkeypatch.setattr(config, "DB_MAX_OVERFLOW", 0)
    assert database.engine_kwargs("postgresql+psycopg://u:p@h/d") == {
        "pool_pre_ping": True,
        "pool_size": 2,
        "max_overflow": 0,
    }
    assert database.engine_kwargs("sqlite:///x.db") == {
        "connect_args": {"check_same_thread": False, "timeout": 30}
    }


def test_redis_url_selects_the_shared_limiter(monkeypatch):
    from app import integrity

    seen = []
    fake_redis = types.SimpleNamespace(
        Redis=types.SimpleNamespace(from_url=lambda url: seen.append(url) or object())
    )
    monkeypatch.setitem(sys.modules, "redis", fake_redis)
    integrity._limiter.cache_clear()
    try:
        monkeypatch.setattr(config, "REDIS_URL", "redis://cache:6379/0")
        assert type(integrity._limiter()).__name__ == "RedisRateLimiter"
        assert seen == ["redis://cache:6379/0"]
        integrity._limiter.cache_clear()
        monkeypatch.setattr(config, "REDIS_URL", "")
        assert type(integrity._limiter()).__name__ == "InMemoryRateLimiter"
        assert seen == ["redis://cache:6379/0"]
    finally:
        integrity._limiter.cache_clear()


def test_hf_login_needs_both_client_id_and_secret(monkeypatch):
    from app import auth

    got = {}
    for cid, sec in (("", ""), ("id", ""), ("", "s"), ("id", "s")):
        monkeypatch.setattr(config, "HF_CLIENT_ID", cid)
        monkeypatch.setattr(config, "HF_CLIENT_SECRET", sec)
        got[(cid, sec)] = auth._login_enabled()
    assert got == {("", ""): False, ("id", ""): False, ("", "s"): False, ("id", "s"): True}


def test_study_is_enabled_by_either_credential_and_needs_at_least_one_vote(monkeypatch):
    from app import study

    class NoRows:
        def get(self, *_a):
            return None

    enabled = {}
    for code, url in (("", ""), ("C", ""), ("", "https://p/?cc=C")):
        monkeypatch.setattr(config, "STUDY_COMPLETION_CODE", code)
        monkeypatch.setattr(config, "STUDY_COMPLETION_URL", url)
        enabled[(code, url)] = study.study_enabled()
    assert enabled == {("", ""): False, ("C", ""): True, ("", "https://p/?cc=C"): True}

    monkeypatch.setattr(config, "STUDY_REQUIRED_VOTES", 0)
    assert study.progress(NoRows(), "s") == {
        "cast": 0,
        "required": 1,
        "remaining": 1,
        "complete": False,
        "cohort": None,
    }
    monkeypatch.setattr(config, "STUDY_REQUIRED_VOTES", 3)
    assert study.progress(NoRows(), "s")["required"] == 3


# --- environment variables read outside app.config -------------------------------------------


def test_anthropic_client_names_the_missing_key_and_strips_a_present_one(monkeypatch):
    from app import llm

    for blank in (None, "", "   "):
        if blank is None:
            monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        else:
            monkeypatch.setenv("ANTHROPIC_API_KEY", blank)
        with pytest.raises(RuntimeError) as exc:
            llm.anthropic_client()
        assert str(exc.value) == (
            "ANTHROPIC_API_KEY is not set. Export it (or add it to the repo .env) before "
            "running a script that calls the VLM judge."
        )

    built = []
    fake = types.SimpleNamespace(Anthropic=lambda **kw: built.append(kw) or "client")
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", " sk-test ")
    assert llm.anthropic_client() == "client"
    assert built == [{"api_key": "sk-test", "timeout": 90.0, "max_retries": 3}]


def test_mesh_toolchain_env_vars(monkeypatch):
    from app import mesh_compress

    monkeypatch.delenv("BIO3D_NODE_BIN", raising=False)
    monkeypatch.delenv("BIO3D_GLTF_TRANSFORM_CLI", raising=False)
    assert (mesh_compress.node_binary(), mesh_compress.cli_entry()) == ("node", None)
    monkeypatch.setenv("BIO3D_GLTF_TRANSFORM_CLI", "")
    assert mesh_compress.cli_entry() is None
    monkeypatch.setenv("BIO3D_NODE_BIN", "/opt/node22/bin/node")
    monkeypatch.setenv("BIO3D_GLTF_TRANSFORM_CLI", "/opt/gt/cli.js")
    assert (mesh_compress.node_binary(), mesh_compress.cli_entry()) == (
        "/opt/node22/bin/node",
        "/opt/gt/cli.js",
    )
    # no CLI file on disk: not ready, and Node is never probed
    probed = []
    monkeypatch.setattr(mesh_compress, "detect_node_major", lambda b: probed.append(b) or 22)
    assert mesh_compress.toolchain_ready() is False
    assert probed == []


SECRETS = {
    "OPENROUTER_API_KEY": "sk-or",
    "BIO3D_ADMIN_TOKEN": "adm",
    "BIO3D_CAPTCHA_SECRET": "cap",
    "AWS_SECRET_ACCESS_KEY": "aws",
    "PGPASSWORD": "pg",
    "bio3d_hf_client_secret": "lower",
}


def test_render_subprocess_env_drops_secret_named_variables():
    from app import agentic

    base = {"PATH": "/usr/bin", "HOME": "/h", **SECRETS}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os, "environ", base)
        env = agentic._render_env("/in.glb", "/out.png")
    assert env == {"PATH": "/usr/bin", "HOME": "/h", "IN_GLB": "/in.glb", "OUT_PNG": "/out.png"}


def test_bpy_sandbox_env_drops_secrets_and_the_database_url():
    from app import commission

    base = {"PATH": "/usr/bin", "BIO3D_DATABASE_URL": "postgresql://u:p@h/d", **SECRETS}
    assert commission._sandbox_env("/o.glb", base) == {"PATH": "/usr/bin", "OUT_GLB": "/o.glb"}


@pytest.mark.xfail(
    strict=True,
    reason="commission._sandbox_env passes credential-bearing URLs other than BIO3D_DATABASE_URL "
    "(BIO3D_REDIS_URL, BIO3D_PUBLIC_DATABASE_URL) to the untrusted LLM-written bpy script",
)
def test_bpy_sandbox_env_drops_every_credential_bearing_url():
    from app import commission

    base = {
        "PATH": "/usr/bin",
        "BIO3D_DATABASE_URL": "postgresql://u:pw@h/d",
        "BIO3D_REDIS_URL": "redis://default:pw@cache:6379/0",
        "BIO3D_PUBLIC_DATABASE_URL": "postgresql://u:pw@public/d",
    }
    env = commission._sandbox_env("/o.glb", base)
    # positive control: the one URL the filter names is gone and PATH survives
    assert "BIO3D_DATABASE_URL" not in env and env["PATH"] == "/usr/bin"
    assert sorted(k for k, v in env.items() if "pw@" in v) == []


# --- the repo .env loader ---------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="parse_env_file keeps an inline ' # comment' as part of an unquoted value, so "
    "'KEY=sk-abc  # rotated' yields 'sk-abc  # rotated'",
)
def test_an_inline_comment_is_not_part_of_the_value():
    # positive control: a '#' with no space before it, and a quoted one, are part of the value
    assert envfile.parse_env_file('URL=https://x.example/#top\nQ="a # b"\n') == {
        "URL": "https://x.example/#top",
        "Q": "a # b",
    }
    assert envfile.parse_env_file("OPENROUTER_API_KEY=sk-abc  # rotated 2026-12\n") == {
        "OPENROUTER_API_KEY": "sk-abc"
    }


@pytest.mark.xfail(
    strict=True,
    reason="a .env line with an empty key ('=value') makes load_env_file write os.environ[''], "
    "which raises a bare OSError(EINVAL) out of app.config import naming neither file nor line",
)
def test_a_line_with_an_empty_key_does_not_crash_the_loader(tmp_path):
    env_file = tmp_path / ".env"
    # positive control: the good line alone loads
    env_file.write_text("AUDIT_CFG_GOOD=1\n")
    target: dict[str, str] = {}
    assert envfile.load_env_file(tmp_path, target) == ["AUDIT_CFG_GOOD"]

    env_file.write_text("=orphan\nAUDIT_CFG_GOOD=1\n")
    try:
        loaded = envfile.load_env_file(tmp_path)
    except (ValueError, RuntimeError) as exc:
        assert str(env_file) in str(exc)
    else:
        assert loaded == ["AUDIT_CFG_GOOD"]
    finally:
        os.environ.pop("AUDIT_CFG_GOOD", None)
