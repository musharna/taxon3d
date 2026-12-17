"""Documentation drift: what README.md, deploy/, docs/ and docstrings promise, run against the code.

Every claim below is quoted from a document a user or operator acts on, and each test checks it
against the real module, route or script. Nothing reaches a network or a paid API: the ingestion
client is pointed at the in-process ASGI app, the import script's storage and bundle loader are
stand-ins, and configuration is read in a fresh interpreter so its import-time guards run for
real. Each test carries a positive control, so a test that cannot observe its claim fails instead
of passing.

Bugs found are kept as strict xfails; the reason names the document and what the caller sees.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config, indexnow, licensing, ranking, service
from app.models import Comparison, KBallot, Rating, Vote
from tests._service_db import cat, close_db, crit, gen, new_db, out, task, vote, voter

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()
DEPLOY_README = (ROOT / "deploy" / "README.md").read_text()
RUNBOOK = (ROOT / "docs" / "cloudflare-runbook.md").read_text()


# ------------------------------------------------------------------------------------ helpers


def _env(**overrides: str) -> dict[str, str]:
    """The current environment minus every BIO3D_* variable, plus `overrides`.

    The suite's conftest sets BIO3D_DATA_DIR/ADMIN_TOKEN/BT_BOOTSTRAP/GOLD_RATE, and the defaults
    the README documents are only visible with those gone."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("BIO3D_")}
    env["PYTHONPATH"] = str(ROOT)
    env.update(overrides)
    return env


def _python(code: str, env: dict[str, str], cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=300,
    )


_CONFIG_DUMP = """
import json
from app import config as c
names = {names!r}
print(json.dumps({{n: getattr(c, n) for n in names}}, default=str, sort_keys=True))
"""


def _config(names: list[str], **env: str) -> dict:
    proc = _python(_CONFIG_DUMP.format(names=names), _env(**env))
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _config_refusal(**env: str) -> str:
    """Import app.config under `env` and return the RuntimeError line it dies with."""
    proc = _python("import app.config", _env(**env))
    assert proc.returncode == 1, (proc.returncode, proc.stdout, proc.stderr)
    last = proc.stderr.strip().splitlines()[-1]
    assert last.startswith("RuntimeError: "), proc.stderr
    return last


# The variables a public deploy cannot start without, set to values the guards accept.
PUBLIC = {
    "BIO3D_RECON_SCORER_URL": "",
    "BIO3D_ADMIN_TOKEN": "a-real-secret",
    "BIO3D_PUBLIC_BASE_URL": "https://taxon3d.example",
}


# ---------------------------------------------------------- README: Configuration defaults


def test_readme_core_env_var_defaults_are_the_config_defaults():
    """README "Core environment variables" table: defaults for DATA_DIR, DATABASE_URL,
    ADMIN_TOKEN, ELO_K and BT_BOOTSTRAP."""
    got = _config(["DATA_DIR", "DATABASE_URL", "ADMIN_TOKEN", "ELO_K", "BT_BOOTSTRAP"])
    data = ROOT / "data"
    assert got == {
        "DATA_DIR": str(data),  # `./data` relative to the checkout
        "DATABASE_URL": f"sqlite:///{data / 'arena.db'}",  # sqlite:///<DATA>/arena.db
        "ADMIN_TOKEN": "changeme-admin-token",
        "ELO_K": 32.0,
        "BT_BOOTSTRAP": 200,
    }
    # The table's rows are each in the README, verbatim.
    for row in (
        "| `BIO3D_DATA_DIR`     | `./data`                    |",
        "| `BIO3D_DATABASE_URL` | `sqlite:///<DATA>/arena.db` |",
        "| `BIO3D_ADMIN_TOKEN`  | `changeme-admin-token`      |",
        "| `BIO3D_ELO_K`        | `32`                        |",
        "| `BIO3D_BT_BOOTSTRAP` | `200`                       |",
    ):
        assert row in README, row
    # Positive control: each documented variable is the one the code reads.
    over = _config(
        ["DATA_DIR", "DATABASE_URL", "ADMIN_TOKEN", "ELO_K", "BT_BOOTSTRAP"],
        BIO3D_DATA_DIR="/tmp/bio3d_test_docs",
        BIO3D_ADMIN_TOKEN="tok",
        BIO3D_ELO_K="16",
        BIO3D_BT_BOOTSTRAP="7",
    )
    assert over == {
        "DATA_DIR": "/tmp/bio3d_test_docs",
        "DATABASE_URL": "sqlite:////tmp/bio3d_test_docs/arena.db",
        "ADMIN_TOKEN": "tok",
        "ELO_K": 16.0,
        "BT_BOOTSTRAP": 7,
    }


def test_readme_captcha_and_scale_out_variables_are_read_under_their_documented_names():
    """README "Human verification" and "Production scale-out" tables, plus the Research API's
    tunables list (`BIO3D_VOTE_RATE_LIMIT`, `BIO3D_VOTE_RATE_WINDOW`, `BIO3D_GOLD_RATE`,
    `BIO3D_TRUST_THRESHOLD`)."""
    names = [
        "REQUIRE_CAPTCHA",
        "CAPTCHA_PROVIDER",
        "CAPTCHA_SITE_KEY",
        "CAPTCHA_SECRET",
        "STORAGE_BACKEND",
        "S3_BUCKET",
        "S3_PREFIX",
        "S3_PUBLIC_BASE_URL",
        "DB_POOL_SIZE",
        "DB_MAX_OVERFLOW",
        "REDIS_URL",
        "VOTE_RATE_LIMIT",
        "VOTE_RATE_WINDOW",
        "GOLD_RATE",
        "TRUST_THRESHOLD",
    ]
    defaults = _config(names)
    assert {k: defaults[k] for k in names[:5]} == {
        "REQUIRE_CAPTCHA": False,  # `false`
        "CAPTCHA_PROVIDER": "turnstile",  # `turnstile`
        "CAPTCHA_SITE_KEY": "",  # _(empty)_
        "CAPTCHA_SECRET": "",  # _(empty)_
        "STORAGE_BACKEND": "local",  # `local` (default)
    }
    set_ = _config(
        names,
        BIO3D_REQUIRE_CAPTCHA="true",
        BIO3D_CAPTCHA_PROVIDER="hcaptcha",
        BIO3D_CAPTCHA_SITE_KEY="site",
        BIO3D_CAPTCHA_SECRET="secret",
        BIO3D_STORAGE_BACKEND="s3",
        BIO3D_S3_BUCKET="bkt",
        BIO3D_S3_PREFIX="pre/",
        BIO3D_S3_PUBLIC_BASE_URL="https://cdn.example",
        BIO3D_DB_POOL_SIZE="9",
        BIO3D_DB_MAX_OVERFLOW="3",
        BIO3D_REDIS_URL="redis://r:6379/0",
        BIO3D_VOTE_RATE_LIMIT="11",
        BIO3D_VOTE_RATE_WINDOW="12.5",
        BIO3D_GOLD_RATE="0.25",
        BIO3D_TRUST_THRESHOLD="0.75",
    )
    assert set_ == {
        "REQUIRE_CAPTCHA": True,
        "CAPTCHA_PROVIDER": "hcaptcha",
        "CAPTCHA_SITE_KEY": "site",
        "CAPTCHA_SECRET": "secret",
        "STORAGE_BACKEND": "s3",
        "S3_BUCKET": "bkt",
        "S3_PREFIX": "pre/",
        "S3_PUBLIC_BASE_URL": "https://cdn.example",
        "DB_POOL_SIZE": 9,
        "DB_MAX_OVERFLOW": 3,
        "REDIS_URL": "redis://r:6379/0",
        "VOTE_RATE_LIMIT": 11,
        "VOTE_RATE_WINDOW": 12.5,
        "GOLD_RATE": 0.25,
        "TRUST_THRESHOLD": 0.75,
    }


@pytest.mark.parametrize(
    "missing",
    [{"BIO3D_CAPTCHA_SECRET": "s"}, {"BIO3D_CAPTCHA_SITE_KEY": "k"}],
    ids=["no-site-key", "no-secret"],
)
def test_readme_captcha_switch_on_with_either_key_missing_refuses_to_start(missing):
    """README: "the app refuses to start with the switch on and either key missing"."""
    line = _config_refusal(BIO3D_REQUIRE_CAPTCHA="true", **missing)
    assert line == (
        "RuntimeError: BIO3D_REQUIRE_CAPTCHA is on but the captcha is not configured. Set BOTH "
        "BIO3D_CAPTCHA_SITE_KEY (public, renders the widget) and BIO3D_CAPTCHA_SECRET "
        "(private, verifies the token), or leave BIO3D_REQUIRE_CAPTCHA unset."
    )
    # Positive control: with both keys the same switch starts.
    assert _config(
        ["REQUIRE_CAPTCHA"],
        BIO3D_REQUIRE_CAPTCHA="true",
        BIO3D_CAPTCHA_SITE_KEY="k",
        BIO3D_CAPTCHA_SECRET="s",
    ) == {"REQUIRE_CAPTCHA": True}


# ---------------------------------------------------- README: Required on a public deploy


def test_readme_public_deploy_refuses_to_start_without_an_admin_token_or_with_the_default():
    """README: a public deploy (empty BIO3D_RECON_SCORER_URL) refuses to start without
    BIO3D_ADMIN_TOKEN; config.py adds that the documented default is refused too."""
    expected = (
        "RuntimeError: Refusing to start a PUBLIC deploy without a real admin token. Set "
        "BIO3D_ADMIN_TOKEN to a secret value (not the local default 'changeme-admin-token'). A "
        "public deploy is one with an empty BIO3D_RECON_SCORER_URL; set that if this is meant to "
        "be the internal instance."
    )
    no_token = {k: v for k, v in PUBLIC.items() if k != "BIO3D_ADMIN_TOKEN"}
    assert _config_refusal(**no_token) == expected
    assert _config_refusal(**{**PUBLIC, "BIO3D_ADMIN_TOKEN": "changeme-admin-token"}) == expected
    # Positive control: the same deploy with a real token starts, as a public one.
    assert _config(
        ["IS_PUBLIC_DEPLOY", "ADMIN_TOKEN", "INTERNAL_PAGES_ENABLED", "SCORING_ENABLED"], **PUBLIC
    ) == {
        "IS_PUBLIC_DEPLOY": True,
        "ADMIN_TOKEN": "a-real-secret",
        "INTERNAL_PAGES_ENABLED": False,
        "SCORING_ENABLED": False,
    }


def test_readme_public_deploy_refuses_to_start_without_a_public_base_url():
    """README: BIO3D_PUBLIC_BASE_URL is required on a public deploy, because "the default points
    at `127.0.0.1`"."""
    no_url = {k: v for k, v in PUBLIC.items() if k != "BIO3D_PUBLIC_BASE_URL"}
    assert _config_refusal(**no_url).startswith(
        "RuntimeError: Refusing to start a PUBLIC deploy without a real public base URL."
    )
    # The default really is 127.0.0.1 off a public deploy, as the README says.
    assert _config(["PUBLIC_BASE_URL", "IS_PUBLIC_DEPLOY"]) == {
        "PUBLIC_BASE_URL": "http://127.0.0.1:8000",
        "IS_PUBLIC_DEPLOY": False,
    }
    # Positive control: trailing slash is stripped from a supplied URL.
    assert _config(
        ["PUBLIC_BASE_URL"], **{**PUBLIC, "BIO3D_PUBLIC_BASE_URL": "https://taxon3d.example/"}
    ) == {"PUBLIC_BASE_URL": "https://taxon3d.example"}


def test_readme_internal_pages_default_on_when_a_scorer_url_is_configured():
    """README Research API: `BIO3D_INTERNAL_PAGES`, "on by default when a scorer URL is
    configured"."""
    assert _config(["INTERNAL_PAGES_ENABLED"], BIO3D_RECON_SCORER_URL="http://scorer:8800") == {
        "INTERNAL_PAGES_ENABLED": True
    }
    # Positive control: the explicit switch overrides the default both ways.
    assert _config(
        ["INTERNAL_PAGES_ENABLED"],
        BIO3D_RECON_SCORER_URL="http://scorer:8800",
        BIO3D_INTERNAL_PAGES="false",
    ) == {"INTERNAL_PAGES_ENABLED": False}
    assert _config(["INTERNAL_PAGES_ENABLED"], **PUBLIC, BIO3D_INTERNAL_PAGES="true") == {
        "INTERNAL_PAGES_ENABLED": True
    }


def _public_example_env() -> dict[str, str]:
    """deploy/.env.public.example as an environment, comments and blank lines dropped."""
    env: dict[str, str] = {}
    for line in (ROOT / "deploy" / ".env.public.example").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        env[key] = value
    return env


def test_deploy_env_example_is_a_public_deploy_with_captcha_on():
    """deploy/README.md: scoring is OFF on the public instance (`BIO3D_RECON_SCORER_URL=` empty
    in `.env.public.example`), and the captcha switch is on."""
    example = _public_example_env()
    assert example["BIO3D_RECON_SCORER_URL"] == ""
    assert example["BIO3D_REQUIRE_CAPTCHA"] == "true"
    assert example["BIO3D_CAPTCHA_PROVIDER"] == "turnstile"
    assert "BIO3D_RECON_SCORER_URL=` empty in\n`.env.public.example`" in DEPLOY_README
    # Positive control: given the site key the example lacks, the file boots a public instance.
    got = _config(
        ["IS_PUBLIC_DEPLOY", "REQUIRE_CAPTCHA", "STORAGE_BACKEND", "COOKIE_SECURE"],
        **example,
        BIO3D_CAPTCHA_SITE_KEY="public-site-key",
    )
    assert got == {
        "IS_PUBLIC_DEPLOY": True,
        "REQUIRE_CAPTCHA": True,
        "STORAGE_BACKEND": "s3",
        "COOKIE_SECURE": True,
    }


@pytest.mark.xfail(
    strict=True,
    reason="deploy/.env.public.example (and deploy/README.md §4) set BIO3D_REQUIRE_CAPTCHA=true "
    "with only BIO3D_CAPTCHA_SECRET, so the documented public env dies at import "
    "(app/config.py:208) for want of BIO3D_CAPTCHA_SITE_KEY",
)
def test_deploy_env_example_as_documented_boots():
    example = _public_example_env()
    # Positive control on the fixture itself: it is the file the runbook names, read whole.
    assert example["BIO3D_CAPTCHA_SECRET"] == "SET_FROM_CLOUDFLARE"
    assert (
        "`BIO3D_REQUIRE_CAPTCHA=true` + `BIO3D_CAPTCHA_PROVIDER=turnstile` +\n  `BIO3D_CAPTCHA_SECRET`"
        in (DEPLOY_README)
    )
    proc = _python("import app.config", _env(**example))
    assert proc.returncode == 0, proc.stderr.strip().splitlines()[-1]


# ------------------------------------------------------------------- docstrings in config.py


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("postgres://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("postgresql+psycopg2://u:p@h/db", "postgresql+psycopg2://u:p@h/db"),
        ("sqlite:////data/arena.db", "sqlite:////data/arena.db"),
    ],
)
def test_normalize_database_url_docstring(url, expected):
    """config.normalize_database_url: bare postgres schemes go to psycopg v3, an explicit
    `+driver` is respected, sqlite is returned unchanged."""
    assert config.normalize_database_url(url) == expected


@pytest.mark.parametrize(
    ("value", "safe"),
    [
        (None, True),
        ("", True),
        ("sqlite:///:memory:", True),
        ("./test.db", True),
        ("tests/", True),
        ("test_arena.db", True),
        ("sqlite:////srv/latest/arena.db", False),
        ("sqlite:////srv/contest/arena.db", False),
        ("sqlite:////srv/study/arena-study.db", False),
    ],
)
def test_is_safe_test_db_target_docstring_examples(value, safe):
    """config.is_safe_test_db_target: "`./test.db`, `tests/`, `test_arena.db` pass; `latest/`
    and `contest/` do not"; unset and in-memory are safe."""
    assert config.is_safe_test_db_target(value) is safe


# ------------------------------------------------------------- README: Ranking methodology


def test_readme_elo_k32_and_ties_score_half():
    """README: "Elo updates on every vote (K=32, ties = 0.5)"."""
    assert ranking.elo_update(1000.0, 1000.0, 1.0) == (1016.0, 984.0)
    assert ranking.elo_update(1000.0, 1000.0, 0.5) == (1000.0, 1000.0)
    a, b = ranking.elo_update(1100.0, 1000.0, 0.5)
    # expected(A) = 1 / (1 + 10 ** (-100 / 400)) = 0.6400649998; delta = 32 * (0.5 - that).
    assert a == pytest.approx(1095.517920006, abs=1e-6)
    assert b == pytest.approx(1004.482079994, abs=1e-6)
    # Positive control: a different K moves the ratings by a different amount.
    assert ranking.elo_update(1000.0, 1000.0, 1.0, k=16.0) == (1008.0, 992.0)


def test_readme_elo_updates_on_every_vote_and_both_bad_does_not_move_it():
    """README + service.apply_vote docstring: every vote moves Elo with K=config.ELO_K; a
    both-bad vote is recorded but does not move Elo."""
    db = new_db()
    try:
        c = crit(db)
        t = task(db, cat(db, "plants"))
        g1, g2 = gen(db, "g1"), gen(db, "g2")
        o1, o2 = out(db, t, g1), out(db, t, g2)
        voter(db, "s1")
        service.apply_vote(db, vote(db, o1, o2, c, "bad"))
        assert db.query(Rating).count() == 0
        assert (o1.n_comparisons, o2.n_comparisons) == (1, 1)
        service.apply_vote(db, vote(db, o1, o2, c, "a"))
        rows = sorted((r.generator_id, r.elo, r.n_games) for r in db.query(Rating))
        assert rows == [(g1.id, 1016.0, 1), (g2.id, 984.0, 1)]
    finally:
        close_db(db)


def test_readme_bt_counts_a_tie_as_one_win_each_way_and_drops_both_bad():
    """README: "Bradley–Terry is fit ... over the decisive votes plus ties, each tie counted as
    one win in each direction (both-bad votes are left out)"."""
    db = new_db()
    try:
        c = crit(db)
        t = task(db, cat(db, "plants"))
        g1, g2 = gen(db, "g1"), gen(db, "g2")
        o1, o2 = out(db, t, g1), out(db, t, g2)
        voter(db, "s1")
        for winner in ("a", "b", "tie", "bad"):
            vote(db, o1, o2, c, winner)
        db.commit()
        matches, groups = service._matches_for_scope(db, c.id, None)
        assert sorted(matches) == sorted(
            [(g1.id, g2.id), (g2.id, g1.id), (g1.id, g2.id), (g2.id, g1.id)]
        )
        assert len(groups) == 4
        # Positive control: without ties only the two decisive votes remain.
        decisive, _ = service._matches_for_scope(db, c.id, None, include_ties=False)
        assert sorted(decisive) == sorted([(g1.id, g2.id), (g2.id, g1.id)])
    finally:
        close_db(db)


def test_readme_rank_ub_formula():
    """README: `rank = 1 + count(models whose lower CI > this model's upper CI)`."""
    bounds = [(1100.0, 1200.0), (1000.0, 1090.0), (1050.0, 1150.0), (900.0, 950.0)]
    assert ranking.rank_by_ci(bounds) == [1, 2, 1, 4]
    # Positive control: touching intervals (lower == upper) still share a rank.
    assert ranking.rank_by_ci([(1000.0, 1100.0), (1100.0, 1200.0)]) == [1, 1]


def _tie_scope():
    db = new_db()
    c = crit(db)
    t = task(db, cat(db, "plants"))
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    o1, o2 = out(db, t, g1), out(db, t, g2)
    voter(db, "s1")
    return db, c, (g1, g2), (o1, o2)


def test_bt_n_games_counts_one_decisive_vote_once():
    """Positive control for the tie xfail below: a decisive vote is one game on both paths."""
    db, c, (g1, g2), (o1, o2) = _tie_scope()
    try:
        service.apply_vote(db, vote(db, o1, o2, c, "a"))
        db.commit()
        assert sorted((r.generator_id, r.n_games) for r in db.query(Rating)) == [
            (g1.id, 1),
            (g2.id, 1),
        ]
        service.recompute_scope(db, c, None)
        assert sorted((r.generator_id, r.n_games) for r in db.query(Rating)) == [
            (g1.id, 1),
            (g2.id, 1),
        ]
    finally:
        close_db(db)


@pytest.mark.xfail(
    strict=True,
    reason="ranking.bradley_terry (app/ranking.py:248) counts each half of a split tie as a game, "
    "so after recompute_scope a tie vote is 2 n_games, not the 1 BTResult documents; 15 ties "
    "make a model 'firm' (threshold 30 votes)",
)
def test_bt_n_games_counts_a_tie_vote_once_as_documented():
    """BTResult.n_games: "games played (ties count as 1)"; config.py: firm is `n_games >= 30`,
    "a vote count"; apply_vote counts a tie as one game."""
    db, c, (g1, g2), (o1, o2) = _tie_scope()
    try:
        service.apply_vote(db, vote(db, o1, o2, c, "tie"))
        db.commit()
        # Positive control: the per-vote (Elo) path counts the tie as ONE game.
        assert sorted((r.generator_id, r.n_games) for r in db.query(Rating)) == [
            (g1.id, 1),
            (g2.id, 1),
        ]
        service.recompute_scope(db, c, None)
        assert sorted((r.generator_id, r.n_games) for r in db.query(Rating)) == [
            (g1.id, 1),
            (g2.id, 1),
        ]
    finally:
        close_db(db)


# ----------------------------------------------- README: k-wise ballot and self-comparison


def test_readme_pick_best_of_four_is_recorded_as_three_pairwise_comparisons():
    """README: "a pick-best-of-four is recorded as three pairwise comparisons"."""
    db = new_db()
    try:
        c = crit(db)
        t = task(db, cat(db, "plants"))
        gens = [gen(db, f"g{i}") for i in range(4)]
        outs = [out(db, t, g) for g in gens]
        ballot = KBallot(
            task_id=t.id,
            criterion_id=c.id,
            session_id="s1",
            output_ids_json=json.dumps([o.id for o in outs]),
        )
        db.add(ballot)
        db.flush()
        best = outs[2].id
        assert service.resolve_kballot(db, ballot, best, "s1") == 3
        pairs = sorted(
            (comp.output_a_id, comp.output_b_id, v.winner, comp.ballot_id)
            for comp, v in db.query(Comparison, Vote).join(
                Vote, Vote.comparison_id == Comparison.id
            )
        )
        assert pairs == sorted((best, o.id, "a", ballot.id) for o in outs if o.id != best)
        assert ballot.resolved is True
        # Positive control: "all bad" records no relation at all.
        other = KBallot(task_id=t.id, criterion_id=c.id, session_id="s1", output_ids_json="[]")
        db.add(other)
        db.flush()
        assert service.resolve_kballot(db, other, None, "s1") == 0
        assert db.query(Comparison).count() == 3
    finally:
        close_db(db)


def test_readme_a_generator_is_never_matched_against_itself():
    """README: "Self-comparison excluded — a generator is never matched against itself"."""
    from app import matchmaking

    db = new_db()
    try:
        t = task(db, cat(db, "plants"))
        solo = gen(db, "solo")
        for _ in range(3):
            out(db, t, solo)
        db.commit()
        db.refresh(t)
        for _ in range(20):
            assert matchmaking.pick_pair(db, t) is None
        # Positive control: one more generator makes a pair, and it always crosses generators.
        rival = gen(db, "rival")
        out(db, t, rival)
        db.commit()
        db.refresh(t)
        for _ in range(20):
            a, b = matchmaking.pick_pair(db, t)
            assert {a.generator_id, b.generator_id} == {solo.id, rival.id}
    finally:
        close_db(db)


# ------------------------------------------- README: ingestion API + Python client example


_CLIENT_RUN = r"""
import json, os, re, sys, types
from pathlib import Path

from fastapi.testclient import TestClient

import app.client as client_mod
from app import ingest, service
from app.assets_gen import build_asset
from app.database import SessionLocal, init_db
from app.main import app
from app.models import Generator, ModelOutput

init_db()
web = TestClient(app)
# The client builds its own httpx.Client; hand it the in-process app instead of a socket.
client_mod.httpx = types.SimpleNamespace(Client=lambda timeout: web)

readme = Path(sys.argv[1]).read_text()
block = re.search(r"```python\n(from app\.client import Taxon3DClient\n.*?)```", readme, re.S)
snippet = block.group(1)
build_asset("flower", 7, Path("out.glb"))
ns = {}
recompute_seen = []
orig_recompute = client_mod.Taxon3DClient.recompute
def _recompute(self):
    r = orig_recompute(self)
    recompute_seen.append(r)
    return r
client_mod.Taxon3DClient.recompute = _recompute
exec(compile(snippet, "README.md", "exec"), ns)
c = ns["c"]
res = {"snippet": snippet, "task": ns["task"], "recompute": recompute_seen}

with SessionLocal() as db:
    outs = db.query(ModelOutput).all()
    res["outputs"] = [
        {"task_id": o.task_id, "generator": db.get(Generator, o.generator_id).slug,
         "format": o.asset_format, "meta": json.loads(o.meta_json)}
        for o in outs
    ]
first_id = outs[0].id

# "deduplicated by content hash within a (task, generator)"
glb = Path("out.glb")
again = c.register_output(res["task"]["id"], "my-rose-gen", glb, meta={"seed": 7})
c.upsert_generator("other-gen", "Other")
other = c.register_output(res["task"]["id"], "other-gen", glb)
res["dedupe"] = {"same_gen": [again["id"] == first_id, again["created"]],
                 "other_gen": [other["id"] == first_id, other["created"]]}

# "validated (must parse + have geometry)"
bad = Path("bad.glb"); bad.write_bytes(b"not a glb at all")
r = web.post("/api/outputs", headers={"X-Admin-Token": "..."},
             data={"task_id": str(res["task"]["id"]), "generator_slug": "my-rose-gen"},
             files={"file": ("bad.glb", bad.read_bytes(), "model/gltf-binary")})
res["invalid"] = r.status_code

# "Auth is the `X-Admin-Token` header."
res["auth"] = {
    "none": web.post("/api/categories", json={"slug": "x", "name": "X"}).status_code,
    "wrong": web.post("/api/categories", json={"slug": "x", "name": "X"},
                      headers={"X-Admin-Token": "nope"}).status_code,
    "right": web.post("/api/categories", json={"slug": "x", "name": "X"},
                      headers={"X-Admin-Token": "..."}).status_code,
}
res["unknown_category"] = web.post(
    "/api/tasks", json={"category": "no-such", "title": "t", "prompt": "p"},
    headers={"X-Admin-Token": "..."}).status_code
res["list_tasks"] = c.list_tasks()

# Paradigm: the vote pool is an allowlist over paradigms (config.ARENA_VOTE_PARADIGMS).
r = web.post("/api/generators", headers={"X-Admin-Token": "..."},
             json={"slug": "api-gen", "name": "API gen", "paradigm": "image_recon"})
res["api_gen_status"] = r.status_code
with SessionLocal() as db:
    ingest.upsert_generator(db, "lib-gen", "Lib gen", paradigm="image_recon")
    db.commit()
    excluded = service.vote_pool_excluded_generator_ids(db)
    gens = {g.slug: g for g in db.query(Generator)}
    res["paradigm"] = {s: [gens[s].paradigm, gens[s].id in excluded]
                       for s in ("api-gen", "lib-gen", "my-rose-gen")}
print("RESULT " + json.dumps(res, sort_keys=True))
"""


@pytest.fixture(scope="module")
def client_run(tmp_path_factory):
    """Run the README's Python client example, verbatim, against the in-process app on a fresh
    database, then probe the ingestion API's documented behaviour on the same instance."""
    work = tmp_path_factory.mktemp("bio3d_test_client")
    env = _env(
        BIO3D_DATA_DIR=str(work / "data"),
        # The README example passes admin_token="..." — make that the instance's token.
        BIO3D_ADMIN_TOKEN="...",
        BIO3D_GOLD_RATE="0",
        BIO3D_BT_BOOTSTRAP="5",
    )
    proc = subprocess.run(
        [sys.executable, "-c", _CLIENT_RUN, str(ROOT / "README.md")],
        env=env,
        cwd=work,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    line = next(x for x in proc.stdout.splitlines() if x.startswith("RESULT "))
    return json.loads(line[len("RESULT ") :])


def test_readme_client_example_runs_and_registers_the_output(client_run):
    assert client_run["task"] == {"id": 1, "title": "Rose bloom", "category": "flowers"}
    assert client_run["outputs"] == [
        {
            "task_id": 1,
            "generator": "my-rose-gen",
            "format": "glb",
            "meta": {
                "sha256": client_run["outputs"][0]["meta"]["sha256"],
                "ingested": True,
                "kind": "mesh",
                "vertices": 1458,
                "meshes": 9,
                "seed": 7,
            },
        }
    ]
    assert re.fullmatch(r"[0-9a-f]{64}", client_run["outputs"][0]["meta"]["sha256"])
    # `c.recompute()` posts the token as a form field and the server accepts it.
    assert client_run["recompute"] == [
        {
            "status": "recomputed",
            "detail": {"status": "ok", "scopes": 0, "criteria": 0, "categories": 1},
        }
    ]


def test_client_module_docstring_matches_the_readme_example(client_run):
    """app/client.py's usage docstring and the README snippet are the same example; only the
    README one carries the trailing comment."""
    from app import client

    doc_lines = [ln.strip() for ln in client.__doc__.splitlines() if ln.startswith("    ")]
    readme_lines = [re.sub(r"\s+#.*$", "", ln).strip() for ln in client_run["snippet"].splitlines()]
    readme_lines = [ln for ln in readme_lines if ln]
    assert doc_lines == readme_lines
    # Positive control: the comparison sees the snippet's lines, not two empty lists.
    assert doc_lines[0] == "from app.client import Taxon3DClient"
    assert len(doc_lines) == 7


def test_readme_ingest_dedupes_by_content_hash_within_task_and_generator(client_run):
    """README: assets are "deduplicated by content hash within a (task, generator)", and the
    response has `created=false` when an identical asset was already registered."""
    assert client_run["dedupe"] == {
        "same_gen": [True, False],  # same id, created=false
        "other_gen": [False, True],  # Positive control: another generator gets its own row
    }


def test_readme_ingest_validates_assets_and_takes_the_token_in_x_admin_token(client_run):
    """README: assets are validated (must parse); auth is the `X-Admin-Token` header;
    `POST /api/tasks` names a category."""
    assert client_run["invalid"] == 400
    assert client_run["auth"] == {"none": 401, "wrong": 401, "right": 200}  # right = control
    assert client_run["unknown_category"] == 400
    assert client_run["list_tasks"] == [
        {"id": 1, "title": "Rose bloom", "category": "flowers", "n_outputs": 2, "active": True}
    ]


def test_ingest_upsert_generator_with_a_paradigm_is_on_the_vote_roster(client_run):
    """Positive control for the xfail below: the library call that takes a paradigm puts the
    generator on the roster, and the README example's generator (no paradigm) is off it."""
    assert client_run["paradigm"]["lib-gen"] == ["image_recon", False]
    assert client_run["paradigm"]["my-rose-gen"] == ["", True]  # stored blank: off-roster


@pytest.mark.xfail(
    strict=True,
    reason="POST /api/generators (README 'Ingesting real generator outputs', app/schemas.py:35 "
    "GeneratorIn) silently drops `paradigm`, so every generator the documented ingestion API or "
    "app.client creates is off the arena vote roster and never served for voting",
)
def test_readme_ingestion_api_can_put_a_generator_on_the_vote_roster(client_run):
    assert client_run["api_gen_status"] == 200  # the request itself succeeds
    assert client_run["paradigm"]["api-gen"] == ["image_recon", False]


# ------------------------------------------------ README + deploy runbook: HTTP surface


@pytest.fixture(scope="module")
def web():
    from app.main import app
    from app.seed import seed_all

    seed_all(force=True)
    return app


def test_readme_admin_answers_401_until_signed_in_at_admin_login(web):
    """README Quick start: "`/admin/login` to sign in to the admin tools with the token below
    (`/admin` itself answers 401 until you have)"."""
    c = TestClient(web)
    assert c.get("/admin").status_code == 401
    assert c.get("/admin/login").status_code == 200
    assert c.post("/admin/login", data={"token": "wrong"}).status_code == 401
    assert c.get("/admin").status_code == 401
    r = c.post("/admin/login", data={"token": config.ADMIN_TOKEN}, follow_redirects=False)
    assert (r.status_code, r.headers["location"]) == (303, "/admin")
    # Positive control: the cookie the login set opens the page.
    assert c.get("/admin").status_code == 200


INTERNAL_ONLY = ["/significance", "/api/significance", "/api/bias", "/benchmark"]


def test_public_posture_404s_the_internal_pages(web, monkeypatch):
    """README: "the public deploy returns 404 for `/significance`, `/api/significance` and
    `/api/bias`"; deploy/README.md §5: `/benchmark` is 404 under the public posture."""
    c = TestClient(web)
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", False)
    assert {p: c.get(p).status_code for p in INTERNAL_ONLY} == dict.fromkeys(INTERNAL_ONLY, 404)
    # Positive control: on an internal instance the same routes render.
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    assert {p: c.get(p).status_code for p in INTERNAL_ONLY} == dict.fromkeys(INTERNAL_ONLY, 200)


def test_deploy_smoke_test_routes_answer_200_on_the_public_posture(web, monkeypatch):
    """deploy/README.md §5 "Smoke test": `/`, `/leaderboard`, `/arena`, `/coverage`, `/terms`,
    `/licenses` each 200 — with internal pages OFF, as on the public deploy."""
    smoke = re.findall(r"^- `(/[a-z]*)`$", DEPLOY_README.split("## 5. Smoke test")[1], re.M)
    assert smoke == [
        "/",
        "/leaderboard",
        "/arena",
        "/coverage",
        "/terms",
        "/licenses",
        "/benchmark",
    ]
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", False)
    c = TestClient(web)
    assert {p: c.get(p).status_code for p in smoke[:-1]} == dict.fromkeys(smoke[:-1], 200)
    # Positive control: the last bullet is the one the runbook says must 404.
    assert c.get(smoke[-1]).status_code == 404


def test_runbook_head_is_rejected_with_405(web):
    """docs/cloudflare-runbook.md: "This app rejects HEAD with a 405"."""
    assert "This app rejects HEAD with a 405" in RUNBOOK
    c = TestClient(web)
    assert c.head("/").status_code == 405
    assert c.get("/").status_code == 200  # Positive control: GET on the same path


def test_runbook_cache_headers_and_cookies_per_path(web):
    """docs/cloudflare-runbook.md: public HTML carries `max-age=0` + `s-maxage=300` and no
    `Set-Cookie`; `/?kingdom=` gets no Cache-Control and sets cookies; `/admin` sets a cookie."""
    expected_cache = "public, max-age=0, s-maxage=300, stale-while-revalidate=600"
    for path in ("/", "/leaderboard", "/models", "/robots.txt", "/sitemap.xml"):
        r = TestClient(web).get(path)
        assert (r.status_code, r.headers.get("cache-control")) == (200, expected_cache), path
        assert r.headers.get_list("set-cookie") == [], path
    r = TestClient(web).get("/?kingdom=plants")
    assert r.status_code == 200
    assert r.headers.get("cache-control") is None
    assert len(r.headers.get_list("set-cookie")) == 2
    r = TestClient(web).get("/admin")
    assert r.headers.get("cache-control") is None
    assert len(r.headers.get_list("set-cookie")) == 1


def test_runbook_media_meshes_are_public_max_age_3600_with_etag(web):
    """docs/cloudflare-runbook.md: "the app already sends `Cache-Control: public, max-age=3600`
    + a content-hashed `ETag`" on `/media/o/*.glb`, and no cookie."""
    c = TestClient(web)
    nxt = c.get("/api/next?set=pair").json()
    url = nxt["a"]["url"]
    assert re.fullmatch(r"/media/o/\d+\.glb", url)
    r = TestClient(web).get(url)
    assert r.status_code == 200
    assert r.headers["cache-control"] == "public, max-age=3600"
    assert re.fullmatch(r'"[0-9a-f]+-[0-9a-f]{16}"', r.headers["etag"])
    assert r.headers.get_list("set-cookie") == []
    # Positive control: the ETag is a validator the route honours.
    again = TestClient(web).get(url, headers={"If-None-Match": r.headers["etag"]})
    assert again.status_code == 304


def test_runbook_static_urls_carry_the_file_mtime(web):
    """docs/cloudflare-runbook.md: "`_asset_url` appends `?v=<mtime>`"."""
    from app.web_common import _STATIC_DIR, _asset_url

    mtime = int((_STATIC_DIR / "arena.js").stat().st_mtime)
    assert _asset_url("/arena.js") == f"/static/arena.js?v={mtime}"
    with pytest.raises(FileNotFoundError):  # Positive control: a missing file is not a URL
        _asset_url("/no-such-file.js")


def test_deploy_indexnow_key_file_is_served_only_when_configured(web, monkeypatch):
    """deploy/README.md §4: `BIO3D_INDEXNOW_KEY` is "8–128 chars of `[a-zA-Z0-9-]`; generate with
    `generate_key()`. Serves the key file at `/indexnow-key.txt` ... Unset means the key file
    404s"."""
    key = indexnow.generate_key()
    assert re.fullmatch(r"[a-zA-Z0-9-]{8,128}", key)
    assert indexnow.KEY_PATH == "/indexnow-key.txt"
    c = TestClient(web)
    monkeypatch.setattr(config, "INDEXNOW_KEY", "")
    assert c.get("/indexnow-key.txt").status_code == 404
    monkeypatch.setattr(config, "INDEXNOW_KEY", key)
    r = c.get("/indexnow-key.txt")
    assert (r.status_code, r.text) == (200, key)


# ---------------------------------------------------- deploy/README.md §3: import commands


class _RemoteStorage:
    remote = True


@pytest.fixture
def import_main(monkeypatch):
    """scripts.import_public.main with remote storage and a recording bundle loader."""
    from scripts import import_public

    calls: list[tuple] = []
    monkeypatch.setattr(import_public, "get_storage", lambda: _RemoteStorage())
    monkeypatch.setattr(
        import_public,
        "import_bundle",
        lambda bundle, *, database_url, storage, rows: calls.append((bundle, rows)) or {"ok": 1},
    )

    def run(argv: list[str]) -> int:
        monkeypatch.setattr(sys, "argv", ["import_public.py", *argv])
        try:
            return import_public.main()
        except SystemExit as exc:
            return exc.code

    return run, calls


def _documented_import_commands() -> list[list[str]]:
    cmds = re.findall(r"^python -m scripts\.import_public (.+?)(?:\s+#.*)?$", DEPLOY_README, re.M)
    return [c.split() for c in cmds]


def test_deploy_import_with_apply_imports_the_bundle(import_main, tmp_path):
    """Positive control for the xfail below: the importer writes when told to."""
    run, calls = import_main
    assert run(["--bundle", str(tmp_path), "--apply"]) == 0
    assert calls == [(str(tmp_path), True)]
    assert run(["--bundle", str(tmp_path), "--assets-only", "--apply"]) == 0
    assert calls[-1] == (str(tmp_path), False)


@pytest.mark.xfail(
    strict=True,
    reason="deploy/README.md §3 and 'Rebuilding the production database' run "
    "`python -m scripts.import_public --bundle ...` without --apply; import_public is a dry run "
    "by default (app/dbguard.py:65) and exits 2 having imported nothing",
)
def test_deploy_documented_import_commands_import_the_bundle(import_main, tmp_path):
    run, calls = import_main
    commands = _documented_import_commands()
    # Positive control on the extraction: the runbook's three import invocations.
    assert commands == [
        ["--bundle", "public_bundle/v1"],
        ["--bundle", "public_bundle/v1", "--assets-only"],
        ["--bundle", "public_bundle/vN"],
    ]
    for argv in commands:
        argv = [str(tmp_path) if a.startswith("public_bundle/") else a for a in argv]
        assert run(argv) == 0, argv
    assert calls == [(str(tmp_path), True), (str(tmp_path), False), (str(tmp_path), True)]


@pytest.mark.parametrize(
    ("script", "flags"),
    [
        ("export_public", ["--tasks", "--generators", "--out", "--dry-run"]),
        ("import_public", ["--bundle", "--assets-only", "--local-assets"]),
        ("harvest_live_votes", ["--dry-run", "--apply"]),
        ("submit_indexnow", ["--base-url", "--dry-run"]),
    ],
)
def test_deploy_runbook_script_flags_exist(script, flags):
    """Every flag deploy/README.md and docs/SUNSET.md hand an operator is one the script's own
    parser accepts."""
    proc = _python(
        f"import sys; sys.argv = ['{script}', '--help']\n"
        f"from scripts import {script}\n"
        f"{script}.main()",
        _env(BIO3D_DATA_DIR="/tmp/bio3d_test_docs_help"),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.startswith(f"usage: {script}"), proc.stdout[:200]
    for flag in flags:
        assert re.search(rf"(^|[\s\[]){re.escape(flag)}\b", proc.stdout), (script, flag)
        assert flag in DEPLOY_README + (ROOT / "docs" / "SUNSET.md").read_text(), flag


# ---------------------------------------------- README: licensing, formats, viewer, tests


@pytest.mark.parametrize(
    ("label", "allowed"),
    [
        ("CC-BY-4.0", True),
        ("CC-BY-SA-4.0", True),  # "Share-alike photos are included"
        ("CC0-1.0", True),
        ("CC-BY-NC-4.0", False),  # "non-commercial and no-derivatives ... excluded outright"
        ("CC-BY-ND-4.0", False),
        ("CC-BY-NC-SA-4.0", False),
    ],
)
def test_readme_redistributable_licenses(label, allowed):
    assert (label in licensing.REDISTRIBUTABLE_LICENSES) is allowed


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("CC-BY 4.0", "CC-BY-4.0"),
        ("CC-BY 4.0 (Sketchfab, foo)", "CC-BY-4.0"),
        ("by (Sketchfab, author)", "CC-BY-4.0"),
        ("by_sa", "CC-BY-SA-4.0"),
        ("by-nc", "CC-BY-NC-4.0"),
        ("CC0", "CC0-1.0"),
        (None, None),
    ],
)
def test_normalize_license_docstring_examples(raw, expected):
    """licensing module + normalize_license docstrings: loose labels map to SPDX ids, never
    widening the allowlist, and the mapping is idempotent."""
    got = licensing.normalize_license(raw)
    assert got == expected
    assert licensing.normalize_license(got) == got


def test_readme_export_postures_are_display_and_redistribute():
    """README: "Export runs in one of two postures, _display_ or _redistribute_"."""
    proc = _python(
        "import sys; sys.argv=['export_public','--help']\n"
        "from scripts import export_public; export_public.main()",
        _env(BIO3D_DATA_DIR="/tmp/bio3d_test_docs_help"),
    )
    assert "[--posture {display,redistribute}]" in proc.stdout
    from app import public_export

    assert callable(public_export.filter_include_for_posture)


def test_readme_viewer_registry_formats():
    """README "Other 3D formats": GLB/GLTF → `<model-viewer>`; PDB/mmCIF and SDF/MOL → 3Dmol.js."""
    js = (ROOT / "app" / "static" / "viewer.js").read_text()

    def js_set(name: str) -> set[str]:
        m = re.search(rf"const {name} = new Set\(\[([^\]]*)\]\)", js)
        assert m, name
        return set(re.findall(r'"([a-z]+)"', m.group(1)))

    assert js_set("MESH") == {"glb", "gltf"}
    assert {"pdb", "cif", "mmcif", "sdf", "mol"} <= js_set("MOL")
    assert js_set("MOL").isdisjoint(js_set("MESH"))
    assert 'if (fmt === "sdf" || fmt === "mol") modelType = "sdf";' in js


def test_readme_benchmarks_manifest_is_empty_and_required_fields_exist():
    """README: "The manifest is empty ... The required fields are in `REQUIRED_FIELDS` in
    `app/benchmarks.py`"."""
    from app import benchmarks

    manifest = json.loads((ROOT / "app" / "data" / "benchmarks" / "manifest.json").read_text())
    entries = manifest if isinstance(manifest, list) else manifest.get("assets", manifest)
    assert len(entries) == 0
    assert len(benchmarks.REQUIRED_FIELDS) > 0


def test_readme_vote_keyboard_shortcuts():
    """README: "Vote — A, B, tie, or both-bad (`←` `→` `t` `x`)"."""
    js = (ROOT / "app" / "static" / "arena.js").read_text()
    pairs = dict(re.findall(r'e\.key === "(\w+)"\) vote\("(\w+)"\)', js))
    assert pairs == {"ArrowLeft": "a", "ArrowRight": "b", "t": "tie", "x": "bad"}
    assert "(`←` `→` `t` `x`)" in README


def test_readme_architecture_names_real_modules():
    """README "Architecture": every `name.py` listed under app/ and app/routes/ exists."""
    tree = README.split("## Architecture")[1].split("## Data model")[0]
    named = re.findall(r"^\s{2,4}(\w+\.py)\b", tree, re.M)
    assert len(named) == 14  # Positive control: the extraction sees the listing.
    routes = {"vote.py", "admin.py", "research.py"}
    missing = [
        n for n in named if not (ROOT / "app" / ("routes" if n in routes else "") / n).exists()
    ]
    assert missing == []


@pytest.mark.xfail(
    strict=True,
    reason="README.md 'Tests' says `pytest -q` runs ~2,700 tests; the suite collects over 4,300",
)
def test_readme_test_count_is_roughly_right():
    claimed = int(re.search(r"\(~([\d,]+) tests\)", README).group(1).replace(",", ""))
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    m = re.search(r"^(\d+) tests? collected", proc.stdout, re.M)
    assert m, proc.stdout[-2000:]
    collected = int(m.group(1))
    # Positive control: the claim and the collection were both read.
    assert claimed == 2700 and collected > 1000
    assert abs(collected - claimed) / claimed <= 0.25, (claimed, collected)
