"""Runtime configuration, read from environment with sensible local defaults."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

from .envfile import load_env_file

# Project root = parent of the app/ package directory.
ROOT = Path(__file__).resolve().parent.parent

# Fold the repo's .env into the environment before anything below reads it. Keys live there
# (OPENROUTER_API_KEY) and no consumer loaded them, so they read as unset; from a worktree the
# gitignored .env is only in the main checkout. The shell always wins over the file, and a .env
# naming a database is fatal — see app/envfile.py.
load_env_file(ROOT)


# --- parsing a raw BIO3D_* value --------------------------------------------------------------
# One parser per kind of setting, so every variable of a kind reads the same way. Each call site
# still reads its own variable with `os.environ.get("BIO3D_...")`: the audit's scan of this file
# (tests/test_audit_config.py) finds the variables config reads by that spelling.


def _flag(raw: str | None, default: bool) -> bool:
    """A boolean switch: 1/true/yes or 0/false/no, any case, surrounding whitespace ignored.

    Blank or unrecognised leaves the default in place: a spelling this parser does not know
    (`on`, `y`) is not an instruction to turn the switch OFF, which is what a bare
    `in ("1", "true", "yes")` made of it, including for a Secure flag that defaults on.
    """
    value = (raw or "").strip().lower()
    if value in ("1", "true", "yes"):
        return True
    if value in ("0", "false", "no"):
        return False
    return default


def _number(
    kind: type[int] | type[float],
    name: str,
    raw: str,
    *,
    above: float = -math.inf,
    at_least: float = -math.inf,
    at_most: float = math.inf,
) -> int | float:
    """`kind(raw)` within the setting's range, or a ValueError naming the variable: a bare
    int()/float() names neither.

    float() also reads "nan" and "inf", which no setting here means: every comparison with a NaN
    is false, so one silently switches off whatever check the setting feeds. Both are refused.
    """
    try:
        value = kind(raw)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("not finite")
    except ValueError as exc:
        noun = "an integer" if kind is int else "a number"
        raise ValueError(f"{name} must be {noun}, got {raw!r}") from exc
    if value <= above:
        raise ValueError(f"{name} must be above {above}, got {raw!r}")
    if not at_least <= value <= at_most:
        raise ValueError(f"{name} must be from {at_least} to {at_most}, got {raw!r}")
    return value


def _one_of(name: str, value: str, choices: tuple[str, ...]) -> str:
    """Fail loud on an unrecognized value rather than silently falling back to another."""
    if value not in choices:
        raise ValueError(f"{name} must be one of {'|'.join(choices)}, got {value!r}")
    return value


# A path variable set but blank names no directory; read as Path("") it would be the working
# directory, so blank means unset here, as it already does for BIO3D_GT_BUNDLE_DIR.
DATA_DIR = Path(os.environ.get("BIO3D_DATA_DIR") or ROOT / "data")
ASSET_DIR = DATA_DIR / "assets"
DB_PATH = Path(os.environ.get("BIO3D_DB_PATH") or DATA_DIR / "arena.db")


def normalize_database_url(url: str) -> str:
    """Point a bare Postgres URL at the driver that is actually installed.

    Every managed provider — Neon, Supabase, RDS — hands out a URL beginning `postgresql://`
    (some still emit `postgres://`). SQLAlchemy maps that bare scheme to **psycopg2**, while
    the pinned driver is **psycopg v3**, whose dialect is `postgresql+psycopg://`. An operator
    pasting exactly the string their provider gave them gets an ImportError naming a driver
    nobody told them to install.

    Applied HERE, at the single point the URL enters the process, rather than at each engine.
    It first lived beside the app's own engine, which left `scripts/import_public.py` — the
    step that loads the release bundle into the public database — building its engine from the
    raw URL and failing exactly the same way. One consumer fixed, the mechanism untouched.
    Normalising at the source means every present and future engine inherits it.

    An explicit `+driver` is respected, so a deliberate psycopg2 still works, and non-Postgres
    URLs (sqlite: local dev and the whole test suite) are returned unchanged.
    """
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url


DATABASE_URL = normalize_database_url(os.environ.get("BIO3D_DATABASE_URL", f"sqlite:///{DB_PATH}"))

# Mode-B recon-accuracy scorer (AgriGen's /score microservice). Read HERE rather than beside
# its siblings below because the deploy-safety guards under it need the public/internal signal.
RECON_SCORER_URL = os.environ.get("BIO3D_RECON_SCORER_URL", "http://127.0.0.1:8800")

# One source of truth for "is this the PUBLIC deploy?". The public instance runs with an empty
# scorer URL (scores are promoted, never recomputed), so this is the signal the codebase already
# uses to separate public from internal — see SCORING_ENABLED / INTERNAL_PAGES_ENABLED. Reusing
# it means the security guards below need NO extra knob a deployer could forget to set.
IS_PUBLIC_DEPLOY = not RECON_SCORER_URL.strip()

# Shared bearer token for the admin UI/endpoints (create/modify generators, tasks and outputs;
# trigger recomputes — i.e. full write access to the benchmark).
#
# This used to fall back to the literal below on ANY deploy. The 2026-07-26 pre-launch audit
# confirmed the consequence live: `GET /admin?token=changeme-admin-token` -> 200. A public
# instance that forgot BIO3D_ADMIN_TOKEN was administrable with a token published in the source
# tree. So the public deploy now FAILS LOUD at import instead of silently falling back — and it
# rejects the literal itself, or copy-pasting the documented default would reopen the same hole.
# Internal/local instances keep the convenience default: they bind loopback, and breaking every
# dev run and test would buy nothing.
_DEV_ADMIN_TOKEN = "changeme-admin-token"  # local-only; never valid on a public deploy
_admin_token_env = os.environ.get("BIO3D_ADMIN_TOKEN", "").strip()
if IS_PUBLIC_DEPLOY and _admin_token_env in ("", _DEV_ADMIN_TOKEN):
    raise RuntimeError(
        "Refusing to start a PUBLIC deploy without a real admin token. "
        "Set BIO3D_ADMIN_TOKEN to a secret value (not the local default "
        f"{_DEV_ADMIN_TOKEN!r}). A public deploy is one with an empty "
        "BIO3D_RECON_SCORER_URL; set that if this is meant to be the internal instance."
    )
ADMIN_TOKEN = _admin_token_env or _DEV_ADMIN_TOKEN

# Elo K-factor for online updates.
ELO_K = _number(float, "BIO3D_ELO_K", os.environ.get("BIO3D_ELO_K", "32"))

# Number of bootstrap resamples for Bradley-Terry confidence intervals.
BT_BOOTSTRAP = _number(int, "BIO3D_BT_BOOTSTRAP", os.environ.get("BIO3D_BT_BOOTSTRAP", "200"))

# What the Bradley-Terry bootstrap treats as one independent unit when it resamples.
#
#   "ballot" — the K-1 pairs of a k-wise ballot move together; each pairwise vote is its own
#             cluster. Correct as far as it goes: those pairs really are not independent.
#   "voter"  — every ballot one person cast moves together. A voter's ballots are no more
#             independent of each other than a ballot's pairs are, and the 2026-08-25 pilot had
#             one voter supplying 30% of all ballots.
#
# "voter" is the better-founded level, and as of 2026-08-27 it is the default. It was NOT, while
# the board rested on 18 voters: at that count a cluster bootstrap is small-sample, and switching
# moves the published rank grouping in every paradigm (`bt_lower`/`bt_upper` ->
# `ranking.rank_by_ci`). That is a methods decision to make on evidence, not a side effect.
#
# The evidence, measured after Prolific wave 2 took the board to 62 voter clusters (refit at both
# levels on a VACUUM INTO copy, 51 firm `overall` scopes):
#
#     median CI width   ballot 144.6   voter 148.2   ratio 1.02x
#     max bt_score shift  0.0          ranks moved   0 of 51        top-5 identical
#
# So the better-founded estimator now costs 2% interval width and moves nothing. At 18 clusters
# the same comparison ran the other way, which is why this waited.
#
# Set BIO3D_BT_CLUSTER_LEVEL=ballot and refit to recover the old fit; only the intervals move,
# since the MLE is fit on the same matches either way. Neither level can affect "firm", which is
# `n_games >= 30` — a vote count, never a property of an interval.
BT_CLUSTER_LEVEL = os.environ.get("BIO3D_BT_CLUSTER_LEVEL", "voter")

# Evidence-scaled neutral-center prior for the VLM-JUDGE Bradley-Terry fit only
# (the human pairwise board keeps the unpenalized MLE). The judge's K-wise ballots are
# same-paradigm quads, so the comparison graph is disconnected by construction and full of
# all-win/all-loss records — an unpenalized MLE drives Elo to ±thousands. A prior that scales
# with each player's game count (a_p = max(FLOOR, FRAC*games_p) virtual wins+losses vs the
# strength-1 center) bounds every player toward the center regardless of volume/connectivity.
JUDGE_PRIOR_FRAC = _number(
    float, "BIO3D_JUDGE_PRIOR_FRAC", os.environ.get("BIO3D_JUDGE_PRIOR_FRAC", "0.25")
)
JUDGE_PRIOR_FLOOR = _number(
    float, "BIO3D_JUDGE_PRIOR_FLOOR", os.environ.get("BIO3D_JUDGE_PRIOR_FLOOR", "0.5")
)

# --- Public-arena integrity / anti-abuse ---
# Rate limiting: at most VOTE_RATE_LIMIT votes per VOTE_RATE_WINDOW seconds per session.
VOTE_RATE_LIMIT = _number(
    int, "BIO3D_VOTE_RATE_LIMIT", os.environ.get("BIO3D_VOTE_RATE_LIMIT", "60")
)
VOTE_RATE_WINDOW = _number(
    float, "BIO3D_VOTE_RATE_WINDOW", os.environ.get("BIO3D_VOTE_RATE_WINDOW", "60"), above=0
)
# Second rate-limit layer keyed by client IP (same window). Caps throughput even when a farmer
# clears their session cookie to reset the per-session limit. Deliberately more generous than the
# per-session cap so NAT'd users (office/uni sharing one IP) aren't throttled as a group.
IP_VOTE_RATE_LIMIT = _number(
    int, "BIO3D_IP_VOTE_RATE_LIMIT", os.environ.get("BIO3D_IP_VOTE_RATE_LIMIT", "300")
)
# Public /api/submit reads the whole upload into RAM before validating it; on a 1 GB machine an
# uncapped body is a trivial denial of service. Community meshes are a few MB; 50 MB is generous.
SUBMIT_MAX_BYTES = _number(
    int, "BIO3D_SUBMIT_MAX_BYTES", os.environ.get("BIO3D_SUBMIT_MAX_BYTES", str(50 * 1024 * 1024))
)
# A submission stores up to SUBMIT_MAX_BYTES until a moderator acts on it, so it gets a budget of
# its own instead of the vote budget (60/min/session, sized for tiny requests): at most
# SUBMIT_RATE_LIMIT per VOTE_RATE_WINDOW per session AND per client IP, and at most
# SUBMIT_MAX_PENDING unmoderated submissions held for one session.
SUBMIT_RATE_LIMIT = _number(
    int, "BIO3D_SUBMIT_RATE_LIMIT", os.environ.get("BIO3D_SUBMIT_RATE_LIMIT", "5")
)
SUBMIT_MAX_PENDING = _number(
    int, "BIO3D_SUBMIT_MAX_PENDING", os.environ.get("BIO3D_SUBMIT_MAX_PENDING", "5")
)
# Only trust X-Forwarded-For behind a known proxy (HF Spaces, Cloudflare) — otherwise a client
# can spoof it to dodge the per-IP limit. Off by default → use the socket peer address.
TRUST_FORWARDED_FOR = _flag(os.environ.get("BIO3D_TRUST_FORWARDED_FOR"), False)
# X-Forwarded-For is not sufficient on its own. Cloudflare's documentation states it "will append
# the IP address of the HTTP proxy connecting to Cloudflare to the header" — an existing
# client-supplied value is PRESERVED, so the first element is whatever the caller typed. Behind
# Cloudflare that makes per-IP vote limiting bypassable by sending a header.
#
# These two name headers the edge sets itself and overwrites every request. Each is trusted ONLY
# when we have declared we sit behind that edge: with no Cloudflare in front, nothing strips
# CF-Connecting-IP, so trusting it unconditionally would be worse than the bug it fixes.
BEHIND_CLOUDFLARE = _flag(os.environ.get("BIO3D_BEHIND_CLOUDFLARE"), False)
# Fly documents Fly-Client-IP as "always set by the Fly Proxy".
TRUST_FLY_CLIENT_IP = _flag(os.environ.get("BIO3D_TRUST_FLY_CLIENT_IP"), False)
# Probability of serving a gold-standard attention-check pair instead of a real one, applied
# once a session has been measured at least once. 0 turns the checks off.
GOLD_RATE = _number(
    float, "BIO3D_GOLD_RATE", os.environ.get("BIO3D_GOLD_RATE", "0.1"), at_least=0, at_most=1
)
# How many ballots a never-yet-measured voter may see before a check is certain.
#
# At GOLD_RATE alone, coverage is only a by-product of sampling: a session voting n ballots
# escapes measurement with probability (1 - rate)^n, which is 31% at the ~11 ballots the
# 2026-08-25 pilot produced per head — and 5 of its 15 participants were indeed never checked,
# leaving each of them a trust of 1.0 that meant "never looked at" rather than "passed".
#
# 8 is a judgement call about when a voter starts to matter, not a derived constant. A visitor
# who casts two ballots and leaves barely moves a board and only meets a check 25% of the time
# (against 19% before), so the cost to a drive-by is small; anyone who reaches 8 is certainly
# measured. Raising it weakens coverage for short sessions; lowering it shows more decoys to
# casual visitors, and a gold pair deliberately contains a bad mesh.
GOLD_DEADLINE = _number(int, "BIO3D_GOLD_DEADLINE", os.environ.get("BIO3D_GOLD_DEADLINE", "8"))
# Sessions below this trust score are excluded from the authoritative BT leaderboard.
TRUST_THRESHOLD = _number(
    float, "BIO3D_TRUST_THRESHOLD", os.environ.get("BIO3D_TRUST_THRESHOLD", "0.5")
)
# Cohorts whose votes stay in the database but never fit a published board.
#
# `internal` is the pre-launch corpus: the public instance came up at commit 239bce1
# (2026-07-28 02:54 -0400), and 440 of the 849 votes predate it, so they cannot be visitor
# traffic. 421 of those are a single session — half of every ranking published from one
# person's judgements. They remain valuable research data and are deliberately NOT deleted;
# this list is what keeps them out of what gets published. Clear it (BIO3D_EXCLUDED_COHORTS="")
# to fit boards over the whole corpus for analysis.
EXCLUDED_COHORTS = frozenset(
    c.strip() for c in os.environ.get("BIO3D_EXCLUDED_COHORTS", "internal").split(",") if c.strip()
)
# Optional human-verification (captcha). Off by default so local/dev needs no keys.
#
# TWO keys are needed, and they are not interchangeable. The SECRET verifies a token
# server-side against the provider; the SITE key is public and is what the browser needs to
# render a widget at all. Only the secret existed until 2026-07-27, so there was no way to
# obtain a token — turning REQUIRE_CAPTCHA on would have rejected every vote with a 403.
REQUIRE_CAPTCHA = _flag(os.environ.get("BIO3D_REQUIRE_CAPTCHA"), False)
# Refused at boot when unknown: the widget and siteverify both fall back to Turnstile, so another
# provider's keys would otherwise boot fine and then reject every vote.
CAPTCHA_PROVIDER = _one_of(
    "BIO3D_CAPTCHA_PROVIDER",
    os.environ.get("BIO3D_CAPTCHA_PROVIDER", "turnstile").lower(),
    ("turnstile", "hcaptcha"),
)
CAPTCHA_SITE_KEY = os.environ.get("BIO3D_CAPTCHA_SITE_KEY", "").strip()
CAPTCHA_SECRET = os.environ.get("BIO3D_CAPTCHA_SECRET", "").strip()
if REQUIRE_CAPTCHA and not (CAPTCHA_SITE_KEY and CAPTCHA_SECRET):
    # Fail loud, like the admin-token guard above. Enabled-but-unconfigured does not merely
    # weaken a control here — it makes voting impossible, and only on the deploy that has the
    # switch on. A boot failure is cheap; a silently unvotable arena is not.
    raise RuntimeError(
        "BIO3D_REQUIRE_CAPTCHA is on but the captcha is not configured. Set BOTH "
        "BIO3D_CAPTCHA_SITE_KEY (public, renders the widget) and BIO3D_CAPTCHA_SECRET "
        "(private, verifies the token), or leave BIO3D_REQUIRE_CAPTCHA unset."
    )

# --- Bad-output handling ---
# Vote pool drops outputs D-Complete classified into these completeness categories
# (clearly not a whole plant). Empty set disables the completeness auto-gate.
POOL_EXCLUDED_COMPLETENESS_CATEGORIES = {
    c.strip()
    for c in os.environ.get(
        "BIO3D_POOL_EXCLUDED_COMPLETENESS_CATEGORIES", "isolated-organ,fragment"
    ).split(",")
    if c.strip()
}
# Distinct-session flags before an output auto-hides. Flagging is a CURATOR-ONLY tool served
# on the internal instance (public deploy has no flag button and /api/flag 404s), so a single
# curator flag hides immediately — default 1, not a crowd-consensus threshold. Env-overridable.
FLAG_HIDE_THRESHOLD = _number(
    int, "BIO3D_FLAG_HIDE_THRESHOLD", os.environ.get("BIO3D_FLAG_HIDE_THRESHOLD", "1")
)


# --- Semantic-admissibility predicate (VLM cardinality+identity) ---
# off: dormant (not in the rubric, no advisory flags). advisory: surfaces confident rejects to
# the ⚑ review queue as non-hiding flags but does NOT auto-exclude. gate: auto-excludes rejects
# from the vote pool. Default is `gate`: the semantic-v2 acceptance run cleared the zero-FP-on-good
# bar (0/232 real FPs on `complete` outputs, recall 13/32); see
# docs/results/2026-07-03-semantic-admissibility-results.md. Takes effect once scores are backfilled.
def _valid_semantic_mode(mode: str) -> str:
    """Fail loud on an unrecognized mode rather than silently disabling the predicate."""
    return _one_of("BIO3D_SEMANTIC_ADMISSIBILITY_MODE", mode, ("off", "advisory", "gate"))


SEMANTIC_ADMISSIBILITY_MODE = _valid_semantic_mode(
    os.environ.get("BIO3D_SEMANTIC_ADMISSIBILITY_MODE", "gate").lower()
)

# --- Verified login (Hugging Face OAuth). Off unless client id+secret are set. ---
HF_CLIENT_ID = os.environ.get("BIO3D_HF_CLIENT_ID", "")
HF_CLIENT_SECRET = os.environ.get("BIO3D_HF_CLIENT_SECRET", "")

#: The published corpus on the Hugging Face Hub, as `owner/name`, or "" when this instance has
#: not published one. Empty is the DEFAULT and it must stay that way: the value becomes a
#: schema.org `distribution` asserting a retrievable download, so a fork or a dev instance that
#: inherited a hardcoded repo id would advertise someone else's dataset as its own. Same rule the
#: release distributions already follow — claim only what this instance actually published.
HF_DATASET_REPO = os.environ.get("BIO3D_HF_DATASET_REPO", "").strip().strip("/")

# --- Recruited study (e.g. a paid Prolific cohort). OFF unless a completion code is set. ---
#: The code a participant returns to the recruitment platform to be paid. Empty = no study is
#: running, and `/study` 404s. Off by default because the page invites someone to finish a task;
#: an instance not running one must not make that offer.
STUDY_COMPLETION_CODE = os.environ.get("BIO3D_STUDY_COMPLETION_CODE", "").strip()
#: Ballots required before the code is released. This is the paid deliverable, so it is read at
#: request time from config rather than baked into the page — raising it must not retroactively
#: strand participants who already finished under the old number.
STUDY_REQUIRED_VOTES = _number(
    int, "BIO3D_STUDY_REQUIRED_VOTES", os.environ.get("BIO3D_STUDY_REQUIRED_VOTES", "15")
)
#: The recruitment platform's own "you finished" URL, e.g. Prolific's
#: `https://app.prolific.com/submissions/complete?cc=<CODE>`. Preferred over the manual code:
#: Prolific's guidance is that an automatic return reduces incomplete submissions, and a typed
#: code produces their documented NOCODE failure. The code is still shown alongside it as the
#: fallback for exactly the case NOCODE describes — a return that does not fire.
#: It embeds the completion code, so it is released on the same ballot gate, never earlier.
STUDY_COMPLETION_URL = os.environ.get("BIO3D_STUDY_COMPLETION_URL", "").strip()


def hf_dataset_url() -> str:
    """The corpus URL, or "" when none is published.

    A function rather than a derived constant: a module-level `HF_DATASET_URL = f(...)` is
    evaluated once at import, so it silently keeps the old value whenever `HF_DATASET_REPO` is
    changed afterwards — by a test, a reload, or any settings override. One source of truth,
    read at call time.
    """
    return f"https://huggingface.co/datasets/{HF_DATASET_REPO}" if HF_DATASET_REPO else ""


_DEV_BASE_URL = "http://127.0.0.1:8000"  # local-only; never correct on a public deploy
PUBLIC_BASE_URL = os.environ.get("BIO3D_PUBLIC_BASE_URL", _DEV_BASE_URL).strip().rstrip("/")
# "" is refused too: a value set but empty (or only "/", which the rstrip empties) names no
# origin either, and every link built on it would be relative — the admin-token guard above
# reads an empty value as unset for the same reason.
if IS_PUBLIC_DEPLOY and PUBLIC_BASE_URL in ("", _DEV_BASE_URL):
    # Same posture as the admin-token guard above, for the same reason: a public deploy that
    # forgets this ships a silently-wrong default. Here the damage is externally visible and
    # hard to notice from inside — every og:url, og:image and canonical link points at
    # 127.0.0.1, so every pasted link previews broken and every crawler is told the site
    # lives on localhost (2026-07-27 pre-release audit, P1). The cookie half of that finding
    # was fixed by keying COOKIE_SECURE on the deploy type; the URL genuinely needs the
    # operator to supply the real domain, so the only safe default is to refuse.
    raise RuntimeError(
        "Refusing to start a PUBLIC deploy without a real public base URL. Set "
        "BIO3D_PUBLIC_BASE_URL to the https:// domain this instance is served on — it is "
        "what share cards, canonical links and the sitemap advertise. A public deploy is one "
        "with an empty BIO3D_RECON_SCORER_URL; set that if this is the internal instance."
    )

# Social / Open Graph share cards — a pasted link previews with a title, description and image.
SITE_NAME = "Taxon3D"
SITE_TAGLINE = (
    "A blind benchmark arena for 3D generative models of real organisms — vote on which "
    "reconstruction best matches the real thing."
)
OG_IMAGE_PATH = os.environ.get("BIO3D_OG_IMAGE", "/static/og-default.png")

# --- search-engine submission -------------------------------------------------------------
# All three are empty by default and every consumer treats empty as "not configured" rather
# than emitting a blank value: an ownership <meta> with content="" is a malformed claim, and an
# empty IndexNow key file verifies nothing (the API answers 403). Dev and preview instances
# therefore ship none of this, which is what you want — a preview instance verifying the
# production domain, or pinging IndexNow for URLs it does not serve, is worse than silence.
#
# The two verification tokens are issued against the operator's own Search Console / Webmaster
# account, so they can only ever be configuration. IndexNow needs no account at all, which is
# why it is the half that lives in the repo (see app/indexnow.py).
GOOGLE_SITE_VERIFICATION = os.environ.get("BIO3D_GOOGLE_SITE_VERIFICATION", "").strip()
BING_SITE_VERIFICATION = os.environ.get("BIO3D_BING_SITE_VERIFICATION", "").strip()
INDEXNOW_KEY = os.environ.get("BIO3D_INDEXNOW_KEY", "").strip()
# Cloudflare Web Analytics beacon token, issued against the operator's own Cloudflare account —
# configuration for the same reason the verification tokens above are.
#
# The site shipped with NO analytics of any kind. Measured 2026-08-01: the only evidence of a
# visitor was a `comparison` row, which crawlers create too (the arena auto-loads a ballot), so
# "are we accruing views" was literally unanswerable. Cookieless and personal-data-free, so it
# does not change the consent posture described on /privacy.
CF_ANALYTICS_TOKEN = os.environ.get("BIO3D_CF_ANALYTICS_TOKEN", "").strip()
# Set the Secure flag on session cookies.
#
# This used to be DERIVED from PUBLIC_BASE_URL.startswith("https://") alone, which made cookie
# security a side effect of remembering an unrelated URL setting: a public deploy that forgot
# BIO3D_PUBLIC_BASE_URL silently shipped cookies without Secure (2026-07-26 audit, P1). The
# deploy type — not a URL string — is what decides this, so a public deploy defaults to Secure
# whatever the base URL says. An explicit BIO3D_COOKIE_SECURE still wins in BOTH directions
# (the old expression could only turn it on), for a public instance genuinely served over http.
# Only a recognised spelling overrides: an unknown one (`on`) used to read as an explicit "off".
COOKIE_SECURE = _flag(
    os.environ.get("BIO3D_COOKIE_SECURE"),
    IS_PUBLIC_DEPLOY or PUBLIC_BASE_URL.startswith("https://"),
)

# --- Scale-out: storage, DB pooling, distributed rate limiting ---
# Asset storage backend: "local" (filesystem + StaticFiles) or "s3" (object store). Refused at
# boot when unknown: storage selects S3 only on "s3", so a provider name (`r2`) meant local disk.
STORAGE_BACKEND = _one_of(
    "BIO3D_STORAGE_BACKEND",
    os.environ.get("BIO3D_STORAGE_BACKEND", "local").lower(),
    ("local", "s3"),
)
S3_BUCKET = os.environ.get("BIO3D_S3_BUCKET", "")
S3_PREFIX = os.environ.get("BIO3D_S3_PREFIX", "")
S3_PUBLIC_BASE_URL = os.environ.get("BIO3D_S3_PUBLIC_BASE_URL", "")  # e.g. a CDN domain
S3_PRESIGN_TTL = _number(
    int, "BIO3D_S3_PRESIGN_TTL", os.environ.get("BIO3D_S3_PRESIGN_TTL", "3600")
)

# SQLAlchemy connection pool (ignored for SQLite).
DB_POOL_SIZE = _number(int, "BIO3D_DB_POOL_SIZE", os.environ.get("BIO3D_DB_POOL_SIZE", "5"))
DB_MAX_OVERFLOW = _number(
    int, "BIO3D_DB_MAX_OVERFLOW", os.environ.get("BIO3D_DB_MAX_OVERFLOW", "10")
)

# Distributed rate limiting: set a redis:// URL to share limits across workers.
REDIS_URL = os.environ.get("BIO3D_REDIS_URL", "")

# Mode-B recon-accuracy scorer (AgriGen's /score microservice). bio3d-arena POSTs GLB
# bytes here for objective chamfer/F-score grading vs held-out GT (never imports agrigen).
# RECON_SCORER_URL itself is read at the top of this file — the deploy-safety guards there
# need it — so this stays a single definition rather than a second env read that could drift.

# Public instances run with an empty scorer URL → scoring disabled (scores are promoted,
# never recomputed). Keeps the public deploy free of the Agrigen scoring microservice.
SCORING_ENABLED = not IS_PUBLIC_DEPLOY

# Internal research/analytics pages: /benchmark, /significance, /difficulty, /fidelity,
# /procedural, /trait/{id}. Served only on the internal instance; the public deploy hard-404s
# them and strips them from nav + cross-links, so novel methodology never reaches the public
# surface (same Agrigen-decoupling rationale as SCORING_ENABLED). Defaults to SCORING_ENABLED —
# the existing public-vs-internal signal — so no extra config is needed on either deploy;
# override with BIO3D_INTERNAL_PAGES=true/false.
INTERNAL_PAGES_ENABLED = _flag(os.environ.get("BIO3D_INTERNAL_PAGES"), SCORING_ENABLED)

# Held-out GT scan bundle (the scorer's gt_bundle_prod). Read ONCE at build time by
# scripts/render_gt.py to bake per-species reference GLBs into bio3d's own asset store;
# the running server never touches this path (stays decoupled from the scorer's FS).
GT_BUNDLE_DIR = Path(
    os.environ.get("BIO3D_GT_BUNDLE_DIR") or (Path.home() / ".local/share/bio3d/gt_bundle_prod")
)
# Storage subdir (relative to ASSET_DIR / S3 prefix) for baked GT reference GLBs.
GT_ASSET_SUBDIR = "gt"

# Directory holding built dataset releases (each a <version>/ subdir with VERSION + DATASHEET).
RELEASES_DIR = DATA_DIR / "releases"

# Gallery slugs exempt from the "exclude recon input from the vote UI" rule (reference_images_for_task).
# barley-MRI is a root-system stand-in with no meaningful whole-plant CC gallery, so it keeps
# showing its input as the reference rather than being left with no anchor at all.
INPUT_REFERENCE_EXEMPT_SLUGS = {"hordeum_vulgare"}

# Generators hidden everywhere in the app UI by slug (kept in the DB for internal analysis) —
# dropped from the perceptual boards (mode_a_excluded_generator_ids) and the arena vote pool on
# every instance. Stricter than the public-export gate (which only drops them from the bundle).
#   agrigen/demeter/helios — AgriGen internal procedural-expert testers (also covered by the
#     procedural_expert paradigm hide, kept here belt-and-suspenders).
#   trellis/hunyuan3d — the bio3d-arena SELF-HOSTED early recon runs. They duplicate the
#     API-served TRELLIS/Hunyuan3D (fal/Replicate), aren't API-reproducible, and were the
#     low-quality early runs — pruned. (Self-hosted InstantMesh stays: it's the only InstantMesh.)
APP_HIDDEN_GENERATOR_SLUGS = frozenset({"agrigen", "demeter", "helios", "trellis", "hunyuan3d"})

# Same internal-data-only posture as APP_HIDDEN_GENERATOR_SLUGS, but keyed by output SOURCE
# rather than generator slug. xfrog uses one variant generator slug per crop (all named
# "XfrogPlants (botanical)"), so a slug list can't catch it cleanly; partcrafter is a single
# generator but a frontier: commercial model that would otherwise survive the display export.
# Both are kept in the DB for internal analysis but hidden from the whole app UI and never
# promoted to a public bundle (public_export.HARD_EXCLUDE_SOURCES carries the export gate).
APP_HIDDEN_SOURCES = frozenset({"found:xfrog", "frontier:partcrafter"})

# Same internal-data-only posture, but keyed by generator PARADIGM. These paradigms are kept in
# the DB for internal analysis but excluded from the whole app UI (arena pool, leaderboard,
# models, spotlight):
#   retrieval — found human-made assets (Sketchfab/Objaverse). Not a generative model; ranking
#     them here muddies "which model rebuilds life best" (that's a separate GT-creation benchmark).
#   procedural_expert — hand-authored rule-based generators (Blender/Infinigen/L-Py/AgriGen…),
#     which we can't meaningfully scale beyond the current handful. (procedural_llm, the
#     LLM-authored path, STAYS — it scales and is a core differentiator.)
#   capture_scan — photogrammetry / real-world capture; a data-capture reference, thin, kept for
#     internal analysis.
APP_HIDDEN_PARADIGMS = frozenset({"retrieval", "procedural_expert", "capture_scan"})

# Paradigms eligible for the HUMAN vote pool — an ALLOWLIST, and a different axis from
# APP_HIDDEN_PARADIGMS above. Off-roster paradigms keep everything except a slot in the arena:
# their outputs, their model pages, their leaderboard rows, and above all their VLM-judge
# boards, which rank them without spending any human attention.
#
# Why scope it at all: human votes are the scarce input, and a pairwise vote credits n_games to
# BOTH entrants, so V votes buy 2V games. Measured on the live instance 2026-07-28 at the scope
# the launch board uses (criterion 'overall', category_id IS NULL):
#     everything          53 entrants  1110 games  555 votes to firm   (0/53 firm)
#     commercial models   19 entrants   334 games  167 votes to firm
# 555 votes is not reachable at launch traffic, and a board whose every row reads "provisional"
# ranks nothing. 19 models WITH confidence intervals beats 53 without.
#
# Why this cut: the game-count distribution runs 20 down to 0 with no natural cliff, so "keep
# the top N by games" would be selecting on the dependent variable — picking winners by how
# often the matchmaker happened to serve them. Paradigm is independent of vote counts, and it
# matches the existing per-modality boards, which already state that BT scores from different
# paradigms come from disconnected match pools and are not comparable.
#
# Empty frozenset = unscoped (every paradigm votable). Widen this as vote volume grows.
#
# WIDENED 2026-09-07 to the four public paradigms. The two-paradigm cut above held from 07-28 and
# starved the LLM boards completely: 0 comparisons served to procedural_llm/agentic in six weeks,
# both paid waves (1,137 votes) landed on image/text, and the 08-26 internal-cohort exclusion then
# removed the only votes those boards had — so the public page showed 33 rows at "30 more votes →
# firm" that the matchmaker could never deliver. A traffic push is the volume growth the cut was
# waiting for, and "LLMs writing plant geometry in code" is the push's hook.
ARENA_VOTE_PARADIGMS = frozenset({"image_recon", "text_native", "procedural_llm", "agentic"})


# The part of a database URL that is neither host nor database: a password, read by SQLAlchemy's
# own grammar (sqlalchemy.engine.url._parse_url: username `[^:/]*`, then `:` and a password
# `[^@]*`, then `@`), and a query string (everything after the first `?` past the userinfo).
_URL_PASSWORD = re.compile(r"^(?P<head>[\w+]+://[^:/]*):[^@]*@")


def _db_location(value: str) -> str:
    """`value` without the password and query of a URL; a plain path is returned whole."""
    if not re.match(r"[\w+]+://", value):
        return value
    location = _URL_PASSWORD.sub(r"\g<head>@", value, count=1)
    return location.split("?", 1)[0]


def is_safe_test_db_target(value: str | None) -> bool:
    """True if a DB URL/path is a throwaway that's safe for the test suite to drop/recreate.

    The suite wipes tables; pointing it at a real DB destroys data (incident 2026-06-28:
    pytest with BIO3D_DATABASE_URL=study wiped the study DB). Unset (None) is safe — the
    conftest isolates into a temp dir. An explicit value is safe only if it's in-memory or
    clearly under a temp/test path; anything else (study, prod, a working DB) is rejected.
    A URL's password and query string are not read: neither says where the data lives, and
    `arena:my_test_pw@prod/study` or `?sslrootcert=/tmp/ca.pem` must not pass a real DB.
    """
    if not value:
        return True
    low = _db_location(value).lower()
    if any(marker in low for marker in (":memory:", "/tmp/", "bio3d_test_")):  # nosec B108 - '/tmp/' is a substring the safe-target check matches, not a path written to
        return True
    # "test"/"tests" only as a whole path or filename token (bounded by / _ - . or a string
    # end): `./test.db`, `tests/`, `test_arena.db` pass; `latest/` and `contest/` do not.
    return re.search(r"(?:^|[/_\-.])tests?(?:$|[/_\-.])", low) is not None


def ensure_dirs() -> None:
    """Create data + asset directories if missing (idempotent)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
