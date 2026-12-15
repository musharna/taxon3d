"""Hidden shared state: process-wide caches, singletons and environment passed to subprocesses.

Each module-level memo here is keyed on a cheap "has anything changed" signature, and each one is
correct only if that signature covers every input of the value it stores. The tests change one
input the signature does NOT read, on a private in-memory database, and compare the memoized
answer with the answer a cold cache gives on the same rows. The cold answer is the positive
control: it shows the rows really changed, so a stale memo is the only thing left to explain a
difference.

The rate limiter and the sandbox environment are shared state of the other kind: one process-wide
bucket map every caller writes into, and the parent's environment every child inherits.

Real bugs are kept as `xfail(strict=True)`: they fail today, and the day a fix lands the strict
xfail turns into a failure that says to drop the marker.

No network, no Blender, no subprocess: `subprocess.run` is a recorder, the OG card renderer is a
recorder, and every database but the HTTP test's is `tests/_service_db.new_db()`.
"""

from __future__ import annotations

import json
import os
import subprocess
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from app import commission, config, difficulty, envfile, integrity, og, service
from app.models import Rating, User, VoterSession
from tests._service_db import cat as category
from tests._service_db import close_db, crit, gen, judge_vote, new_db, out, task, vote, voter
from tests._service_judge_fixtures import plain_config


@pytest.fixture
def db(monkeypatch):
    plain_config(monkeypatch)
    session = new_db()
    yield session
    close_db(session)


@pytest.fixture
def limiter(monkeypatch):
    """A fresh process-wide limiter, so no other test's buckets are in play."""
    fresh = integrity.InMemoryRateLimiter()
    monkeypatch.setattr(integrity, "_limiter", lambda: fresh)
    monkeypatch.setattr(config, "VOTE_RATE_LIMIT", 60)
    monkeypatch.setattr(config, "IP_VOTE_RATE_LIMIT", 300)
    monkeypatch.setattr(config, "SUBMIT_RATE_LIMIT", 5)
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 60.0)
    return fresh


# --------------------------------------------------------------------------- rate limiter keys


def test_each_limiter_namespace_has_its_own_budget(limiter):
    """Positive control for the collision below: the prefixed namespaces do not share buckets."""
    ip = "203.0.113.7"
    spent = [integrity.check_submit_rate_limit("sid-1", ip) for _ in range(6)]
    assert spent == [True, True, True, True, True, False]
    # The IP's submission budget is spent; its vote and ballot budgets are untouched.
    assert integrity.check_ip_rate_limit(ip) is True
    assert integrity.check_next_rate_limit(ip) is True
    # And a second session on a different IP still submits.
    assert integrity.check_submit_rate_limit("sid-2", "198.51.100.9") is True
    assert sorted(limiter._buckets) == [
        "ip:203.0.113.7",
        "next:ip:203.0.113.7",
        "submit:ip:198.51.100.9",
        "submit:ip:203.0.113.7",
        "submit:sid:sid-1",
        "submit:sid:sid-2",
    ]


@pytest.mark.xfail(
    strict=True,
    reason="integrity.check_rate_limit keys the shared limiter on the raw session cookie, so a "
    "cookie of 'submit:ip:<ip>' spends another IP's submission budget",
)
def test_a_session_cookie_cannot_spend_another_ips_submit_budget(limiter):
    victim_ip = "203.0.113.7"
    # Positive control: an IP nobody touched can submit.
    assert integrity.check_submit_rate_limit("victim-control", "203.0.113.8") is True
    # The attacker votes five times with a session id that spells the victim's bucket key.
    # Every one is allowed: a session may vote 60 times a window.
    assert [integrity.check_rate_limit(f"submit:ip:{victim_ip}") for _ in range(5)] == [True] * 5
    # The victim has never submitted from this IP, so its first submission must be allowed.
    assert integrity.check_submit_rate_limit("victim-sid", victim_ip) is True


@pytest.mark.xfail(
    strict=True,
    reason="POST /api/vote with cookie bio3d_session=submit:ip:<ip> makes that IP's next "
    "POST /api/submit answer 429 although it never submitted",
)
def test_vote_route_cookie_blocks_another_ips_submission(limiter, monkeypatch):
    from app.main import app

    monkeypatch.setattr(config, "BEHIND_CLOUDFLARE", False)
    monkeypatch.setattr(config, "TRUST_FLY_CLIENT_IP", False)
    monkeypatch.setattr(config, "TRUST_FORWARDED_FOR", True)
    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", False)
    victim_ip = "203.0.113.7"
    missing = 987654321

    def submit(ip: str):
        return TestClient(app).post(
            "/api/submit",
            data={"task_id": str(missing), "generator_slug": "audit-gen"},
            files={"file": ("m.glb", b"glTF", "model/gltf-binary")},
            headers={"X-Forwarded-For": ip},
        )

    # Positive control: an untouched IP gets past the limiter to the task check.
    control = submit("203.0.113.8")
    assert (control.status_code, control.json()) == (400, {"detail": f"Unknown task_id {missing}."})

    attacker = TestClient(app, cookies={"bio3d_session": f"submit:ip:{victim_ip}"})
    codes = [
        attacker.post(
            "/api/vote",
            json={"comparison_id": missing, "winner": "a"},
            headers={"X-Forwarded-For": "198.51.100.1"},
        ).status_code
        for _ in range(5)
    ]
    assert codes == [404, 404, 404, 404, 404]  # each passed the limiter, then found no comparison

    victim = submit(victim_ip)
    assert (victim.status_code, victim.json()) == (400, {"detail": f"Unknown task_id {missing}."})


# ------------------------------------------------------------------ verified-board vote memo


def _two_generators_one_vote(db, session_id: str):
    plants = category(db, "plants")
    t = task(db, plants)
    g1, g2 = gen(db, "g1", "One"), gen(db, "g2", "Two")
    o1, o2 = out(db, t, g1), out(db, t, g2)
    c = crit(db, "overall")
    voter(db, session_id)
    vote(db, o1, o2, c, "a", session=session_id)
    db.commit()
    return o1, o2, c


def _sign_in(db, session_id: str) -> None:
    """What /auth/callback does (app/main.py auth_callback): link the session to a user."""
    u = User(hf_id=f"hf-{session_id}", username=session_id)
    db.add(u)
    db.flush()
    db.get(VoterSession, session_id).user_id = u.id
    db.commit()


def _names_and_games(rows):
    return sorted((r["generator"], r["n_games"]) for r in rows)


def _cold_verified(db):
    return service._verified_leaderboard_rows_uncached(db, "overall", "all", category_ids=None)


def test_verified_board_memo_refits_when_a_verified_vote_lands(db, monkeypatch):
    """Positive control for the sign-in case: a new VOTE moves the watermark and the memo refits."""
    monkeypatch.setattr(service, "_VERIFIED_BOARD_MEMO", {})
    o1, o2, c = _two_generators_one_vote(db, "anon")
    assert service.verified_leaderboard_rows(db) == []
    voter(db, "signed-in")
    _sign_in(db, "signed-in")
    vote(db, o2, o1, c, "a", session="signed-in")
    db.commit()
    rows = service.verified_leaderboard_rows(db)
    assert _names_and_games(rows) == [("One", 1), ("Two", 1)]
    assert rows == _cold_verified(db)


@pytest.mark.xfail(
    strict=True,
    reason="service.verified_leaderboard_rows memo is keyed on the Vote table only, so a voter "
    "signing in (VoterSession.user_id set) stays off the verified board until someone votes",
)
def test_verified_board_memo_sees_a_voter_sign_in(db, monkeypatch):
    monkeypatch.setattr(service, "_VERIFIED_BOARD_MEMO", {})
    _two_generators_one_vote(db, "sv")
    assert service.verified_leaderboard_rows(db) == []  # anonymous: nothing verified yet

    _sign_in(db, "sv")  # no vote is cast

    # Positive control: the same rows, fitted cold, now hold the one verified game.
    cold = _cold_verified(db)
    assert _names_and_games(cold) == [("One", 1), ("Two", 1)]

    assert service.verified_leaderboard_rows(db) == cold


@pytest.mark.xfail(
    strict=True,
    reason="service.verified_leaderboard_rows memo is keyed on the Vote table only, so a voter "
    "signing out (/auth/logout clears user_id) keeps counting on the verified board",
)
def test_verified_board_memo_sees_a_voter_sign_out(db, monkeypatch):
    monkeypatch.setattr(service, "_VERIFIED_BOARD_MEMO", {})
    _two_generators_one_vote(db, "sv")
    _sign_in(db, "sv")
    signed_in = service.verified_leaderboard_rows(db)
    assert _names_and_games(signed_in) == [("One", 1), ("Two", 1)]

    db.get(VoterSession, "sv").user_id = None  # what /auth/logout does; no vote is cast
    db.commit()

    assert _cold_verified(db) == []  # positive control: nothing is verified any more
    assert service.verified_leaderboard_rows(db) == []


# ------------------------------------------------------------ /difficulty perceptual memo


def _one_judged_pair(db):
    plants = category(db, "plants")
    t = task(db, plants)
    g1, g2 = gen(db, "g1", "One"), gen(db, "g2", "Two")
    o1, o2 = out(db, t, g1), out(db, t, g2)
    c = crit(db, "overall")
    judge_vote(db, o1, o2, c, "a")
    difficulty.set_task_difficulty(db, t.id, "easy")  # commits
    return t, o1, o2, c


def _shape(blocks):
    """Each tier's ranked (generator, paradigm, n_games, rank) and its match count."""
    return [
        (
            b["tier"],
            [(r["generator"], r["paradigm"], r["n_games"], r["rank"]) for r in b["rows"]],
            b["n_matches"],
        )
        for b in blocks
    ]


_PAIR = [("One", "image_recon", 1, 1), ("Two", "image_recon", 1, 2)]


def _cold_perceptual(db, monkeypatch):
    monkeypatch.setattr(service, "_perceptual_cache", {})
    return service.tier_perceptual_ranking(db)


def test_perceptual_memo_refits_when_a_judge_vote_lands(db, monkeypatch):
    """Positive control for the two cases below: a new judge vote moves the signature."""
    monkeypatch.setattr(service, "_perceptual_cache", {})
    _t, o1, o2, c = _one_judged_pair(db)
    assert _shape(service.tier_perceptual_ranking(db)) == [
        ("easy", _PAIR, 1),
        ("moderate", [], 0),
        ("hard", [], 0),
    ]
    judge_vote(db, o1, o2, c, "a")
    db.commit()
    assert _shape(service.tier_perceptual_ranking(db)) == [
        ("easy", [("One", "image_recon", 2, 1), ("Two", "image_recon", 2, 2)], 2),
        ("moderate", [], 0),
        ("hard", [], 0),
    ]


@pytest.mark.xfail(
    strict=True,
    reason="service.tier_perceptual_ranking memo is keyed on judge-vote count/max id only, so a "
    "task re-tiered by difficulty.set_task_difficulty stays in its old tier on /difficulty",
)
def test_perceptual_memo_sees_a_task_retiered(db, monkeypatch):
    monkeypatch.setattr(service, "_perceptual_cache", {})
    t, _o1, _o2, _c = _one_judged_pair(db)
    assert _shape(service.tier_perceptual_ranking(db))[0] == ("easy", _PAIR, 1)

    difficulty.set_task_difficulty(db, t.id, "hard")  # no judge vote changes

    stale = service.tier_perceptual_ranking(db)
    cold = _cold_perceptual(db, monkeypatch)
    assert _shape(cold) == [("easy", [], 0), ("moderate", [], 0), ("hard", _PAIR, 1)]
    assert _shape(stale) == _shape(cold)


@pytest.mark.xfail(
    strict=True,
    reason="service.tier_perceptual_ranking memo is keyed on judge-vote count/max id only, so a "
    "generator newly flagged untextured (Mode-A excluded) keeps its place on /difficulty",
)
def test_perceptual_memo_sees_a_generator_excluded(db, monkeypatch):
    monkeypatch.setattr(service, "_perceptual_cache", {})
    _t, _o1, o2, _c = _one_judged_pair(db)
    assert _shape(service.tier_perceptual_ranking(db))[0] == ("easy", _PAIR, 1)

    # What scripts/flag_untextured.py writes: Two's only output is a flat grey blob, so Two is
    # out of every Mode-A ranking (service.untextured_generator_ids). No judge vote changes.
    o2.meta_json = json.dumps({"untextured": True})
    db.commit()
    assert service.untextured_generator_ids(db) == {o2.generator_id}

    stale = service.tier_perceptual_ranking(db)
    cold = _cold_perceptual(db, monkeypatch)
    assert _shape(cold) == [("easy", [], 0), ("moderate", [], 0), ("hard", [], 0)]
    assert _shape(stale) == _shape(cold)


# ------------------------------------------------------------------ leaderboard OG card memo


@pytest.fixture
def lb_card(monkeypatch):
    """The leaderboard card route with an empty memo and a recording renderer."""
    from app import main

    monkeypatch.setattr(main, "_LB_OG_CACHE", {})
    drawn: list[dict] = []

    def render(**kw):
        drawn.append(kw)
        return f"card-{len(drawn)}".encode()

    monkeypatch.setattr(og, "render_leaderboard_card", render)
    return NS(main=main, drawn=drawn)


def _rated(db, c, g) -> None:
    db.add(Rating(generator_id=g.id, category_id=None, criterion_id=c.id, n_games=3))
    db.commit()


def test_leaderboard_card_redraws_when_a_vote_lands(db, lb_card):
    """Positive control for the recompute case: a new vote moves the key and the card redraws."""
    route = lb_card.main.leaderboard_og_card
    plants = category(db, "plants")
    t = task(db, plants)
    g1, g2 = gen(db, "g1", "One"), gen(db, "g2", "Two")
    o1, o2 = out(db, t, g1), out(db, t, g2)
    c = crit(db, "overall")
    _rated(db, c, g1)
    _rated(db, c, g2)
    assert route(scope="all", db=db).body == b"card-1"
    assert route(scope="all", db=db).body == b"card-1"  # memo hit: not redrawn
    voter(db, "s1")
    vote(db, o1, o2, c, "a", session="s1")
    db.commit()
    assert route(scope="all", db=db).body == b"card-2"
    assert lb_card.drawn == [
        {"scope_label": "Taxon3D", "n_models": 2, "n_methods": 1, "votes": 0},
        {"scope_label": "Taxon3D", "n_models": 2, "n_methods": 1, "votes": 1},
    ]


@pytest.mark.xfail(
    strict=True,
    reason="main.leaderboard_og_card memo is keyed on the vote count only, so a recompute that "
    "adds a model to the board leaves the shared card showing the old model count",
)
def test_leaderboard_card_redraws_after_a_recompute(db, lb_card):
    route = lb_card.main.leaderboard_og_card
    c = crit(db, "overall")
    g1, g2 = gen(db, "g1", "One"), gen(db, "g2", "Two")
    _rated(db, c, g1)
    assert route(scope="all", db=db).body == b"card-1"
    assert lb_card.drawn == [{"scope_label": "Taxon3D", "n_models": 1, "n_methods": 1, "votes": 0}]

    _rated(db, c, g2)  # a recompute rates a second model; no vote lands

    # Positive control: the facts the card is drawn from have moved.
    assert lb_card.main._leaderboard_card_facts(db, "all") == ("Taxon3D", 2, 1, 0)
    assert route(scope="all", db=db).body == b"card-2"
    assert lb_card.drawn[-1] == {
        "scope_label": "Taxon3D",
        "n_models": 2,
        "n_methods": 1,
        "votes": 0,
    }


# ------------------------------------------------- environment handed to the bpy sandbox


_PARENT_ENV = {
    "PATH": "/usr/bin",
    "HOME": "/home/u",
    "FAL_KEY": "fal-secret",
    "BIO3D_ADMIN_TOKEN": "admin-secret",
    "BIO3D_DATABASE_URL": "postgresql://arena:pw1@db.internal/arena",
}


def test_sandbox_env_strips_the_named_secrets():
    """Positive control: the variables the docstring names are dropped, the rest kept."""
    env = commission._sandbox_env("/sandbox/out.glb", base_env=dict(_PARENT_ENV))
    assert env == {"PATH": "/usr/bin", "HOME": "/home/u", "OUT_GLB": "/sandbox/out.glb"}


@pytest.mark.xfail(
    strict=True,
    reason="commission._sandbox_env drops BIO3D_DATABASE_URL by exact name but passes "
    "BIO3D_PUBLIC_DATABASE_URL and BIO3D_REDIS_URL, which carry passwords, to model-written bpy",
)
def test_run_bpy_hands_no_credential_url_to_the_models_script(monkeypatch, tmp_path):
    seen: list[dict] = []

    def run(cmd, **kw):
        seen.append(dict(kw["env"]))
        return subprocess.CompletedProcess(cmd, commission.EXIT_MODEL_ERROR, "", "Traceback")

    monkeypatch.setattr(
        commission, "subprocess", NS(run=run, TimeoutExpired=subprocess.TimeoutExpired)
    )
    for k in list(os.environ):
        monkeypatch.delenv(k)
    for k, v in {
        **_PARENT_ENV,
        "BIO3D_PUBLIC_DATABASE_URL": "postgresql://arena:pw2@public.internal/arena",
        "BIO3D_REDIS_URL": "redis://:pw3@redis.internal:6379/0",
    }.items():
        monkeypatch.setenv(k, v)

    result = commission.run_bpy("import bpy", out_glb=tmp_path / "o.glb")
    assert result["status"] == "script_error"
    assert len(seen) == 1
    env = seen[0]
    # Positive control: the named secrets are already gone, and the sandbox still runs.
    assert {"FAL_KEY", "BIO3D_ADMIN_TOKEN", "BIO3D_DATABASE_URL"} & env.keys() == set()
    assert (env["PATH"], env["HOME"]) == ("/usr/bin", "/home/u")
    assert sorted(k for k, v in env.items() if "pw" in v) == []


# ------------------------------------------------------------------ .env into an environment


def test_load_env_file_into_a_given_mapping_leaves_os_environ_alone(tmp_path):
    """An explicit `environ` is the whole target: nothing leaks into the process environment."""
    names = ("AUDIT_ENVFILE_X", "AUDIT_ENVFILE_Y")
    assert not set(names) & os.environ.keys()
    (tmp_path / ".env").write_text("AUDIT_ENVFILE_X=1\nexport AUDIT_ENVFILE_Y='two'\n")
    target = {"AUDIT_ENVFILE_X": "already"}
    try:
        assert envfile.load_env_file(tmp_path, environ=target) == ["AUDIT_ENVFILE_Y"]
        assert target == {"AUDIT_ENVFILE_X": "already", "AUDIT_ENVFILE_Y": "two"}
        assert not set(names) & os.environ.keys()
        # Positive control: with no mapping the same file does reach the process environment.
        assert envfile.load_env_file(tmp_path) == ["AUDIT_ENVFILE_X", "AUDIT_ENVFILE_Y"]
        assert (os.environ["AUDIT_ENVFILE_X"], os.environ["AUDIT_ENVFILE_Y"]) == ("1", "two")
    finally:
        for k in names:
            os.environ.pop(k, None)
