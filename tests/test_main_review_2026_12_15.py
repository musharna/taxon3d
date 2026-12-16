"""Regressions from the 2026-12-15 correctness review of `app/main.py`.

Each finding is a test seen failing on the unfixed module, next to a positive control showing
the valid path still works:

1. `/leaderboard/judge` chose its bare fragment by the `X-Requested-With` header but carried the
   page's `Cache-Control: public` and no `Vary` naming that header, so a shared cache could keep
   the fragment as the page's URL and serve it to everyone who opened the page.
2. `/leaderboard?paradigm=<app-hidden or unknown>` rendered a public board (200, cacheable),
   although `/leaderboard/{modality}` and `/api/leaderboard?paradigm=` both 404 for those values
   and the modality route documents the two forms as one page.
3. The session cookie was used as the session id verbatim. An empty value made every client that
   sent it share one session. A value longer than the `String(64)` session columns was written to
   them, which Postgres refuses (SQLite does not check), so every write for that client failed.
4. `/trait/{id}` raised a bare AttributeError, naming no row, on a rubric whose traits_json is a
   list holding an item that is not an object (master's #311 names a traits_json that is not a
   list at all; both cases are checked here).
5. `_avatar_initials` gave three or four characters for a name starting with a letter that
   upper-cases to two, such as "ß", but its docstring promises two.
6. `/dataset` sorted release directories by plain string order, so `2026.10-v10` came after
   `2026.10-v9` and the JSON-LD `version` named the older release.
"""

from __future__ import annotations

import json
import re
import uuid
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import auth, config
from app.database import SessionLocal
from app.main import SESSION_COOKIE, _avatar_initials, app
from app.models import TraitRubric, TraitVerdict, VoterSession

client = TestClient(app)


# ------------------------------------------------- 1. judge fragment chosen by a request header


def _vary(resp) -> set[str]:
    return {v.strip().lower() for v in resp.headers.get("vary", "").split(",") if v.strip()}


def test_judge_fragment_chosen_by_header_is_not_publicly_cacheable():
    r = client.get("/leaderboard/judge", headers={"X-Requested-With": "fetch"})
    assert r.status_code == 200
    assert "<html" not in r.text.lower()  # still the fragment: the header contract is kept
    assert "public" not in r.headers.get("cache-control", ""), r.headers.get("cache-control")
    assert "x-requested-with" in _vary(r)


def test_judge_page_says_it_varies_by_the_header_and_stays_cacheable():
    """Positive control: the plain page is still cached at the edge, and declares the header that
    selects the other body, so a cache that honours Vary keeps the two apart."""
    r = client.get("/leaderboard/judge")
    assert r.status_code == 200
    assert "<html" in r.text.lower()
    assert r.headers["cache-control"].startswith("public")
    assert {"x-requested-with", "cookie"} <= _vary(r)


def test_judge_fragment_chosen_by_url_stays_cacheable():
    """Positive control: `?fragment=1` (what leaderboard.js fetches) selects the fragment by URL,
    so a cache keyed on the URL cannot confuse it with the page."""
    r = client.get("/leaderboard/judge?fragment=1", headers={"X-Requested-With": "fetch"})
    assert r.status_code == 200
    assert "<html" not in r.text.lower()
    assert r.headers["cache-control"].startswith("public")


# ------------------------------------------------- 2. ?paradigm= on the human board


@pytest.mark.parametrize("bad", sorted(config.APP_HIDDEN_PARADIGMS) + ["not-a-paradigm"])
def test_paradigm_query_404s_like_the_modality_path(bad):
    assert client.get(f"/leaderboard/{bad}").status_code == 404  # the documented twin
    r = client.get(f"/leaderboard?paradigm={bad}")
    assert r.status_code == 404, r.status_code
    assert "cache-control" not in r.headers


def test_paradigm_query_still_renders_a_known_board_and_empty_means_hub():
    """Positive controls: a public modality renders its board, and an empty value is no filter."""
    r = client.get("/leaderboard?paradigm=image_recon")
    assert r.status_code == 200
    assert "lb-what-measures" in r.text  # a single-modality board, not the hub
    hub = client.get("/leaderboard?paradigm=")
    assert hub.status_code == 200
    assert 'class="lb-hub"' in hub.text


# ------------------------------------------------- 3. the session cookie is the session id


@pytest.fixture()
def login_enabled(monkeypatch):
    monkeypatch.setattr(config, "HF_CLIENT_ID", "cid")
    monkeypatch.setattr(config, "HF_CLIENT_SECRET", "sec")
    monkeypatch.setattr(auth, "exchange_code", lambda code, ru, **k: "tok")
    hf_id = f"hf-review-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(
        auth, "fetch_userinfo", lambda tok, **k: {"hf_id": hf_id, "username": "rev"}
    )
    return hf_id


def _login_with_session_cookie(sid: str):
    """Complete a mocked OAuth login with `sid` pinned as the session cookie: the callback links
    the user to the VoterSession row of whatever session id the middleware settled on."""
    c = TestClient(app, cookies={SESSION_COOKIE: sid, "bio3d_oauth_state": "st"})
    r = c.get("/auth/callback?code=abc&state=st", follow_redirects=False)
    assert r.status_code == 302 and "login=ok" in r.headers["location"]
    return r


def _sessions_for(hf_id: str) -> list[str]:
    from app.models import User

    with SessionLocal() as db:
        user = db.execute(select(User).where(User.hf_id == hf_id)).scalars().one()
        return list(
            db.execute(
                select(VoterSession.session_id).where(VoterSession.user_id == user.id)
            ).scalars()
        )


_WIDTH = VoterSession.__table__.c.session_id.type.length


@pytest.mark.parametrize(
    "forged",
    ["", "x" * (_WIDTH + 1), "A" * 32, "not-a-minted-id"],
    ids=["empty", "over-column-width", "upper-case", "not-hex"],
)
def test_a_session_cookie_we_never_minted_is_replaced(login_enabled, forged):
    r = _login_with_session_cookie(forged)
    sessions = _sessions_for(login_enabled)
    assert forged not in sessions
    assert len(sessions) == 1 and re.fullmatch(r"[0-9a-f]{32}", sessions[0]), sessions
    assert all(len(s) <= _WIDTH for s in sessions)
    # ... and the browser is handed the id the server actually used.
    assert f"{SESSION_COOKIE}={sessions[0]}" in r.headers.get("set-cookie", "")


def test_a_minted_session_cookie_is_kept(login_enabled):
    """Positive control: the id the middleware mints is the voter's session, unchanged."""
    sid = uuid.uuid4().hex
    r = _login_with_session_cookie(sid)
    assert _sessions_for(login_enabled) == [sid]
    assert SESSION_COOKIE not in r.headers.get("set-cookie", "")


# ------------------------------------------------- 4. trait rubric of the wrong JSON shape


@contextmanager
def _rubric(traits_json: str):
    from app.models import Category, Generator, ModelOutput, Task

    tag = uuid.uuid4().hex[:8]
    with SessionLocal() as db:
        cat = Category(slug=f"mr-{tag}", name="C")
        db.add(cat)
        db.flush()
        task = Task(category_id=cat.id, title=f"mr-{tag}", prompt="p")
        gen = Generator(slug=f"mr-{tag}", name="G")
        db.add_all([task, gen])
        db.flush()
        out = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path="x.glb")
        rubric = TraitRubric(task_id=task.id, taxon=f"Taxon {tag}", traits_json=traits_json)
        db.add_all([out, rubric])
        db.flush()
        verdict = TraitVerdict(
            output_id=out.id,
            rubric_id=rubric.id,
            trait_key="a",
            trait_class="color",
            verdict="present_correct",
        )
        db.add(verdict)
        db.commit()
        ids = (out.id, rubric.id, verdict.id)
    try:
        yield ids
    finally:
        with SessionLocal() as db:
            db.delete(db.get(TraitVerdict, ids[2]))
            db.flush()
            db.delete(db.get(TraitRubric, ids[1]))
            db.commit()


@pytest.mark.parametrize(
    ("traits_json", "says"),
    [
        # Not a list at all (the top-level check master's #311 added).
        ("null", "traits_json is a NoneType, not a list"),
        ("{}", "traits_json is a dict, not a list"),
        ('{"key": "a"}', "traits_json is a dict, not a list"),
        ("3", "traits_json is a int, not a list"),
        # A list whose items are not all objects: a str or null item has no .get.
        ('["a"]', "traits_json item 0 is a str, not an object"),
        ("[1]", "traits_json item 0 is a int, not an object"),
        ('[{"key": "a"}, null]', "traits_json item 1 is a NoneType, not an object"),
    ],
)
def test_trait_scorecard_names_a_rubric_that_is_not_a_list_of_objects(traits_json, says):
    with _rubric(traits_json) as (output_id, rubric_id, _):
        with pytest.raises(ValueError, match=rf"trait rubric {rubric_id} .*{says}"):
            client.get(f"/trait/{output_id}")


def test_trait_scorecard_renders_a_well_formed_rubric():
    """Positive control: a list of objects, including an empty list, still renders."""
    for traits in ([{"key": "a", "expected": "scarlet-xyz", "citation": "Doe 2020"}], []):
        with _rubric(json.dumps(traits)) as (output_id, _, _):
            r = client.get(f"/trait/{output_id}")
            assert r.status_code == 200
            assert ("scarlet-xyz" in r.text) is bool(traits)


# ------------------------------------------------- 5. avatar initials are two characters


@pytest.mark.parametrize(
    ("name", "expected"),
    [("ßeta", "SS"), ("ß x", "SX"), ("ﬁre (fal)", "FI"), ("ŉ", "ʼN"), ("ß", "SS")],
)
def test_avatar_initials_are_two_characters_for_expanding_letters(name, expected):
    assert _avatar_initials(name) == expected


def test_avatar_initials_unchanged_for_plain_names():
    """Positive control: the ordinary cases keep their exact letters."""
    assert _avatar_initials("Radim/gaussian (full)") == "RG"
    assert _avatar_initials("solo") == "SO"
    assert _avatar_initials("a") == "A?"
    assert _avatar_initials("") == "??"


# ------------------------------------------------- 6. newest release first


def _ld(html: str) -> dict:
    (block,) = re.findall(r'<script type="application/ld\+json">(.*?)</script>', html, re.S)
    return json.loads(block)


def _releases(tmp_path, monkeypatch, names):
    root = tmp_path / "releases"
    for n in names:
        (root / n).mkdir(parents=True)
        (root / n / "VERSION").write_text(f"{n}\n")
    monkeypatch.setattr(config, "RELEASES_DIR", root)
    monkeypatch.setattr(config, "HF_DATASET_REPO", "")


def test_dataset_orders_release_numbers_numerically(tmp_path, monkeypatch):
    _releases(tmp_path, monkeypatch, ["2026.10-v9", "2026.10-v10", "2026.9-v1"])
    ld = _ld(client.get("/dataset").text)
    assert ld["version"] == "2026.10-v10"
    assert [d["name"] for d in ld["distribution"]] == ["2026.10-v10", "2026.10-v9", "2026.9-v1"]


def test_dataset_orders_dated_releases_newest_first(tmp_path, monkeypatch):
    """Positive control: the documented `YYYY.MM-vN` names keep their order."""
    _releases(tmp_path, monkeypatch, ["2026.07-v1", "2026.10-v1", "2026.10-v2"])
    ld = _ld(client.get("/dataset").text)
    assert [d["name"] for d in ld["distribution"]] == ["2026.10-v2", "2026.10-v1", "2026.07-v1"]
