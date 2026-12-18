"""Hostile-input audit: malformed, oversized, wrong-type, unicode, traversal- and injection-shaped
input at the public entry points (HTTP routes, the ingest/submission helpers, the OAuth
callback, the .env loader).

Every test pairs the hostile input with a positive control on the same path, so it cannot pass
by the route simply being broken. A test marked `xfail(strict=True)` reproduces a real bug in
the current code: it fails today, and the strict mark turns it red the day the bug is fixed so
the mark gets removed with the fix.

Nothing here reaches the network, a GPU, Blender or a subprocess: the OAuth provider is a stub,
the asset bytes are an in-memory trimesh box, and storage is the suite's temp-dir backend.
"""

from __future__ import annotations

import json
import os
import re
import uuid

import pytest
import trimesh
from fastapi.testclient import TestClient

from app import auth, config, ingest, submissions
from app.envfile import load_env_file, parse_env_file
from app.main import SESSION_COOKIE, app
from app.database import SessionLocal
from app.models import Category, ModelOutput, Submission, Task, User
from tests.factories import make_outputs

# An id no row has, yet one every backend can store (a Postgres INTEGER key tops out here).
MISSING_ID = 2**31 - 1
# Past what SQLite's driver can bind at all: FastAPI's `int` params do not stop at that bound.
INT64_OVER = 2**63

ADMIN = config.ADMIN_TOKEN


def _client() -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


def _committed_output() -> ModelOutput:
    """A real, COMMITTED output (with its task and generator) the HTTP routes can see.

    Not the `db_session` fixture: its open write transaction holds SQLite's lock, so a route
    writing on its own connection would fail with "database is locked" instead of the behaviour
    under test."""
    with SessionLocal() as db:
        (out,) = make_outputs(db, 1)
        db.expunge(out)
        return out


def _box_glb() -> bytes:
    return trimesh.creation.box().export(file_type="glb")


# --------------------------------------------------------------------- oversized integer ids
#
# Each case: (method, url template, request kwargs builder, expected status, expected detail).
# `{id}` is substituted into the URL; the kwargs builder receives the id.

_ID_CASES = {
    "media": ("get", "/media/o/{id}.glb", lambda i: {}, 404, "Unknown output"),
    "media_lod": ("get", "/media/o/{id}.lod.glb", lambda i: {}, 404, "Unknown output"),
    "trait_page": ("get", "/trait/{id}", lambda i: {}, 404, "Unknown output"),
    "vote": (
        "post",
        "/api/vote",
        lambda i: {"json": {"comparison_id": i, "winner": "a"}},
        404,
        "Unknown comparison",
    ),
    "kvote": ("post", "/api/kvote", lambda i: {"json": {"ballot_id": i}}, 404, "Unknown ballot"),
    "flag": ("post", "/api/flag", lambda i: {"json": {"output_id": i}}, 404, "Unknown output"),
    "submit": (
        "post",
        "/api/submit",
        lambda i: {
            "data": {"task_id": str(i), "generator_slug": "hostile-gen"},
            "files": {"file": ("a.glb", b"x")},
        },
        400,
        None,  # detail names the id: checked as f"Unknown task_id {id}."
    ),
    "admin_hide": (
        "post",
        "/admin/outputs/{id}/hide",
        lambda i: {"data": {"token": ADMIN}},
        404,
        "Unknown output",
    ),
    "admin_restore": (
        "post",
        "/admin/outputs/{id}/restore",
        lambda i: {"data": {"token": ADMIN}},
        404,
        "Unknown output",
    ),
    "admin_approve": (
        "post",
        "/admin/submissions/{id}/approve",
        lambda i: {"data": {"token": ADMIN}},
        400,
        "Unknown submission.",
    ),
    "admin_reject": (
        "post",
        "/admin/submissions/{id}/reject",
        lambda i: {"data": {"token": ADMIN}},
        400,
        "Unknown submission.",
    ),
}


def _hit(case: str, ident: int):
    method, tmpl, kwargs, _status, _detail = _ID_CASES[case]
    return getattr(_client(), method)(tmpl.format(id=ident), **kwargs(ident))


def _expected_detail(case: str, ident: int) -> str:
    detail = _ID_CASES[case][4]
    return f"Unknown task_id {ident}." if detail is None else detail


@pytest.mark.parametrize("case", sorted(_ID_CASES))
def test_an_unused_in_range_id_is_an_ordinary_miss(case, monkeypatch):
    """Positive control for the xfail below: an unused id that every backend can store is looked
    up and answered as unknown, with the route's own status and detail."""
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    r = _hit(case, MISSING_ID)
    assert r.status_code == _ID_CASES[case][3]
    assert r.json()["detail"] == _expected_detail(case, MISSING_ID)


#: The admin routes bound their ids (`_PathId`, app/routes/admin.py) and answer 422, and the
#: app/routes/vote.py routes (flag, kvote, media, media_lod, vote) answer their own 404 since #319;
#: these do not.
_UNBOUNDED_ID_ROUTES = {"submit", "trait_page"}
_OVERFLOW_XFAIL = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="an integer id past 2**63-1 reaches db.get() and SQLite raises OverflowError: a 500",
)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, marks=_OVERFLOW_XFAIL) if c in _UNBOUNDED_ID_ROUTES else c
        for c in sorted(_ID_CASES)
    ],
)
def test_id_past_int64_is_refused_not_a_server_error(case, monkeypatch):
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    # positive control: an ordinary unused id, the same route answers normally
    ok = _hit(case, MISSING_ID)
    assert ok.status_code == _ID_CASES[case][3]
    # hostile: one past the column's range. An id no row can carry is an unknown id (or a 422
    # for an out-of-range parameter), never an unhandled exception.
    r = _hit(case, INT64_OVER)
    assert r.status_code in (_ID_CASES[case][3], 422), r.text[:200]


# --------------------------------------------------------------------- wrong-type vote bodies


@pytest.mark.parametrize(
    "body",
    [
        {"comparison_id": MISSING_ID, "winner": "a\n"},  # trailing newline past a `$` anchor
        {"comparison_id": MISSING_ID, "winner": "A"},
        {
            "comparison_id": MISSING_ID,
            "winner": "\N{FULLWIDTH LATIN SMALL LETTER A}",
        },  # fullwidth 'a'
        {"comparison_id": MISSING_ID, "winner": "a' OR '1'='1"},
        {"comparison_id": MISSING_ID, "winner": ""},
        {"comparison_id": MISSING_ID, "winner": None},
        {"comparison_id": MISSING_ID, "winner": ["a"]},
        {"comparison_id": "1; DROP TABLE vote", "winner": "a"},
        {"comparison_id": 1.5, "winner": "a"},
        {"comparison_id": [1], "winner": "a"},
        {"comparison_id": None, "winner": "a"},
        {"winner": "a"},
    ],
)
def test_vote_body_of_the_wrong_shape_is_a_422(body):
    c = _client()
    # positive control: the well-formed body clears validation and reaches the lookup
    ok = c.post("/api/vote", json={"comparison_id": MISSING_ID, "winner": "a"})
    assert ok.status_code == 404 and ok.json()["detail"] == "Unknown comparison"
    r = c.post("/api/vote", json=body)
    assert r.status_code == 422


@pytest.mark.parametrize(
    "raw, status",
    [
        (b"", 422),
        (b"{", 422),
        (b'{"comparison_id": 1, "winner": "a"', 422),
        (b"[]", 422),
        (b"null", 422),
        (b'{"comparison_id": 1, "winner": "a", "winner": 5}', 422),  # duplicate key, last wins
        (b"\xff\xfe\x00", 400),  # not UTF-8 at all: refused before JSON parsing
    ],
)
def test_vote_body_that_is_not_a_json_object_is_refused(raw, status):
    c = _client()
    ok = c.post("/api/vote", json={"comparison_id": MISSING_ID, "winner": "tie"})
    assert ok.status_code == 404
    r = c.post("/api/vote", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == status


def test_flag_reason_outside_the_vocabulary_is_a_422(monkeypatch):
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    c = _client()
    ok = c.post("/api/flag", json={"output_id": MISSING_ID, "reason": "failed"})
    assert ok.status_code == 404 and ok.json()["detail"] == "Unknown output"
    for reason in ("failed\n", "FAILED", "other<script>", "", "x" * 10_000):
        r = c.post("/api/flag", json={"output_id": MISSING_ID, "reason": reason})
        assert r.status_code == 422, reason


# --------------------------------------------------------------------- public submission route


def _submit(c: TestClient, task_id: int, *, filename="a.glb", data=None, meta="{}", **extra):
    form = {"task_id": str(task_id), "generator_slug": "hostile-gen", "meta": meta, **extra}
    return c.post(
        "/api/submit",
        data=form,
        files={"file": (filename, _box_glb() if data is None else data)},
    )


def _held_slots(sid: str) -> list[str]:
    with SessionLocal() as db:
        rows = db.query(Submission).filter(Submission.session_id == sid).all()
        return [s.status for s in rows]


def _submission(sid: int) -> Submission:
    with SessionLocal() as db:
        sub = db.get(Submission, sid)
        db.expunge(sub)
        return sub


@pytest.mark.parametrize(
    "filename",
    [
        "../../../../etc/cron.d/evil.glb",
        "..\\..\\windows\\evil.glb",
        "/abs/path/evil.GLB",
        "\N{RIGHT-TO-LEFT OVERRIDE}gnp.glb",  # right-to-left override
        "%2e%2e%2fevil.glb",
        "evil.glb",  # positive control rides in the same matrix
    ],
)
def test_submit_filename_never_chooses_the_storage_path(filename):
    out = _committed_output()
    c = _client()
    r = _submit(c, out.task_id, filename=filename, title="<script>alert(1)</script>")
    assert r.status_code == 200, r.text
    sub = _submission(r.json()["submission_id"])
    # Stored under a server-minted name in submissions/, whatever the client called the file.
    assert re.fullmatch(r"submissions/[0-9a-f]{32}\.glb", sub.asset_path), sub.asset_path
    assert sub.asset_format == "glb"
    assert (config.ASSET_DIR / sub.asset_path).is_file()
    # Stored verbatim as data (escaping is the template's job), not interpreted.
    assert sub.title == "<script>alert(1)</script>"


@pytest.mark.parametrize(
    "data, prefix",
    [
        (b"", "Could not parse glb asset"),
        (b"glTF", "Could not parse glb asset"),
        (b"\x00" * 64, "Could not parse glb asset"),
    ],
)
def test_submit_truncated_asset_is_a_400_and_gives_the_slot_back(data, prefix):
    out = _committed_output()
    c = _client()
    # positive control: the whole file is accepted and holds one pending slot
    ok = _submit(c, out.task_id)
    assert ok.status_code == 200
    sid = c.cookies.get(SESSION_COOKIE)
    assert _held_slots(sid) == ["pending"]
    # hostile: the same upload cut short
    r = _submit(c, out.task_id, data=data)
    assert r.status_code == 400
    assert r.json()["detail"].startswith(prefix), r.json()["detail"]
    assert _held_slots(sid) == ["pending"]  # no orphan `reserved` row


@pytest.mark.parametrize(
    "meta, detail",
    [
        ("[]", "meta must be a JSON object"),
        ('"str"', "meta must be a JSON object"),
        ("5", "meta must be a JSON object"),
        ("{", None),
        ("[" * 100_000, None),
        ('{"a": NaN', None),
    ],
)
def test_submit_meta_that_is_not_an_object_is_a_400(meta, detail):
    out = _committed_output()
    c = _client()
    ok = _submit(c, out.task_id, meta='{"note": "\N{LATIN SMALL LETTER E WITH ACUTE}\U0001f331"}')
    assert ok.status_code == 200
    r = _submit(c, out.task_id, meta=meta)
    assert r.status_code == 400
    got = r.json()["detail"]
    if detail is None:
        assert got.startswith("meta must be valid JSON: "), got
    else:
        assert got == detail


def test_submit_oversized_upload_is_a_413_and_gives_the_slot_back(monkeypatch):
    out = _committed_output()
    glb = _box_glb()
    monkeypatch.setattr(config, "SUBMIT_MAX_BYTES", len(glb))
    c = _client()
    ok = _submit(c, out.task_id, data=glb)  # exactly at the cap: accepted
    assert ok.status_code == 200
    sid = c.cookies.get(SESSION_COOKIE)
    r = _submit(c, out.task_id, data=glb + b"\x00")  # one byte over
    assert r.status_code == 413
    assert r.json()["detail"] == f"Upload exceeds {len(glb)} bytes"
    assert _held_slots(sid) == ["pending"]


def test_submit_cannot_restate_the_server_computed_provenance():
    out = _committed_output()
    c = _client()
    glb = _box_glb()
    forged = json.dumps({"sha256": "0" * 64, "submitted": False, "kind": "molecular", "x": 1})
    r = _submit(c, out.task_id, data=glb, meta=forged)
    assert r.status_code == 200
    recorded = json.loads(_submission(r.json()["submission_id"]).meta_json)
    assert recorded["sha256"] == ingest.sha256(glb)
    assert recorded["submitted"] is True
    assert recorded["kind"] == "mesh"
    assert recorded["x"] == 1  # positive control: the submitter's own keys are kept


# --------------------------------------------------------------------- admin ingest routes


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="register_output merges caller meta AFTER sha256, so meta.sha256 defeats the dedup",
)
def test_register_output_dedup_survives_a_meta_sha256(db_session):
    (out,) = make_outputs(db_session, 1)
    glb = _box_glb()
    # positive control: identical bytes, no meta -> the second call returns the first row
    a, created_a = ingest.register_output(db_session, out.task_id, "hostile-dedup-a", glb)
    b, created_b = ingest.register_output(db_session, out.task_id, "hostile-dedup-a", glb)
    assert (created_a, created_b, b.id) == (True, False, a.id)
    # hostile: the same bytes with a caller-supplied sha256 key in meta
    meta = {"sha256": "forged"}
    c, created_c = ingest.register_output(
        db_session, out.task_id, "hostile-dedup-b", glb, meta=meta
    )
    assert json.loads(c.meta_json)["sha256"] == ingest.sha256(glb)
    d, created_d = ingest.register_output(
        db_session, out.task_id, "hostile-dedup-b", glb, meta=meta
    )
    assert (created_c, created_d, d.id) == (True, False, c.id)


def _uploads() -> set[str]:
    d = config.ASSET_DIR / "uploads"
    return {p.name for p in d.iterdir()} if d.is_dir() else set()


def test_admin_output_with_unknown_task_is_refused_before_storing():
    out = _committed_output()
    c = _client()
    form = {"token": ADMIN, "task_id": str(out.task_id), "generator_id": str(out.generator_id)}
    before = _uploads()
    ok = c.post(
        "/admin/output",
        data=form,
        files={"file": ("a.glb", _box_glb())},
        follow_redirects=False,
    )
    assert ok.status_code == 303
    assert len(_uploads() - before) == 1  # positive control: one blob for one output
    before = _uploads()
    bad = {**form, "task_id": str(MISSING_ID)}
    r = c.post(
        "/admin/output",
        data=bad,
        files={"file": ("a.glb", _box_glb())},
        follow_redirects=False,
    )
    assert r.status_code in (400, 404), r.text[:200]
    assert _uploads() == before  # no orphan blob for a row that was never written


def test_admin_task_with_unknown_category_is_a_client_error():
    out = _committed_output()
    c = _client()
    with SessionLocal() as db:
        cat_id = db.get(Task, out.task_id).category_id
    form = {"token": ADMIN, "title": "hostile \N{RIGHT-TO-LEFT OVERRIDE} task", "prompt": "p"}
    ok = c.post("/admin/task", data={**form, "category_id": str(cat_id)}, follow_redirects=False)
    assert ok.status_code == 303
    r = c.post("/admin/task", data={**form, "category_id": str(MISSING_ID)}, follow_redirects=False)
    assert r.status_code in (400, 404), r.text[:200]


def test_admin_upload_extension_cannot_traverse():
    out = _committed_output()
    c = _client()
    form = {"token": ADMIN, "task_id": str(out.task_id), "generator_id": str(out.generator_id)}
    ok = c.post(
        "/admin/output",
        data=form,
        files={"file": ("ok.glb", _box_glb())},
        follow_redirects=False,
    )
    assert ok.status_code == 303
    for name in ("x.glb/../../evil", "x.g\x00lb", "x.", "noext", "x.exe", "x.glb.sh"):
        before = _uploads()
        r = c.post(
            "/admin/output", data=form, files={"file": (name, _box_glb())}, follow_redirects=False
        )
        assert r.status_code == 400, name
        assert r.json()["detail"].startswith("Unsupported format"), name
        assert _uploads() == before


def test_admin_routes_refuse_hostile_tokens():
    c = _client()
    ok = c.post("/admin/outputs/%d/hide" % MISSING_ID, data={"token": ADMIN})
    assert ok.status_code == 404  # positive control: the real token gets past the gate
    for tok in (
        "",
        " " + ADMIN,
        ADMIN + "\x00",
        ADMIN.upper() + "\N{LATIN CAPITAL LETTER I WITH DOT ABOVE}",
        "' OR 1=1 --",
        "x" * 9000,
    ):
        r = c.post("/admin/outputs/%d/hide" % MISSING_ID, data={"token": tok})
        assert r.status_code == 401, repr(tok[:20])


def test_admin_login_next_is_escaped_and_cannot_redirect_off_site():
    c = _client()
    payload = '"><script>alert(1)</script>'
    page = c.get("/admin/login", params={"next": payload})
    assert page.status_code == 200
    assert "<script>alert(1)</script>" not in page.text
    assert "&#34;&gt;&lt;script&gt;alert(1)&lt;/script&gt;" in page.text
    for target, expected in (
        ("/admin/moderation", "/admin/moderation"),  # positive control
        ("//evil.example/", "/admin"),
        ("https://evil.example", "/admin"),
        ("/admin/../evil", "/admin"),
        ("/admin\r\nSet-Cookie: x=1", "/admin"),
        ("javascript:alert(1)", "/admin"),
    ):
        r = c.post("/admin/login", data={"token": ADMIN, "next": target}, follow_redirects=False)
        assert r.status_code == 303
        assert r.headers["location"] == expected, target


# --------------------------------------------------------------------- OAuth callback


_REAL_FETCH_USERINFO = auth.fetch_userinfo


def _oauth(monkeypatch, userinfo: object) -> TestClient:
    """A client mid-login, with the provider stubbed at the HTTP layer: the real
    `fetch_userinfo` validation runs over `userinfo` as the provider's JSON body."""
    monkeypatch.setattr(config, "HF_CLIENT_ID", "client-id")
    monkeypatch.setattr(config, "HF_CLIENT_SECRET", "client-secret")
    monkeypatch.setattr(auth, "exchange_code", lambda code, redirect_uri: "access-token")
    monkeypatch.setattr(
        auth, "fetch_userinfo", lambda tok: _REAL_FETCH_USERINFO(tok, _get=lambda u, t: userinfo)
    )
    c = _client()
    c.cookies.set("bio3d_oauth_state", "state-1")
    return c


def _callback(c: TestClient, state: str = "state-1"):
    return c.get("/auth/callback", params={"code": "c", "state": state}, follow_redirects=False)


@pytest.mark.parametrize(
    "userinfo",
    [None, [], "sub", 5, {}, {"sub": ""}, {"sub": None}, {"preferred_username": "x"}],
)
def test_oauth_callback_refuses_a_userinfo_without_a_subject(monkeypatch, userinfo):
    ok = _callback(
        _oauth(
            monkeypatch,
            {"sub": uuid.uuid4().hex, "preferred_username": "\N{LATIN SMALL LETTER E WITH ACUTE}"},
        )
    )
    assert (ok.status_code, ok.headers["location"]) == (302, "/?login=ok")
    r = _callback(_oauth(monkeypatch, userinfo))
    assert (r.status_code, r.headers["location"]) == (302, "/?login=error")


def test_oauth_callback_refuses_a_state_mismatch(monkeypatch):
    c = _oauth(monkeypatch, {"sub": uuid.uuid4().hex})
    ok = _callback(c)
    assert ok.headers["location"] == "/?login=ok"
    for state in ("state-2", "", "state-1\x00", "STATE-1", "state-1 "):
        c = _oauth(monkeypatch, {"sub": uuid.uuid4().hex})
        r = _callback(c, state)
        assert (r.status_code, r.headers["location"]) == (302, "/?login=error"), repr(state)


def _username_of(hf_id: str) -> str:
    with SessionLocal() as db:
        return db.query(User).filter(User.hf_id == hf_id).one().username


@pytest.mark.parametrize("username", [{"a": 1}, ["x"], 5, True])
def test_oauth_callback_with_a_non_string_username_logs_in_without_it(monkeypatch, username):
    """The username is a display label: a claim that is not a string is skipped (falling back to
    `name`, then ""), never stored and never a 500 on the insert."""
    good = uuid.uuid4().hex
    ok = _callback(_oauth(monkeypatch, {"sub": good, "preferred_username": "ok"}))
    assert ok.headers["location"] == "/?login=ok"
    assert _username_of(good) == "ok"  # positive control
    sub = uuid.uuid4().hex
    r = _callback(_oauth(monkeypatch, {"sub": sub, "preferred_username": username}))
    assert (r.status_code, r.headers.get("location")) == (302, "/?login=ok")
    assert _username_of(sub) == ""
    sub = uuid.uuid4().hex
    r = _callback(_oauth(monkeypatch, {"sub": sub, "preferred_username": username, "name": "N"}))
    assert (r.status_code, _username_of(sub)) == (302, "N")


# --------------------------------------------------------------------- ballot reference photos


def _exempt_task(db_session) -> Task:
    """A task on the one gallery slug whose recon input photo IS shown on ballots."""
    tag = uuid.uuid4().hex[:10]
    cat = Category(slug=f"hostile-{tag}", name="Hostile")
    db_session.add(cat)
    db_session.flush()
    task = Task(category_id=cat.id, title="Hordeum vulgare \N{EM DASH} hostile audit", prompt="p")
    db_session.add(task)
    db_session.flush()
    return task


def _approved(db_session, task: Task, meta: dict) -> ModelOutput:
    """An output that took the PUBLIC path: submitted with `meta`, then approved."""
    sub = submissions.create_submission(
        db_session,
        task_id=task.id,
        generator_slug=f"hostile-{uuid.uuid4().hex[:8]}",
        data=_box_glb(),
        ext="glb",
        meta=meta,
    )
    return submissions.approve(db_session, sub.id)


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="reference_images_for_task: a non-string meta input_image raises TypeError (ballot 500)",
)
@pytest.mark.parametrize("img", [["reference/rose_ref.jpg"], {"p": "reference/rose_ref.jpg"}])
def test_submitted_input_image_of_the_wrong_type_does_not_break_the_ballot(
    img, monkeypatch, db_session
):
    from app import reference_provenance
    from app.service import reference_images_for_task
    from app.storage import get_storage

    monkeypatch.setattr(reference_provenance, "cleared_reference_images", lambda: {"rose_ref.jpg"})
    task = _exempt_task(db_session)
    _approved(db_session, task, {"input_image": "reference/rose_ref.jpg"})
    expected = [
        {
            "url": get_storage().url_for("reference/rose_ref.jpg"),
            "credit": "reconstruction input photo",
        }
    ]
    assert reference_images_for_task(db_session, task) == expected  # positive control
    out = _approved(db_session, task, {"input_image": img})
    assert json.loads(out.meta_json)["input_image"] == img  # it reached the output row verbatim
    assert reference_images_for_task(db_session, task) == expected


@pytest.mark.parametrize("raw", ["[1]", '"reference/rose_ref.jpg"', "5", "true"])
def test_output_meta_that_is_not_an_object_does_not_break_the_ballot(raw, monkeypatch, db_session):
    from app import reference_provenance
    from app.service import reference_images_for_task
    from app.storage import get_storage

    monkeypatch.setattr(reference_provenance, "cleared_reference_images", lambda: {"rose_ref.jpg"})
    task = _exempt_task(db_session)
    good = _approved(db_session, task, {"input_image": "reference/rose_ref.jpg"})
    expected = [
        {
            "url": get_storage().url_for("reference/rose_ref.jpg"),
            "credit": "reconstruction input photo",
        }
    ]
    # positive control: unparseable meta is skipped (tests/test_reference_image.py); a row that
    # parses to a non-object is malformed the same way and must be skipped too, not raise.
    db_session.add(
        ModelOutput(
            task_id=task.id,
            generator_id=good.generator_id,
            asset_path="h/1.glb",
            meta_json="not-json",
        )
    )
    db_session.flush()
    assert reference_images_for_task(db_session, task) == expected
    db_session.add(
        ModelOutput(
            task_id=task.id, generator_id=good.generator_id, asset_path="h/2.glb", meta_json=raw
        )
    )
    db_session.flush()
    assert reference_images_for_task(db_session, task) == expected


# --------------------------------------------------------------------- .env loader


def test_env_file_cannot_choose_the_database_under_any_spelling(tmp_path):
    from app.envfile import UnsafeEnvFile

    env: dict[str, str] = {}
    (tmp_path / ".env").write_text("HOSTILE_OK=1\n", encoding="utf-8")
    assert load_env_file(tmp_path, env) == ["HOSTILE_OK"]  # positive control
    for line in (
        "BIO3D_DATABASE_URL=sqlite:////tmp/study.db",
        "export BIO3D_DATABASE_URL=x",
        "  BIO3D_DB_PATH = '/srv/arena.db'  ",
        'export    BIO3D_DATA_DIR="/srv"',
    ):
        (tmp_path / ".env").write_text(f"HOSTILE_OK=1\n{line}\n", encoding="utf-8")
        with pytest.raises(UnsafeEnvFile):
            load_env_file(tmp_path, {})


def test_env_file_values_are_taken_literally():
    text = "A=$(rm -rf /)\nB=`id`\nC='\"q\"'\nD=x=y=z\nE=\N{LATIN SMALL LETTER E WITH ACUTE}\U0001f331\nF=  \n"
    assert parse_env_file(text) == {
        "A": "$(rm -rf /)",
        "B": "`id`",
        "C": '"q"',
        "D": "x=y=z",
        "E": "\N{LATIN SMALL LETTER E WITH ACUTE}\U0001f331",
        "F": "",
    }


def test_env_file_saved_with_a_bom_loads_its_first_key(tmp_path):
    env: dict[str, str] = {}
    (tmp_path / ".env").write_text("FIRST=1\nSECOND=2\n", encoding="utf-8")
    assert load_env_file(tmp_path, env) == ["FIRST", "SECOND"]  # positive control
    env = {}
    (tmp_path / ".env").write_text("FIRST=1\nSECOND=2\n", encoding="utf-8-sig")  # Windows editors
    assert load_env_file(tmp_path, env) == ["FIRST", "SECOND"]
    assert env == {"FIRST": "1", "SECOND": "2"}


@pytest.mark.parametrize("bad_line", ["=orphan", "HOSTILE\x00KEY=1"])
def test_env_file_with_an_unsettable_key_still_loads_the_rest(bad_line, tmp_path, monkeypatch):
    for k in ("HOSTILE_ENV_A", "HOSTILE_ENV_B"):
        monkeypatch.setenv(k, "placeholder")
        monkeypatch.delenv(k)  # registered with monkeypatch, so teardown restores "absent"
    (tmp_path / ".env").write_text("HOSTILE_ENV_A=1\n", encoding="utf-8")
    assert load_env_file(tmp_path) == ["HOSTILE_ENV_A"]  # positive control, real os.environ
    assert os.environ["HOSTILE_ENV_A"] == "1"
    (tmp_path / ".env").write_text(f"{bad_line}\nHOSTILE_ENV_B=2\n", encoding="utf-8")
    assert load_env_file(tmp_path) == ["HOSTILE_ENV_B"]
    assert os.environ["HOSTILE_ENV_B"] == "2"
