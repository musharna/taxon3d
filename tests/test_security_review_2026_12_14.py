"""Web-surface security review, 2026-12-14: one test per reachable finding.

Each test drives the real route and also asserts the legitimate request still succeeds, so a fix
that simply refuses everything cannot pass.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config
from app.assets_gen import build_asset
from app.database import SessionLocal
from app.main import app
from app.models import ModelOutput, Submission
from app.seed import seed_all


def setup_module(_module):
    seed_all(force=True)


def _glb() -> bytes:
    p = Path(tempfile.mkdtemp(prefix="bio3d_sec_")) / "x.glb"
    build_asset("flower", 1, p)
    return p.read_bytes()


def _task_id() -> str:
    """A seeded task's id. Not a literal 1: ids follow the engine's sequence, which on Postgres
    keeps counting across the suite's drop-and-reseed."""
    from app.models import Task

    with SessionLocal() as db:
        return str(db.query(Task.id).order_by(Task.id).first()[0])


def _submit(client: TestClient, meta: str | None = None):
    data = {"task_id": _task_id(), "generator_slug": "sec-review-gen", "title": "t"}
    if meta is not None:
        data["meta"] = meta
    return client.post(
        "/api/submit", data=data, files={"file": ("x.glb", _glb(), "model/gltf-binary")}
    )


def _stored_submissions() -> set[str]:
    d = config.ASSET_DIR / "submissions"
    return {p.name for p in d.iterdir()} if d.is_dir() else set()


# --- /api/submit `meta` ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "meta", ["[1]", "5", '"text"', "[" * 100_000], ids=["list", "int", "str", "deep"]
)
def test_submit_rejects_non_object_meta_without_storing_the_upload(meta):
    client = TestClient(app, raise_server_exceptions=False)
    before = _stored_submissions()
    r = _submit(client, meta)
    assert r.status_code == 400, r.text
    assert _stored_submissions() == before, "a refused submission must not leave a blob behind"
    # positive control: an object is still accepted, and its keys still reach the record
    ok = _submit(client, json.dumps({"pipeline": "v2"}))
    assert ok.status_code == 200, ok.text
    with SessionLocal() as db:
        stored = json.loads(db.get(Submission, ok.json()["submission_id"]).meta_json)
    assert stored["pipeline"] == "v2"


def test_submit_meta_cannot_overwrite_server_computed_provenance():
    client = TestClient(app)
    data = _glb()
    r = client.post(
        "/api/submit",
        data={
            "task_id": _task_id(),
            "generator_slug": "sec-review-gen",
            "meta": json.dumps(
                {"sha256": "0" * 64, "submitted": False, "vertices": 1, "note": "x"}
            ),
        },
        files={"file": ("x.glb", data, "model/gltf-binary")},
    )
    assert r.status_code == 200, r.text
    with SessionLocal() as db:
        stored = json.loads(db.get(Submission, r.json()["submission_id"]).meta_json)
    import hashlib

    assert stored["sha256"] == hashlib.sha256(data).hexdigest()
    assert stored["submitted"] is True
    assert stored["vertices"] > 1
    # positive control: the submitter's own, non-reserved key is kept
    assert stored["note"] == "x"


# --- submission volume -----------------------------------------------------------------------


def test_submit_has_its_own_rate_budget_not_the_vote_budget(monkeypatch):
    """A submission stores up to SUBMIT_MAX_BYTES; it must not ride the per-session VOTE budget."""
    # raising=False: the two knobs are what the fix introduces; on the unfixed code they are
    # ignored, which is exactly what this test must catch.
    monkeypatch.setattr(config, "VOTE_RATE_LIMIT", 60)
    monkeypatch.setattr(config, "SUBMIT_RATE_LIMIT", 3, raising=False)
    monkeypatch.setattr(config, "SUBMIT_MAX_PENDING", 1000, raising=False)  # isolate the rate cap
    client = TestClient(app)
    codes = [_submit(client).status_code for _ in range(4)]
    # positive control: the budget's worth of submissions is accepted
    assert codes == [200, 200, 200, 429]


def test_submit_caps_pending_submissions_per_session(monkeypatch):
    monkeypatch.setattr(config, "SUBMIT_RATE_LIMIT", 1000, raising=False)  # isolate the cap
    monkeypatch.setattr(config, "SUBMIT_MAX_PENDING", 2, raising=False)
    client = TestClient(app)
    first = _submit(client)
    assert first.status_code == 200
    assert _submit(client).status_code == 200
    assert _submit(client).status_code == 429
    # positive control: once a moderator clears one, the same session may submit again
    rej = client.post(
        f"/admin/submissions/{first.json()['submission_id']}/reject",
        data={"token": config.ADMIN_TOKEN},
        follow_redirects=False,
    )
    assert rej.status_code == 303
    assert _submit(client).status_code == 200


def test_pending_cap_holds_under_concurrent_submissions(monkeypatch):
    """The cap is a reservation, not a check: requests in flight at once must not all see the
    same stale count. The handler awaits the upload between the check and the commit, so
    concurrent requests from one session interleave exactly there."""
    import asyncio
    import uuid

    import httpx

    cap, burst = 2, 6
    monkeypatch.setattr(config, "SUBMIT_RATE_LIMIT", 1000)  # above the cap, so only it binds
    monkeypatch.setattr(config, "SUBMIT_MAX_PENDING", cap)
    sid = uuid.uuid4().hex
    # Over Starlette's 1 MB in-memory spool, so the upload is rolled to disk and `file.read` really
    # yields to the event loop (an in-memory upload is read without suspending). A PDB because its
    # validation is a line scan, so the size costs nothing.
    atom = "ATOM      1  CA  ALA A   1      11.104   6.134  -6.504  1.00  0.00           C\n"
    pdb = (atom * 20_000).encode()
    assert len(pdb) > 1024 * 1024
    before = _stored_submissions()

    async def burst_from_one_session() -> list[int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", cookies={"bio3d_session": sid}
        ) as ac:
            rs = await asyncio.gather(
                *(
                    ac.post(
                        "/api/submit",
                        data={"task_id": _task_id(), "generator_slug": "sec-review-gen"},
                        files={"file": ("x.pdb", pdb, "chemical/x-pdb")},
                    )
                    for _ in range(burst)
                )
            )
        return [r.status_code for r in rs]

    codes = asyncio.run(burst_from_one_session())
    with SessionLocal() as db:
        held = (
            db.query(Submission)
            .filter(Submission.session_id == sid, Submission.status == "pending")
            .count()
        )
    assert held <= cap, f"{held} pending submissions held for one session, cap {cap}: {codes}"
    # positive control: the submissions under the cap succeed, and only they store a blob
    assert sorted(codes) == [200] * cap + [429] * (burst - cap)
    assert held == cap
    assert len(_stored_submissions() - before) == cap


def test_a_failed_submission_gives_its_reserved_slot_back(monkeypatch):
    """The slot is claimed before the upload is read, so a request that then fails (here, bytes
    that do not parse) must release it, or a session would lose its slots to its own bad files."""
    monkeypatch.setattr(config, "SUBMIT_RATE_LIMIT", 1000)
    monkeypatch.setattr(config, "SUBMIT_MAX_PENDING", 1)
    client = TestClient(app)
    bad = client.post(
        "/api/submit",
        data={"task_id": _task_id(), "generator_slug": "sec-review-gen"},
        files={"file": ("x.glb", b"not a glb", "model/gltf-binary")},
    )
    assert bad.status_code == 400
    sid = client.cookies.get("bio3d_session")
    with SessionLocal() as db:
        assert db.query(Submission).filter(Submission.session_id == sid).count() == 0
    # positive control: the one slot is still free for a valid submission, and then it is taken
    assert _submit(client).status_code == 200
    assert _submit(client).status_code == 429


# --- admin token comparison ------------------------------------------------------------------


def test_non_ascii_admin_token_is_refused_not_a_server_error():
    client = TestClient(app, raise_server_exceptions=False)
    assert (
        client.post("/admin/login", data={"token": "é"}, follow_redirects=False).status_code == 401
    )
    r = client.post(
        "/api/categories",
        headers={"X-Admin-Token": "é".encode("utf-8")},
        json={"slug": "sec-review"},
    )
    assert r.status_code == 401
    # positive control: the real token still logs in
    ok = client.post("/admin/login", data={"token": config.ADMIN_TOKEN}, follow_redirects=False)
    assert ok.status_code == 303


def test_non_ascii_admin_cookie_on_hidden_media_is_404_not_500():
    with SessionLocal() as db:
        out = next(
            o for o in db.query(ModelOutput).all() if (config.ASSET_DIR / o.asset_path).is_file()
        )
        out.hidden_at = out.created
        db.commit()
        oid, ext = out.id, out.asset_format
    try:
        client = TestClient(app, raise_server_exceptions=False)
        r = client.get(f"/media/o/{oid}.{ext}", headers={"Cookie": "bio3d_admin=é".encode("utf-8")})
        assert r.status_code == 404
        # positive control: the real admin cookie is still let through to the hidden output
        admin = TestClient(app, raise_server_exceptions=False)
        admin.cookies.set("bio3d_admin", config.ADMIN_TOKEN)
        assert admin.get(f"/media/o/{oid}.{ext}").status_code == 200
    finally:
        with SessionLocal() as db:
            db.get(ModelOutput, oid).hidden_at = None
            db.commit()
