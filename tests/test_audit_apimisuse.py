"""API-misuse audit: calls made twice, in the wrong order, with the wrong types or after close.

Each test asks whether the misuse gets a clear refusal rather than a 500 or silent corruption,
and each carries a positive control showing the valid call still works. A test marked
`xfail(strict=True)` reproduces a real bug in the current code; when the bug is fixed it starts
passing, the strict marker turns that into a failure, and the marker comes off.

Nothing here reaches the network, a subprocess, Blender or a GPU: HTTP goes through
`httpx.MockTransport` or FastAPI's in-process `TestClient`, and storage writes are recorded by
a stand-in backend wherever the test needs to see exactly what was written.
"""

from __future__ import annotations

import hashlib
import json
import uuid

import httpx
import pytest
import trimesh
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import config, ingest
from app.database import SessionLocal, init_db
from app.main import SESSION_COOKIE, app
from app.models import (
    Category,
    Comparison,
    Criterion,
    Generator,
    KBallot,
    ModelOutput,
    Task,
    Vote,
)
from tests.factories import make_outputs


def setup_module(_m):
    init_db()


def _tag() -> str:
    return uuid.uuid4().hex[:10]


def _box_glb() -> bytes:
    return trimesh.creation.box().export(file_type="glb")


class _RecordingStorage:
    """A storage backend that keeps every save in memory, so a test sees exactly what was
    written (and that nothing was) without reading a shared asset directory."""

    remote = False

    def __init__(self) -> None:
        self.saved: dict[str, bytes] = {}

    def save(self, rel_path: str, data: bytes) -> None:
        self.saved[rel_path] = data

    def url_for(self, rel_path: str) -> str:
        return f"/assets/{rel_path}"

    def read(self, rel_path: str) -> bytes:
        return self.saved[rel_path]

    def exists(self, rel_path: str) -> bool:
        return rel_path in self.saved

    def size(self, rel_path: str) -> int | None:
        return len(self.saved[rel_path]) if rel_path in self.saved else None


def _admin_client() -> TestClient:
    # raise_server_exceptions=False: the point of several tests is WHICH status a misuse gets,
    # and a 500 must be observable as a 500 rather than re-raised into the test.
    return TestClient(app, raise_server_exceptions=False)


# --- admin form routes: the same create posted twice ---------------------------------------

_CREATE_ROUTES = {
    "/admin/category": Category,
    "/admin/criterion": Criterion,
    "/admin/generator": Generator,
}


@pytest.mark.parametrize("route", sorted(_CREATE_ROUTES))
def test_admin_create_route_creates_one_row_for_a_new_slug(route):
    """Positive control for the duplicate tests below: a fresh slug is created exactly once."""
    slug = f"am-{_tag()}"
    c = _admin_client()
    r = c.post(
        route,
        data={"token": config.ADMIN_TOKEN, "slug": slug, "name": "First"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert r.headers["location"] == "/admin"
    model = _CREATE_ROUTES[route]
    with SessionLocal() as db:
        rows = db.execute(select(model).where(model.slug == slug)).scalars().all()
    assert [(row.slug, row.name) for row in rows] == [(slug, "First")]


@pytest.mark.xfail(
    strict=True,
    reason="admin create routes add a row with a UNIQUE slug unchecked; a repeat is a 500",
)
@pytest.mark.parametrize("route", sorted(_CREATE_ROUTES))
def test_admin_create_route_refuses_a_repeated_slug_with_a_client_error(route):
    slug = f"am-{_tag()}"
    c = _admin_client()
    first = c.post(
        route,
        data={"token": config.ADMIN_TOKEN, "slug": slug, "name": "First"},
        follow_redirects=False,
    )
    assert first.status_code == 303  # positive control: the first post is accepted
    again = c.post(
        route,
        data={"token": config.ADMIN_TOKEN, "slug": slug, "name": "Second"},
        follow_redirects=False,
    )
    # A repeated slug is the operator's mistake (a double-submitted form, a re-run script), so
    # it should be refused as one: a 4xx that names the slug, not an Internal Server Error.
    assert again.status_code in (400, 409), (again.status_code, again.text[:120])
    assert slug in again.text
    model = _CREATE_ROUTES[route]
    with SessionLocal() as db:
        rows = db.execute(select(model).where(model.slug == slug)).scalars().all()
    assert [(row.slug, row.name) for row in rows] == [(slug, "First")]


# --- admin form routes: a child created before (or without) its parent ----------------------


def test_admin_task_with_a_real_category_id_is_created():
    with SessionLocal() as db:
        cat = Category(slug=f"am-{_tag()}", name="Parent")
        db.add(cat)
        db.commit()
        cat_id = cat.id
    title = f"Task {_tag()}"
    r = _admin_client().post(
        "/admin/task",
        data={"token": config.ADMIN_TOKEN, "category_id": cat_id, "title": title, "prompt": "p"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    with SessionLocal() as db:
        rows = db.execute(select(Task).where(Task.title == title)).scalars().all()
    assert [(t.category_id, t.prompt) for t in rows] == [(cat_id, "p")]


@pytest.mark.xfail(
    strict=True,
    reason="/admin/task inserts an unknown category_id unchecked; the FK failure is a 500",
)
def test_admin_task_with_an_unknown_category_id_is_a_client_error():
    with SessionLocal() as db:
        missing = (
            db.execute(select(Category.id).order_by(Category.id.desc())).scalar() or 0
        ) + 1000
    title = f"Task {_tag()}"
    r = _admin_client().post(
        "/admin/task",
        data={"token": config.ADMIN_TOKEN, "category_id": missing, "title": title, "prompt": "p"},
        follow_redirects=False,
    )
    with SessionLocal() as db:
        assert db.execute(select(Task).where(Task.title == title)).scalars().all() == []
    assert r.status_code in (400, 404), (r.status_code, r.text[:120])
    assert str(missing) in r.text


def _post_admin_output(monkeypatch, task_id: int, generator_id: int):
    from app.routes import admin as admin_routes

    rec = _RecordingStorage()
    monkeypatch.setattr(admin_routes, "storage", rec)
    r = _admin_client().post(
        "/admin/output",
        data={"token": config.ADMIN_TOKEN, "task_id": task_id, "generator_id": generator_id},
        files={"file": ("x.glb", _box_glb(), "model/gltf-binary")},
        follow_redirects=False,
    )
    return r, rec


def test_admin_output_with_real_ids_stores_one_blob_and_one_row(monkeypatch):
    with SessionLocal() as db:
        (o,) = make_outputs(db, 1)
        task_id, gen_id = o.task_id, o.generator_id
    r, rec = _post_admin_output(monkeypatch, task_id, gen_id)
    assert r.status_code == 303
    assert len(rec.saved) == 1
    (key,) = rec.saved
    assert key.startswith("uploads/") and key.endswith(".glb")
    assert rec.saved[key] == _box_glb()
    with SessionLocal() as db:
        rows = db.execute(select(ModelOutput).where(ModelOutput.asset_path == key)).scalars().all()
    assert [(row.task_id, row.generator_id, row.asset_format) for row in rows] == [
        (task_id, gen_id, "glb")
    ]


@pytest.mark.xfail(
    strict=True,
    reason="/admin/output saves the blob before inserting the row; unknown ids leave an orphan + 500",
)
@pytest.mark.parametrize("which", ["task_id", "generator_id"])
def test_admin_output_with_an_unknown_parent_id_stores_nothing(monkeypatch, which):
    with SessionLocal() as db:
        (o,) = make_outputs(db, 1)
        ids = {"task_id": o.task_id, "generator_id": o.generator_id}
        top = db.execute(select(Task.id).order_by(Task.id.desc())).scalar()
        top_gen = db.execute(select(Generator.id).order_by(Generator.id.desc())).scalar()
    ids[which] = max(top, top_gen) + 1000
    r, rec = _post_admin_output(monkeypatch, ids["task_id"], ids["generator_id"])
    # The refused upload must leave no blob behind: nothing references it, and nothing will
    # ever clean it up.
    assert rec.saved == {}
    assert r.status_code in (400, 404), (r.status_code, r.text[:120])


# --- ingest.register_output: the same bytes registered twice --------------------------------


def _ingest_task(db) -> Task:
    cat = ingest.upsert_category(db, f"am-{_tag()}")
    task = ingest.create_task(db, cat.slug, f"Task {_tag()}", "p")
    db.commit()
    return task


def test_register_output_twice_with_the_same_bytes_dedups(monkeypatch):
    rec = _RecordingStorage()
    monkeypatch.setattr(ingest, "get_storage", lambda: rec)
    glb = _box_glb()
    with SessionLocal() as db:
        task = _ingest_task(db)
        gen = f"am-gen-{_tag()}"
        first, created_first = ingest.register_output(
            db, task.id, gen, glb, meta={"seed": 7}, source="procedural:audit"
        )
        again, created_again = ingest.register_output(
            db, task.id, gen, glb, meta={"seed": 7}, source="procedural:audit"
        )
        db.commit()
        assert (created_first, created_again) == (True, False)
        assert again.id == first.id
        assert json.loads(first.meta_json)["sha256"] == hashlib.sha256(glb).hexdigest()
        assert json.loads(first.meta_json)["seed"] == 7
    assert len(rec.saved) == 1


@pytest.mark.xfail(
    strict=True,
    reason="register_output merges caller meta after its own sha256, so meta['sha256'] defeats dedup",
)
def test_register_output_dedup_cannot_be_overridden_by_caller_meta(monkeypatch):
    # A pipeline that forwards an upstream manifest's fields as `meta` (a source hash among
    # them) is ordinary use. The dedup key is the server's digest of the bytes; caller meta
    # must not replace it, or every re-post of identical bytes stores a second copy.
    rec = _RecordingStorage()
    monkeypatch.setattr(ingest, "get_storage", lambda: rec)
    glb = _box_glb()
    meta = {"sha256": "digest-of-the-upstream-source-file", "seed": 7}
    with SessionLocal() as db:
        task = _ingest_task(db)
        gen = f"am-gen-{_tag()}"
        first, created_first = ingest.register_output(
            db, task.id, gen, glb, meta=dict(meta), source="procedural:audit"
        )
        assert created_first is True  # positive control: the first post registers
        again, created_again = ingest.register_output(
            db, task.id, gen, glb, meta=dict(meta), source="procedural:audit"
        )
        db.commit()
        n_rows = len(
            db.execute(select(ModelOutput).where(ModelOutput.task_id == task.id)).scalars().all()
        )
        stored_digest = json.loads(first.meta_json)["sha256"]
    assert (created_again, again.id, n_rows, len(rec.saved)) == (False, first.id, 1, 1)
    assert stored_digest == hashlib.sha256(glb).hexdigest()


# --- /api/kvote: the same ballot resolved twice ---------------------------------------------


def _seed_ballot(session_id: str, n: int = 3) -> tuple[int, list[int]]:
    with SessionLocal() as db:
        outs = make_outputs(db, n)
        crit = Criterion(slug=f"am-{_tag()}", name="Audit criterion")
        db.add(crit)
        db.flush()
        ballot = KBallot(
            task_id=outs[0].task_id,
            criterion_id=crit.id,
            session_id=session_id,
            output_ids_json=json.dumps([o.id for o in outs]),
        )
        db.add(ballot)
        db.commit()
        return ballot.id, [o.id for o in outs]


def _ballot_votes(ballot_id: int) -> list[tuple[int, int, str]]:
    with SessionLocal() as db:
        rows = db.execute(
            select(Comparison.output_a_id, Comparison.output_b_id, Vote.winner)
            .join(Vote, Vote.comparison_id == Comparison.id)
            .where(Comparison.ballot_id == ballot_id)
            .order_by(Comparison.id)
        ).all()
    return [tuple(r) for r in rows]


def _no_follow_up_ballot(monkeypatch):
    """The vote routes embed the next ballot in their reply; that ballot is not under test here,
    and building it needs the seeded corpus, so it is stubbed out."""
    from app.routes import vote as vote_routes

    monkeypatch.setattr(vote_routes, "_build_ballot", lambda *a, **k: None)


def test_kvote_resolved_twice_is_refused_and_records_once(monkeypatch):
    from app import integrity

    monkeypatch.setattr(integrity, "check_rate_limit", lambda sid: True)
    monkeypatch.setattr(integrity, "check_ip_rate_limit", lambda ip: True)
    _no_follow_up_ballot(monkeypatch)
    sid = f"am-{uuid.uuid4().hex}"
    bid, ids = _seed_ballot(sid)
    c = TestClient(app, cookies={SESSION_COOKIE: sid})
    first = c.post("/api/kvote", json={"ballot_id": bid, "best_output_id": ids[1]})
    assert first.status_code == 200, first.text
    expected = [(ids[1], ids[0], "a"), (ids[1], ids[2], "a")]
    assert _ballot_votes(bid) == expected
    again = c.post("/api/kvote", json={"ballot_id": bid, "best_output_id": ids[2]})
    assert again.status_code == 409
    assert again.json() == {"detail": "Ballot already resolved"}
    assert _ballot_votes(bid) == expected  # the refused repeat added nothing
    with SessionLocal() as db:
        ballot = db.get(KBallot, bid)
        assert (ballot.resolved, ballot.best_output_id) == (True, ids[1])


def test_kvote_best_output_not_on_the_ballot_is_refused(monkeypatch):
    from app import integrity

    monkeypatch.setattr(integrity, "check_rate_limit", lambda sid: True)
    monkeypatch.setattr(integrity, "check_ip_rate_limit", lambda ip: True)
    _no_follow_up_ballot(monkeypatch)
    sid = f"am-{uuid.uuid4().hex}"
    bid, ids = _seed_ballot(sid)
    c = TestClient(app, cookies={SESSION_COOKIE: sid})
    stranger = max(ids) + 1000
    r = c.post("/api/kvote", json={"ballot_id": bid, "best_output_id": stranger})
    assert r.status_code == 400
    assert r.json() == {"detail": "best_output_id not among the shown outputs"}
    assert _ballot_votes(bid) == []
    with SessionLocal() as db:
        assert db.get(KBallot, bid).resolved is False
    # positive control: the same ballot still resolves with an id that was shown
    ok = c.post("/api/kvote", json={"ballot_id": bid, "best_output_id": None})
    assert ok.status_code == 200
    with SessionLocal() as db:
        ballot = db.get(KBallot, bid)
        assert (ballot.resolved, ballot.best_output_id) == (True, None)
    assert _ballot_votes(bid) == []  # "all bad" records no relation


# --- app.client.Taxon3DClient: use after close, a missing file ------------------------------


def _client_with(monkeypatch, handler):
    """A Taxon3DClient whose httpx.Client runs on a MockTransport, and the list of requests."""
    from app import client as client_mod

    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    real = httpx.Client
    monkeypatch.setattr(
        client_mod.httpx,
        "Client",
        lambda **kw: real(transport=httpx.MockTransport(record), **kw),
    )
    return client_mod.Taxon3DClient("http://arena.test/", admin_token="tok"), seen


def test_client_after_close_raises_and_sends_nothing(monkeypatch):
    c, seen = _client_with(monkeypatch, lambda req: httpx.Response(200, json={"status": "ok"}))
    assert c.health() == {"status": "ok"}  # positive control
    assert [(r.method, str(r.url), r.headers["x-admin-token"]) for r in seen] == [
        ("GET", "http://arena.test/healthz", "tok")
    ]
    c.close()
    with pytest.raises(RuntimeError, match="client has been closed"):
        c.health()
    c.close()  # a second close is a no-op, not an error
    assert len(seen) == 1


def test_client_register_output_with_a_missing_file_sends_nothing(monkeypatch, tmp_path):
    c, seen = _client_with(monkeypatch, lambda req: httpx.Response(200, json={"id": 1}))
    missing = tmp_path / "never-baked.glb"
    with pytest.raises(FileNotFoundError):
        c.register_output(5, "gen", missing)
    assert seen == []
    # positive control: once the file exists the upload goes out, with the token as a header
    missing.write_bytes(b"glTF")
    assert c.register_output(5, "gen", missing, meta={"seed": 7}) == {"id": 1}
    (req,) = seen
    assert (req.method, str(req.url), req.headers["x-admin-token"]) == (
        "POST",
        "http://arena.test/api/outputs",
        "tok",
    )
    body = req.read()
    assert b'name="task_id"\r\n\r\n5\r\n' in body
    assert b'name="meta"\r\n\r\n{"seed": 7}\r\n' in body


# --- mesh_compress / mesh_lod: the destination is the source ---------------------------------


def _copying_tool(calls: list):
    """Stand-in for the gltf-transform subprocess: every command is [node, cli, verb, src, dst,
    ...] and the stand-in copies src to dst, as a pass that changes nothing would."""
    import subprocess
    from pathlib import Path

    def run(cmd, **_kw):
        calls.append(cmd[2])
        Path(cmd[4]).write_bytes(Path(cmd[3]).read_bytes())
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return run


def _sphere_glb() -> bytes:
    return trimesh.creation.icosphere(subdivisions=3).export(file_type="glb")


def test_compress_glb_into_a_separate_destination_leaves_the_source(monkeypatch, tmp_path):
    import subprocess

    from app import mesh_compress

    calls: list = []
    monkeypatch.setattr(subprocess, "run", _copying_tool(calls))
    glb = _sphere_glb()
    src, dst = tmp_path / "a.glb", tmp_path / "out" / "a.glb"
    dst.parent.mkdir()
    src.write_bytes(glb)
    res = mesh_compress.compress_glb(src, dst, node="node", cli_entry="cli.js")
    assert calls == ["draco"]
    # A copy did not shrink, so the result is not kept and the candidate is removed; the
    # original stays exactly as it was.
    assert res == mesh_compress.CompressionResult(len(glb), len(glb), kept=False)
    assert (src.read_bytes() == glb, dst.exists()) == (True, False)


@pytest.mark.xfail(
    strict=True,
    reason="compress_glb(p, p) lets the tool overwrite p, then unlinks dst==p: the original is deleted",
)
def test_compress_glb_refuses_to_write_over_its_source(monkeypatch, tmp_path):
    import subprocess

    from app import mesh_compress

    monkeypatch.setattr(subprocess, "run", _copying_tool([]))
    glb = _sphere_glb()
    src = tmp_path / "a.glb"
    src.write_bytes(glb)
    try:
        mesh_compress.compress_glb(src, src, node="node", cli_entry="cli.js")
    except ValueError:
        pass  # refusing the call outright is the clear answer
    # "Originals never move": whatever the call does, the source must survive it.
    assert src.is_file() and src.read_bytes() == glb


def test_generate_lod_into_a_separate_destination_leaves_the_source(monkeypatch, tmp_path):
    import subprocess

    from app import mesh_lod

    calls: list = []
    monkeypatch.setattr(subprocess, "run", _copying_tool(calls))
    glb = _sphere_glb()
    src, dst = tmp_path / "a.glb", tmp_path / "a.lod.glb"
    src.write_bytes(glb)
    res = mesh_lod.generate_lod(src, dst, node="node", cli_entry="cli.js")
    assert calls == ["weld", "simplify", "draco"]
    assert (res.kept, res.source_bytes, res.lod_bytes) == (False, len(glb), len(glb))
    assert (src.read_bytes() == glb, dst.exists()) == (True, False)


@pytest.mark.xfail(
    strict=True,
    reason="generate_lod(p, p) writes the draco output over p, then unlinks dst==p: the original is deleted",
)
def test_generate_lod_refuses_to_write_over_its_source(monkeypatch, tmp_path):
    import subprocess

    from app import mesh_lod

    monkeypatch.setattr(subprocess, "run", _copying_tool([]))
    glb = _sphere_glb()
    src = tmp_path / "a.glb"
    src.write_bytes(glb)
    try:
        mesh_lod.generate_lod(src, src, node="node", cli_entry="cli.js")
    except ValueError:
        pass
    assert src.is_file() and src.read_bytes() == glb


# --- the LOD media route for an output that is not a GLB -------------------------------------


def _output_at(asset_path: str) -> int:
    with SessionLocal() as db:
        (o,) = make_outputs(db, 1)
        o.asset_path = asset_path
        o.asset_format = asset_path.rsplit(".", 1)[-1]
        db.commit()
        return o.id


def test_lod_route_serves_a_glbs_lod_and_404s_when_there_is_none():
    from app import web_common

    assert web_common.storage.root == config.ASSET_DIR  # the route reads this same tree
    tag = _tag()
    with_lod = _output_at(f"audit/{tag}-a.glb")
    without = _output_at(f"audit/{tag}-b.glb")
    web_common.storage.save(f"audit/{tag}-a.glb", b"full mesh A")
    web_common.storage.save(f"audit/{tag}-a.lod.glb", b"lod of A")
    web_common.storage.save(f"audit/{tag}-b.glb", b"full mesh B")
    c = TestClient(app)
    r = c.get(f"/media/o/{with_lod}.lod.glb")
    assert (r.status_code, r.content) == (200, b"lod of A")
    r = c.get(f"/media/o/{without}.lod.glb")
    assert (r.status_code, r.json()) == (404, {"detail": "No LOD for this output"})


@pytest.mark.xfail(
    strict=True,
    reason="mesh_lod.lod_path returns a non-GLB path unchanged, so the LOD route serves the full asset",
)
@pytest.mark.parametrize("ext", ["ply", "pdb"])
def test_lod_route_does_not_serve_the_full_asset_of_a_non_glb(ext):
    from app import web_common

    tag = _tag()
    oid = _output_at(f"audit/{tag}.{ext}")
    web_common.storage.save(f"audit/{tag}.{ext}", b"the whole full-size asset")
    c = TestClient(app)
    assert c.get(f"/media/o/{oid}.{ext}").content == b"the whole full-size asset"  # control
    # The route's own contract: "404 rather than falling back to the full mesh".
    r = c.get(f"/media/o/{oid}.lod.glb")
    assert (r.status_code, r.content[:9]) == (404, b'{"detail"'), r.content[:40]
    assert r.json() == {"detail": "No LOD for this output"}


# --- mesh_subject: a name given as a str, and a backup taken twice ---------------------------


def _named_scene_glb(path, names=("Body", "Cylinder", "Plinth")) -> None:
    scene = trimesh.Scene()
    for i, name in enumerate(names):
        box = trimesh.creation.box(extents=(1.0, 1.0 + i, 1.0))
        box.apply_translation((3.0 * i, 0.0, 0.0))
        scene.add_geometry(box, geom_name=name, node_name=name)
    path.write_bytes(scene.export(file_type="glb"))


def _geometry_names(path) -> list[str]:
    return sorted(trimesh.load(str(path), file_type="glb", force="scene").geometry)


def test_strip_named_geometry_with_a_list_of_names(tmp_path):
    from app import mesh_subject

    glb = tmp_path / "m.glb"
    _named_scene_glb(glb)
    res = mesh_subject.strip_named_geometry_from_glb(glb, ["Plinth"], apply=False)
    assert res == {"file": "m.glb", "action": "would_strip", "stripped": ["Plinth"], "kept": 2}
    res = mesh_subject.strip_named_geometry_from_glb(glb, ["NotThere"], apply=False)
    assert res == {"file": "m.glb", "action": "skip_absent"}


@pytest.mark.xfail(
    strict=True,
    reason="strip_named_geometry_from_glb iterates a str name char by char and reports skip_absent",
)
def test_strip_named_geometry_with_a_bare_str_name_is_not_silently_absent(tmp_path):
    from app import mesh_subject

    glb = tmp_path / "m.glb"
    _named_scene_glb(glb)
    try:
        res = mesh_subject.strip_named_geometry_from_glb(glb, "Plinth", apply=False)
    except (TypeError, ValueError):
        return  # refusing a bare str is a clear answer
    # Otherwise it must mean the one name it spells, not six one-letter names.
    assert res == {"file": "m.glb", "action": "would_strip", "stripped": ["Plinth"], "kept": 2}


def test_strip_named_geometry_backs_up_the_original_on_first_apply(tmp_path):
    from app import mesh_subject

    glb, backups = tmp_path / "m.glb", tmp_path / "bak"
    _named_scene_glb(glb)
    res = mesh_subject.strip_named_geometry_from_glb(
        glb, ["Plinth"], apply=True, backup_dir=backups
    )
    assert res == {"file": "m.glb", "action": "stripped", "stripped": ["Plinth"], "kept": 2}
    assert _geometry_names(glb) == ["Body", "Cylinder"]
    assert _geometry_names(backups / "m.glb") == ["Body", "Cylinder", "Plinth"]


@pytest.mark.xfail(
    strict=True,
    reason="a second strip into the same backup_dir overwrites the original backup with the stripped file",
)
def test_strip_named_geometry_second_apply_keeps_the_original_backup(tmp_path):
    from app import mesh_subject

    glb, backups = tmp_path / "m.glb", tmp_path / "bak"
    _named_scene_glb(glb)
    mesh_subject.strip_named_geometry_from_glb(glb, ["Plinth"], apply=True, backup_dir=backups)
    assert _geometry_names(backups / "m.glb") == ["Body", "Cylinder", "Plinth"]  # control
    # The docstring invites re-running a partly-applied batch; a second pass over the same file
    # must not replace the only copy of the original with an already-stripped one.
    res = mesh_subject.strip_named_geometry_from_glb(
        glb, ["Cylinder"], apply=True, backup_dir=backups
    )
    assert res["action"] == "stripped"
    assert _geometry_names(glb) == ["Body"]
    assert _geometry_names(backups / "m.glb") == ["Body", "Cylinder", "Plinth"]


# --- texture_downscale: a cap that is not a size ---------------------------------------------


def test_target_size_caps_the_long_edge_and_keeps_aspect():
    from app.texture_downscale import target_size

    assert target_size((64, 32), 16) == (16, 8)
    assert target_size((32, 64), 16) == (8, 16)
    assert target_size((16, 8), 16) is None


@pytest.mark.xfail(
    strict=True,
    reason="texture_downscale.target_size accepts max_dim<=0 and shrinks every texture to 1x1",
)
@pytest.mark.parametrize("max_dim", [0, -100])
def test_target_size_refuses_a_cap_below_one(max_dim):
    from app.texture_downscale import target_size

    with pytest.raises(ValueError, match="max_dim"):
        target_size((64, 32), max_dim)


# --- judge_render.tile_contact_sheet: a tile count that is not the grid ----------------------


def _solid_png(rgb) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (10, 10), rgb).save(buf, format="PNG")
    return buf.getvalue()


_TILE_COLOURS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (9, 9, 9)]


def test_tile_contact_sheet_places_each_tile_row_major():
    import io

    from PIL import Image

    from app.judge_render import tile_contact_sheet

    sheet = Image.open(
        io.BytesIO(tile_contact_sheet([_solid_png(c) for c in _TILE_COLOURS[:4]], 2, 2))
    )
    assert sheet.size == (20, 20)
    assert [sheet.getpixel(xy) for xy in [(5, 5), (15, 5), (5, 15), (15, 15)]] == _TILE_COLOURS[:4]


@pytest.mark.xfail(
    strict=True,
    reason="tile_contact_sheet pastes extra tiles off-canvas: 6 views into 2x2 silently drops 2",
)
def test_tile_contact_sheet_refuses_more_tiles_than_the_grid_holds():
    from app.judge_render import tile_contact_sheet

    with pytest.raises(ValueError, match="6"):
        tile_contact_sheet([_solid_png(c) for c in _TILE_COLOURS], 2, 2)


# --- hero_points.largest_component: a cloud with repeated points -----------------------------


def test_largest_component_keeps_a_single_connected_cloud_whole():
    import numpy as np

    from app.hero_points import largest_component

    pts = np.random.RandomState(0).uniform(-1, 1, size=(2000, 3))
    assert np.array_equal(largest_component(pts), pts)


@pytest.mark.xfail(
    strict=True,
    reason="largest_component sets eps from the median NN distance, which is 0 when points repeat",
)
def test_largest_component_keeps_a_cloud_whose_points_each_appear_twice():
    import numpy as np

    from app.hero_points import largest_component

    pts = np.random.RandomState(0).uniform(-1, 1, size=(2000, 3))
    doubled = np.vstack([pts, pts])  # an unwelded mesh repeats each vertex like this
    # One connected cloud: the docstring says it comes back unchanged. It came back as 2 points.
    assert largest_component(doubled).shape == (4000, 3)


# --- points_convert.array_to_glb: an up_axis it does not know --------------------------------


def test_array_to_glb_up_axis_z_rotates_and_none_does_not():
    import numpy as np

    from app.points_convert import array_to_glb

    verts = np.random.RandomState(1).uniform(0, 1, size=(50, 3)) * (1.0, 2.0, 5.0)
    assert array_to_glb(verts, up_axis="z") != array_to_glb(verts, up_axis=None)
    assert array_to_glb(verts, up_axis="z") == array_to_glb(verts, up_axis="z")


@pytest.mark.xfail(
    strict=True,
    reason="array_to_glb treats any up_axis other than 'z' (e.g. 'Z') as None and skips the rotation",
)
def test_array_to_glb_up_axis_upper_case_is_not_silently_ignored():
    import numpy as np

    from app.points_convert import PointsConvertError, array_to_glb

    verts = np.random.RandomState(1).uniform(0, 1, size=(50, 3)) * (1.0, 2.0, 5.0)
    try:
        out = array_to_glb(verts, up_axis="Z")
    except PointsConvertError:
        return  # refusing an unknown axis is a clear answer
    assert out == array_to_glb(verts, up_axis="z")


# --- ranking: a one-shot iterator, a groups list of the wrong length, a self-match -----------

_BT_PLAYERS = [1, 2, 3]
_BT_MATCHES = [(1, 2)] * 8 + [(2, 3)] * 8 + [(1, 3)] * 8 + [(2, 1)] * 2


def _rounded(d: dict) -> dict:
    return {k: round(v, 1) for k, v in d.items()}


def test_bradley_terry_on_a_list_of_matches():
    from app import ranking

    res = ranking.bradley_terry(_BT_PLAYERS, list(_BT_MATCHES), bootstrap=0)
    assert _rounded(res.n_games) == {1: 18.0, 2: 18.0, 3: 16.0}
    assert res.scores[1] > res.scores[2] > res.scores[3]
    assert res.scores[1] - res.scores[3] > 500


@pytest.mark.xfail(
    strict=True,
    reason="ranking._fit_strengths validates ids by iterating matches, emptying a generator before the fit",
)
def test_bradley_terry_on_a_generator_of_matches_is_not_a_flat_board():
    from app import ranking

    expected = ranking.bradley_terry(_BT_PLAYERS, list(_BT_MATCHES), bootstrap=0)
    try:
        got = ranking.bradley_terry(_BT_PLAYERS, (m for m in _BT_MATCHES), bootstrap=0)
    except (TypeError, ValueError):
        return  # refusing an iterator is a clear answer
    # It came back as every player at 1000.0 with no games: a board that looks valid.
    assert (_rounded(got.scores), _rounded(got.n_games)) == (
        _rounded(expected.scores),
        _rounded(expected.n_games),
    )


def test_bradley_terry_with_one_group_per_match_brackets_the_point():
    from app import ranking

    res = ranking.bradley_terry(
        _BT_PLAYERS, list(_BT_MATCHES), bootstrap=50, groups=list(range(len(_BT_MATCHES)))
    )
    for p in _BT_PLAYERS:
        assert res.lower[p] < res.scores[p] < res.upper[p]


@pytest.mark.xfail(
    strict=True,
    reason="ranking._bootstrap zips matches with a shorter groups list and silently drops the rest",
)
def test_bradley_terry_refuses_groups_shorter_than_matches():
    from app import ranking

    with pytest.raises(ValueError, match="groups"):
        ranking.bradley_terry(_BT_PLAYERS, list(_BT_MATCHES), bootstrap=50, groups=[0, 1, 2])


@pytest.mark.xfail(
    strict=True,
    reason="ranking.bradley_terry counts a (w, w) self-match as a win and two games",
)
def test_bradley_terry_self_match_does_not_move_the_board():
    from app import ranking

    even = [(1, 2), (2, 1)]
    base = ranking.bradley_terry([1, 2], even, bootstrap=0)
    assert round(base.scores[1], 1) == round(base.scores[2], 1)  # control: 1-1 is level
    try:
        got = ranking.bradley_terry([1, 2], even + [(1, 1)] * 3, bootstrap=0)
    except ValueError:
        return  # refusing a self-match is a clear answer
    assert (_rounded(got.scores), _rounded(got.n_games)) == (
        _rounded(base.scores),
        _rounded(base.n_games),
    )


# --- calibration.build_calibration_set: slugs given as a str ---------------------------------


def _calibration_db():
    from tests import _service_db as sdb

    db = sdb.new_db()
    c = sdb.cat(db, "plants")
    t = sdb.task(db, c, "Calibration task")
    for i in range(3):
        g = sdb.gen(db, f"cal-g{i}")
        db.add(
            ModelOutput(
                task_id=t.id, generator_id=g.id, asset_path=f"c/{i}.glb", asset_format="glb"
            )
        )
    db.add(Criterion(slug="overall", name="Overall"))
    db.commit()
    return db, sdb


def _calibration_rows(db) -> list[tuple[int, int, str]]:
    from app.models import CalibrationPair

    rows = db.execute(
        select(CalibrationPair.output_a_id, CalibrationPair.output_b_id, Criterion.slug)
        .join(Criterion, Criterion.id == CalibrationPair.criterion_id)
        .order_by(CalibrationPair.output_a_id, CalibrationPair.output_b_id)
    ).all()
    return [tuple(r) for r in rows]


def test_build_calibration_set_with_a_list_of_slugs():
    from app import calibration

    db, sdb = _calibration_db()
    try:
        res = calibration.build_calibration_set(db, n_per_criterion=3, criteria_slugs=["overall"])
        assert res == {"created": 3, "per_criterion": {"overall": 3}}
        assert _calibration_rows(db) == [(1, 2, "overall"), (1, 3, "overall"), (2, 3, "overall")]
    finally:
        sdb.close_db(db)


@pytest.mark.xfail(
    strict=True,
    reason="build_calibration_set deletes the set, then iterates a str slug char by char and creates none",
)
def test_build_calibration_set_with_a_bare_str_slug_does_not_wipe_the_set():
    from app import calibration

    db, sdb = _calibration_db()
    try:
        calibration.build_calibration_set(db, n_per_criterion=3, criteria_slugs=["overall"])
        before = _calibration_rows(db)
        assert len(before) == 3  # control
        try:
            res = calibration.build_calibration_set(db, n_per_criterion=3, criteria_slugs="overall")
        except (TypeError, ValueError):
            db.rollback()
            assert _calibration_rows(db) == before  # refused, and nothing was deleted
            return
        assert res == {"created": 3, "per_criterion": {"overall": 3}}
        assert _calibration_rows(db) == before
    finally:
        sdb.close_db(db)


# --- admissibility.assert_rubric_coverage: ids given as a generator --------------------------


def test_assert_rubric_coverage_names_unevaluated_outputs_in_a_set():
    from app import admissibility

    with SessionLocal() as db:
        ids = sorted(o.id for o in make_outputs(db, 3))
        with pytest.raises(admissibility.UnevaluatedOutputs) as exc:
            admissibility.assert_rubric_coverage(db, set(ids), rubric=["structural"])
    assert f"structural: 3 output(s) {ids}" in str(exc.value)


@pytest.mark.xfail(
    strict=True,
    reason="assert_rubric_coverage calls set(output_ids) per predicate; a generator is spent by the first",
)
def test_assert_rubric_coverage_with_a_generator_still_refuses():
    from app import admissibility

    with SessionLocal() as db:
        ids = sorted(o.id for o in make_outputs(db, 3))
        # completeness is checked first and has nothing to say about these outputs; structural
        # then sees an exhausted generator, and the release gate passes.
        with pytest.raises(admissibility.UnevaluatedOutputs, match="structural: 3 output"):
            admissibility.assert_rubric_coverage(
                db, (i for i in ids), rubric=["completeness", "structural"]
            )


# --- matchmaking.pick_quad: a second call with the first quad seen ---------------------------


def _quad_task():
    from types import SimpleNamespace as NS

    gen = NS(paradigm="image_recon")
    outs = [
        NS(id=10 + i, is_gold=False, generator=gen, generator_id=i + 1, n_comparisons=i)
        for i in range(5)
    ]
    return NS(outputs=outs)


def test_pick_quad_first_call_takes_the_four_least_sampled():
    from app import matchmaking

    quad = matchmaking.pick_quad(None, _quad_task())
    assert sorted(o.id for o in quad) == [10, 11, 12, 13]


@pytest.mark.xfail(
    strict=True,
    reason="pick_quad drops a whole paradigm group when its least-sampled quad was seen, returning None",
)
def test_pick_quad_with_the_first_quad_seen_finds_another_fresh_quad():
    from app import matchmaking

    seen = {frozenset({10, 11, 12, 13})}
    quad = matchmaking.pick_quad(None, _quad_task(), seen_quads=seen)
    # Four other fresh quads exist among five generators (each swaps one in for output 14).
    assert quad is not None
    ids = frozenset(o.id for o in quad)
    assert len(ids) == 4 and 14 in ids and ids not in seen


# --- reference_qa: a photo id with stray whitespace, a verdict of None -----------------------


def test_assess_independence_matches_a_recon_input_photo_id():
    from app.reference_qa import assess_independence

    known = {"inat:4242"}
    assert assess_independence(photo_id="4242", input_photo_ids=known) == {
        "ok": False,
        "identity": "inat:4242",
        "abstained": False,
    }
    assert assess_independence(photo_id=4242, input_photo_ids=known)["ok"] is False


@pytest.mark.xfail(
    strict=True,
    reason="assess_independence strips photo_id only to test emptiness, so ' 4242' misses inat:4242",
)
@pytest.mark.parametrize("photo_id", [" 4242", "4242\n"])
def test_assess_independence_ignores_whitespace_around_the_photo_id(photo_id):
    from app.reference_qa import assess_independence

    got = assess_independence(photo_id=photo_id, input_photo_ids={"inat:4242"})
    assert got == {"ok": False, "identity": "inat:4242", "abstained": False}


def test_qa_reference_image_fails_a_composition_result_without_its_verdict():
    from app.reference_qa import qa_reference_image

    assert qa_reference_image(composition={"isolated": False})["passed"] is True
    assert qa_reference_image(composition={})["passed"] is False
    assert qa_reference_image(species={"ok": None})["passed"] is False


@pytest.mark.xfail(
    strict=True,
    reason="qa_reference_image reads composition.get('isolated', True), so isolated=None passes",
)
def test_qa_reference_image_fails_a_composition_verdict_of_none():
    from app.reference_qa import qa_reference_image

    # "A check that was run has to carry its verdict" (#147): None is no verdict, like {}.
    assert qa_reference_image(composition={"isolated": None})["passed"] is False


# --- scope.parse_scope: a boolean that arrives as a string -----------------------------------


def _scope_response(is_plant):
    from types import SimpleNamespace as NS

    block = NS(
        type="tool_use",
        name="record_scope",
        input={"is_plant": is_plant, "visible_parts": ["fruit"], "rationale": "r"},
    )
    return NS(content=[block])


def test_parse_scope_reads_a_json_boolean():
    from app.scope import parse_scope

    assert parse_scope(_scope_response(False)) == {
        "is_plant": False,
        "visible_parts": ["fruit"],
        "rationale": "r",
    }
    assert parse_scope(_scope_response(True))["is_plant"] is True


@pytest.mark.xfail(
    strict=True,
    reason="scope.parse_scope takes bool() of is_plant, so the string 'false' reads as a plant",
)
def test_parse_scope_does_not_read_the_string_false_as_true():
    from app.scope import parse_scope

    try:
        got = parse_scope(_scope_response("false"))
    except ValueError:
        return  # refusing a non-boolean is a clear answer
    assert got["is_plant"] is False


# --- paradigms.classify_paradigm: sources given as a str -------------------------------------


def test_classify_paradigm_source_prefix_beats_the_slug():
    from app.paradigms import classify_paradigm

    assert classify_paradigm("fal:meshy-v6-text", "model", {"api:text:meshy"}) == "text_native"


@pytest.mark.xfail(
    strict=True,
    reason="classify_paradigm iterates a str sources arg char by char, so no source rule can match",
)
def test_classify_paradigm_with_a_bare_str_source():
    from app.paradigms import classify_paradigm

    try:
        got = classify_paradigm("fal:meshy-v6-text", "model", "api:text:meshy")
    except TypeError:
        return
    assert got == "text_native"  # it came back image_recon: the wrong board


# --- difficulty / completeness upserts called twice before a flush ---------------------------


def test_set_task_difficulty_twice_with_commit_updates_one_row():
    from app import difficulty
    from app.models import TaskDifficulty

    with SessionLocal() as db:
        (o,) = make_outputs(db, 1)
        difficulty.set_task_difficulty(db, o.task_id, "easy")
        difficulty.set_task_difficulty(db, o.task_id, "hard", "second look")
        rows = (
            db.execute(select(TaskDifficulty).where(TaskDifficulty.task_id == o.task_id))
            .scalars()
            .all()
        )
        assert [(r.tier, r.rationale) for r in rows] == [("hard", "second look")]


@pytest.mark.xfail(
    strict=True,
    reason="set_task_difficulty(commit=False) adds without a flush; a second call adds a duplicate",
)
def test_set_task_difficulty_twice_in_one_transaction_upserts():
    from app import difficulty
    from app.models import TaskDifficulty

    with SessionLocal() as db:
        (o,) = make_outputs(db, 1)
        try:
            difficulty.set_task_difficulty(db, o.task_id, "easy", commit=False)
            difficulty.set_task_difficulty(db, o.task_id, "hard", commit=False)
            db.commit()
        finally:
            db.rollback()
        rows = (
            db.execute(select(TaskDifficulty).where(TaskDifficulty.task_id == o.task_id))
            .scalars()
            .all()
        )
        assert [r.tier for r in rows] == ["hard"]


_COMPLETENESS_KW = dict(score=1.0, checklist={}, judge_model="m", scorer_version="v")


def test_upsert_completeness_twice_across_commits_keeps_one_row():
    from app import completeness
    from app.models import Completeness

    with SessionLocal() as db:
        (o,) = make_outputs(db, 1)
        completeness.upsert_completeness(db, o.id, category="complete", **_COMPLETENESS_KW)
        db.commit()
        completeness.upsert_completeness(db, o.id, category="fragment", **_COMPLETENESS_KW)
        db.commit()
        rows = (
            db.execute(select(Completeness).where(Completeness.output_id == o.id)).scalars().all()
        )
        assert [r.category for r in rows] == ["fragment"]


@pytest.mark.xfail(
    strict=True,
    reason="upsert_completeness adds without a flush; a second call before commit adds a duplicate",
)
def test_upsert_completeness_twice_in_one_transaction():
    from app import completeness
    from app.models import Completeness

    with SessionLocal() as db:
        (o,) = make_outputs(db, 1)
        try:
            completeness.upsert_completeness(db, o.id, category="complete", **_COMPLETENESS_KW)
            completeness.upsert_completeness(db, o.id, category="fragment", **_COMPLETENESS_KW)
            db.commit()
        finally:
            db.rollback()
        rows = (
            db.execute(select(Completeness).where(Completeness.output_id == o.id)).scalars().all()
        )
        assert [r.category for r in rows] == ["fragment"]


# --- integrity.RedisRateLimiter: a window the in-memory limiter accepts ----------------------


class _FakeRedis:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.expiries: dict[str, int] = {}

    def incr(self, key: str) -> int:
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    def expire(self, key: str, seconds: int) -> None:
        self.expiries[key] = seconds


def _redis_limiter():
    from app import integrity

    rl = object.__new__(integrity.RedisRateLimiter)  # skip the real redis client
    rl._redis = _FakeRedis()
    return rl


def test_redis_limiter_counts_and_expires_a_whole_second_window(monkeypatch):
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 60.0)
    rl = _redis_limiter()
    assert [rl.allow("s", limit=2) for _ in range(3)] == [True, True, False]
    assert list(rl._redis.expiries.values()) == [60]


@pytest.mark.xfail(
    strict=True,
    reason="RedisRateLimiter.allow divides by int(VOTE_RATE_WINDOW); a sub-second window is ZeroDivisionError",
)
def test_redis_limiter_with_a_sub_second_window_is_not_a_crash(monkeypatch):
    from app import integrity

    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 0.5)
    assert integrity.InMemoryRateLimiter().allow("s") is True  # control: same setting works
    try:
        allowed = _redis_limiter().allow("s")
    except ValueError:
        return  # refusing the setting by name is a clear answer
    assert allowed is True


# --- sourcing.untextured_flag: meta_json that parses but is not an object --------------------


def test_untextured_flag_reads_a_flag_and_leaves_out_unparseable_json():
    from types import SimpleNamespace as NS

    from app.sourcing import untextured_flag

    assert untextured_flag(NS(id=1, meta_json='{"untextured": true}')) is True
    assert untextured_flag(NS(id=2, meta_json="{}")) is False
    assert untextured_flag(NS(id=3, meta_json="{bad")) is None


@pytest.mark.xfail(
    strict=True,
    reason="is_untextured_output calls .get on any parsed JSON; 'null' or '[]' raise AttributeError past untextured_flag",
)
@pytest.mark.parametrize("raw", ["null", "[]", '"x"'])
def test_untextured_flag_leaves_out_json_that_is_not_an_object(raw):
    from types import SimpleNamespace as NS

    from app.sourcing import untextured_flag

    # The per-row contract: one unreadable row is left out of the pass, not a 500 for it all.
    assert untextured_flag(NS(id=4, meta_json=raw)) is None


# --- image3d.generate_tripo: a zero poll interval --------------------------------------------


class _FakeClock:
    """time.sleep advances it; every reading costs 10 ms, as a real poll round trip does."""

    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, s: float) -> None:
        self.now += s

    def monotonic(self) -> float:
        self.now += 0.01
        return self.now

    time = monotonic


class _Runaway(Exception):
    pass


class _NeverDone:
    def __init__(self) -> None:
        self.polls = 0

    def upload(self, image_bytes, api_key):
        return "file-token"

    def create_task(self, file_token, api_key):
        return "task-1"

    def submit(self, *a, **k):
        return "req-1"

    def poll(self, *a, **k):
        self.polls += 1
        if self.polls > 100_000:
            raise _Runaway(f"still polling after {self.polls} polls")
        return ("running", None)

    def download(self, url):
        return b"glb"


def test_generate_fal_with_a_zero_interval_times_out_on_the_clock(monkeypatch):
    from app import image3d

    monkeypatch.setattr(image3d, "time", _FakeClock())
    t = _NeverDone()
    with pytest.raises(image3d.Image3DError, match="timed out after 1s"):
        image3d.generate_fal(
            b"img", api_key="k", model="m", transport=t, timeout_s=1, poll_interval_s=0
        )
    assert t.polls < 1000


@pytest.mark.xfail(
    strict=True,
    reason="generate_tripo counts only nominal sleep toward its timeout, so poll_interval_s=0 polls forever",
)
def test_generate_tripo_with_a_zero_interval_still_times_out(monkeypatch):
    from app import image3d

    monkeypatch.setattr(image3d, "time", _FakeClock())
    t = _NeverDone()
    with pytest.raises((image3d.Image3DError, ValueError)):
        image3d.generate_tripo(b"img", api_key="k", transport=t, timeout_s=1, poll_interval_s=0)
    assert t.polls < 1000


# --- dgen.ingest_best: the same model promoted for the same task twice -----------------------


def _dgen_round(db, model_id: str, task_id: int, src, radius: float):
    from app import dgen
    from app.models import DGenIteration, DGenRun

    trimesh.creation.icosphere(radius=radius).export(src, file_type="glb")
    run = DGenRun(model_id=model_id)
    db.add(run)
    db.flush()
    it = DGenIteration(
        run_id=run.id,
        taxon="Zea mays",
        round=1,
        fidelity=0.5,
        n_correct=0,
        n_assessable=0,
        completeness_category="complete",
        critique="",
        script="",
        status="ok",
    )
    db.add(it)
    db.flush()
    score = {
        "fidelity": 0.5,
        "trait_results": [],
        "completeness_category": "complete",
        "completeness_score": 1.0,
        "completeness_organs_present": [],
    }
    return dgen.ingest_best(
        db,
        model_id=model_id,
        task_id=task_id,
        glb_src=str(src),
        best_score=score,
        best_iter=it,
        asset_dir=src.parent,
    )


def _dgen_task(db) -> int:
    from app.models import TraitRubric

    task = _ingest_task(db)
    db.add(TraitRubric(taxon="Zea mays", task_id=task.id, traits_json="[]"))
    db.commit()
    return task.id


def test_dgen_ingest_best_promotes_one_entrant(tmp_path):
    model_id = f"audit/m-{_tag()}"
    with SessionLocal() as db:
        task_id = _dgen_task(db)
        oid = _dgen_round(db, model_id, task_id, tmp_path / "r1.glb", 1.0)
        db.commit()
        out = db.get(ModelOutput, oid)
        assert (out.task_id, out.source, out.asset_format) == (task_id, "commissioned", "glb")
        assert (tmp_path / out.asset_path).read_bytes() == (tmp_path / "r1.glb").read_bytes()


@pytest.mark.xfail(
    strict=True,
    reason="dgen.ingest_best adds a second entrant per (model, task) and copies over the first one's GLB",
)
def test_dgen_ingest_best_second_run_keeps_one_entrant_and_the_first_mesh(tmp_path):
    model_id = f"audit/m-{_tag()}"
    with SessionLocal() as db:
        task_id = _dgen_task(db)
        first = _dgen_round(db, model_id, task_id, tmp_path / "r1.glb", 1.0)
        db.commit()
        first_path = db.get(ModelOutput, first).asset_path
        first_bytes = (tmp_path / first_path).read_bytes()
        try:
            _dgen_round(db, model_id, task_id, tmp_path / "r2.glb", 3.0)
            db.commit()
        except ValueError:
            db.rollback()  # refusing the second promotion is a clear answer
        gen_id = db.get(ModelOutput, first).generator_id
        entrants = (
            db.execute(
                select(ModelOutput.id).where(
                    ModelOutput.task_id == task_id, ModelOutput.generator_id == gen_id
                )
            )
            .scalars()
            .all()
        )
    # Votes already cast were cast on the first mesh; it must not be replaced under them.
    assert (tmp_path / first_path).read_bytes() == first_bytes
    assert len(entrants) == 1


# --- seed.seed_all after a subject seeder --------------------------------------------------


def test_seed_all_on_an_empty_database_creates_the_overall_criterion(monkeypatch, tmp_path):
    from app import seed
    from tests import _service_db as sdb

    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    db = sdb.new_db()
    try:
        res = seed.seed_all(db=db)
        assert res.get("status") != "already-seeded"
        assert (
            db.execute(select(Criterion.slug).where(Criterion.slug == "overall")).scalar()
            == "overall"
        )
    finally:
        sdb.close_db(db)


@pytest.mark.xfail(
    strict=True,
    reason="seed_all treats any Category as 'already seeded', so running seed_recon_benchmark first makes it a no-op",
)
def test_seed_all_after_seed_recon_benchmark_still_seeds(monkeypatch, tmp_path):
    from app import seed
    from tests import _service_db as sdb

    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    db = sdb.new_db()
    try:
        seed.seed_recon_benchmark(db)
        db.commit()
        assert db.execute(select(Category.slug)).scalars().all() == ["plants"]  # control
        res = seed.seed_all(db=db)
        assert res != {"status": "already-seeded"}
        assert (
            db.execute(select(Criterion.slug).where(Criterion.slug == "overall")).scalar()
            == "overall"
        )
    finally:
        sdb.close_db(db)
