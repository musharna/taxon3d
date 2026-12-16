"""Persistence audit: on-disk, database and cache formats written by one version or run and read
by another, partial writes, corrupt files, and schema drift.

Every test builds its own files and databases under `tmp_path` (never the suite's shared DB), and
mocks everything outside the process: no subprocess, Blender, GPU, browser or network call runs.
A test marked `xfail(strict=True)` reproduces a bug that is still in the code; its reason names
the bug. Each one sits beside a passing test of the same path with valid input (its positive
control), so an xfail can only mean the bug, not a broken fixture.
"""

from __future__ import annotations

import codecs
import datetime as dt
import errno
import hashlib
import io
import json
import os
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from sqlalchemy import create_engine, event
from sqlalchemy.exc import IntegrityError

from app import config, database, envfile, judge_render, service
from app.database import ensure_schema
from app.models import Task
from app.storage import LocalStorageBackend
from scripts import harvest_live_votes as harvest
from scripts import import_public
from scripts.export_public import ReferenceLicenseError, _row_to_dict, copy_reference_gallery


# --------------------------------------------------------------------------- schema self-heal

# commission_attempt as created before `protocol` joined its identity: UNIQUE(model_id, task_id).
_LEGACY_ATTEMPT_DDL = """
CREATE TABLE commission_attempt (
    id INTEGER NOT NULL,
    task_id INTEGER NOT NULL,
    model_id VARCHAR(128) NOT NULL,
    generator_id INTEGER,
    output_id INTEGER,
    status VARCHAR(20) NOT NULL,
    error TEXT NOT NULL,
    script TEXT NOT NULL,
    mesh_stats_json TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    created DATETIME NOT NULL,
    PRIMARY KEY (id),
    CONSTRAINT uq_commission_attempt UNIQUE (model_id, task_id),
    FOREIGN KEY(task_id) REFERENCES task (id)
)
"""


def _legacy_attempt_db(path: Path, task_ids: list[int]) -> None:
    """A pre-protocol study DB: one live task (id 1) and one attempt per entry of `task_ids`.

    Written with the stdlib driver, whose foreign-key enforcement is off by default, exactly as a
    DB that predates `PRAGMA foreign_keys=ON` can hold attempts whose task row was deleted."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE task (id INTEGER PRIMARY KEY, title VARCHAR(200))")
    con.execute("INSERT INTO task (id, title) VALUES (1, 'live task')")
    con.execute(_LEGACY_ATTEMPT_DDL)
    for i, tid in enumerate(task_ids, start=1):
        con.execute(
            "INSERT INTO commission_attempt (id, task_id, model_id, status, error, script, "
            "mesh_stats_json, duration_ms, created) "
            "VALUES (?, ?, ?, 'invalid_mesh', '', 'import bpy', '{}', 900, '2026-07-13')",
            (i, tid, f"model-{i}"),
        )
    con.commit()
    con.close()


def _app_engine(path: Path):
    """An engine with the app's own connect hook (WAL, busy timeout, foreign_keys=ON)."""
    eng = create_engine(f"sqlite:///{path}", future=True)
    event.listen(eng, "connect", database._sqlite_pragmas)
    return eng


def _tables(path: Path) -> set[str]:
    con = sqlite3.connect(path)
    try:
        return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        con.close()


def _attempts(path: Path) -> list[tuple]:
    con = sqlite3.connect(path)
    try:
        return con.execute(
            "SELECT id, task_id, model_id, protocol FROM commission_attempt ORDER BY id"
        ).fetchall()
    finally:
        con.close()


def test_legacy_commission_attempts_survive_the_rebuild_under_the_apps_fk_enforcement(tmp_path):
    """Positive control for the xfail below: every attempt's task exists, so the rebuild copies
    every row across and leaves no stale table behind, on the app's own FK-enforcing engine."""
    p = tmp_path / "study.db"
    _legacy_attempt_db(p, task_ids=[1, 1])
    eng = _app_engine(p)
    try:
        ensure_schema(eng)
    finally:
        eng.dispose()

    assert _attempts(p) == [(1, 1, "model-1", "legacy"), (2, 1, "model-2", "legacy")]
    assert "commission_attempt_stale" not in _tables(p)


@pytest.mark.xfail(
    strict=True,
    reason="database._ensure_commission_attempt_identity: one attempt whose task row is gone makes "
    "the FK-checked copy fail after the RENAME has committed, so every legacy attempt is left in "
    "commission_attempt_stale and the next boot serves an empty commission_attempt",
)
def test_an_orphan_attempt_does_not_strand_every_legacy_attempt(tmp_path):
    p = tmp_path / "study.db"
    _legacy_attempt_db(p, task_ids=[1, 99])  # attempt 2's task 99 was deleted long ago
    eng = _app_engine(p)
    try:
        # First boot: may refuse (a loud refusal is fine) ...
        try:
            ensure_schema(eng)
        except IntegrityError:
            pass
        # ... and the next boot retries, as SessionLocal does after a failed self-heal.
        try:
            ensure_schema(eng)
        except IntegrityError:
            pass
    finally:
        eng.dispose()

    # Whatever the boots did, the legacy rows must still be where the app reads them.
    assert [r[:3] for r in _attempts(p)] == [(1, 1, "model-1"), (2, 99, "model-2")]
    assert "commission_attempt_stale" not in _tables(p)


def test_ensure_columns_fills_existing_rows_with_each_scalar_default(tmp_path):
    """A model_output table from before several columns existed: each added column must read its
    model's scalar default on the rows already there, and the columns it had are untouched."""
    p = tmp_path / "stale.db"
    con = sqlite3.connect(p)
    con.execute(
        "CREATE TABLE model_output (id INTEGER PRIMARY KEY, task_id INTEGER NOT NULL, "
        "generator_id INTEGER NOT NULL, asset_path VARCHAR(512) NOT NULL)"
    )
    con.execute("INSERT INTO model_output VALUES (5, 1, 2, 'uploads/a.glb')")
    con.commit()
    con.close()

    eng = create_engine(f"sqlite:///{p}", future=True)
    try:
        ensure_schema(eng)
        ensure_schema(eng)  # idempotent: the second pass adds nothing and raises nothing
    finally:
        eng.dispose()

    con = sqlite3.connect(p)
    row = con.execute(
        "SELECT id, task_id, generator_id, asset_path, asset_format, meta_json, n_comparisons, "
        "is_gold, source, hidden_at FROM model_output"
    ).fetchall()
    con.close()
    assert row == [(5, 1, 2, "uploads/a.glb", "glb", "{}", 0, 0, "bio3d-arena", None)]


# --------------------------------------------------------------------------- .env files


def test_a_crlf_env_file_loads_exactly(tmp_path):
    """A .env saved with Windows line endings: no key or value may keep a stray carriage return."""
    (tmp_path / ".env").write_bytes(b"OPENROUTER_API_KEY=sk-1\r\nexport OTHER='two'\r\n# c\r\n")
    env: dict[str, str] = {}
    assert envfile.load_env_file(tmp_path, env) == ["OPENROUTER_API_KEY", "OTHER"]
    assert env == {"OPENROUTER_API_KEY": "sk-1", "OTHER": "two"}


@pytest.mark.xfail(
    strict=True,
    reason="envfile.parse_env_file keeps a UTF-8 byte-order mark in the first key, so a .env saved "
    "with a BOM loads its first variable under a name nothing reads",
)
def test_a_utf8_bom_env_file_loads_its_first_key(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / ".env").write_bytes(b"OPENROUTER_API_KEY=sk-1\nOTHER=2\n")
    control: dict[str, str] = {}
    assert envfile.load_env_file(plain, control) == ["OPENROUTER_API_KEY", "OTHER"]

    bom = tmp_path / "bom"
    bom.mkdir()
    (bom / ".env").write_bytes(codecs.BOM_UTF8 + b"OPENROUTER_API_KEY=sk-1\nOTHER=2\n")
    env: dict[str, str] = {}
    assert envfile.load_env_file(bom, env) == ["OPENROUTER_API_KEY", "OTHER"]
    assert env == control == {"OPENROUTER_API_KEY": "sk-1", "OTHER": "2"}


@pytest.mark.xfail(
    strict=True,
    reason="envfile.parse_env_file keeps a UTF-8 byte-order mark in the first key, so a BOM .env "
    "whose first line sets BIO3D_DATABASE_URL is loaded instead of refused as UnsafeEnvFile",
)
def test_a_utf8_bom_env_file_naming_the_database_is_still_refused(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / ".env").write_bytes(b"BIO3D_DATABASE_URL=sqlite:///study.db\n")
    with pytest.raises(envfile.UnsafeEnvFile):
        envfile.load_env_file(plain, {})

    bom = tmp_path / "bom"
    bom.mkdir()
    (bom / ".env").write_bytes(codecs.BOM_UTF8 + b"BIO3D_DATABASE_URL=sqlite:///study.db\n")
    env: dict[str, str] = {}
    with pytest.raises(envfile.UnsafeEnvFile):
        envfile.load_env_file(bom, env)
    assert env == {}


# --------------------------------------------------------------------------- release bundles


def _write_bundle(b: Path, tables: dict) -> bytes:
    (b / "assets").mkdir(parents=True)
    (b / "gt").mkdir()
    rows = json.dumps(tables, indent=0, sort_keys=True).encode()
    (b / "rows.json").write_bytes(rows)
    manifest = {"version": 1, "sha256": hashlib.sha256(rows).hexdigest()}
    (b / "manifest.json").write_text(json.dumps(manifest))
    return rows


_GEN_ROW = {
    "id": 1,
    "slug": "g1",
    "name": "G1",
    "description": "",
    "kind": "model",
    "is_anonymous": True,
    "paradigm": "text_to_3d",
}


def _generators(path: Path) -> list[tuple]:
    con = sqlite3.connect(path)
    try:
        return con.execute("SELECT id, slug, name, paradigm FROM generator").fetchall()
    finally:
        con.close()


def test_a_bundle_imports_into_a_fresh_sqlite_db(tmp_path):
    """Positive control for the stale-schema xfail below: same bundle, fresh target."""
    _write_bundle(tmp_path / "bundle", {"generator": [_GEN_ROW]})
    target = tmp_path / "preview.db"
    counts = import_public.import_bundle(
        tmp_path / "bundle",
        database_url=f"sqlite:///{target}",
        storage=LocalStorageBackend(tmp_path / "dst"),
    )
    assert counts["generator"] == 1
    assert (counts["uploaded"], counts["already_present"], counts["replaced"]) == (0, 0, 0)
    assert _generators(target) == [(1, "g1", "G1", "text_to_3d")]


@pytest.mark.xfail(
    strict=True,
    reason="import_public.import_bundle builds the target schema with create_all, not "
    "ensure_schema, so a SQLite DB from before a column existed (generator.paradigm) fails the "
    "import with OperationalError: no such column",
)
def test_a_bundle_imports_into_a_sqlite_db_from_before_a_column_existed(tmp_path):
    _write_bundle(tmp_path / "bundle", {"generator": [_GEN_ROW]})
    target = tmp_path / "preview.db"
    con = sqlite3.connect(target)
    con.execute(
        "CREATE TABLE generator (id INTEGER PRIMARY KEY, slug VARCHAR(64) UNIQUE, "
        "name VARCHAR(128) NOT NULL, description TEXT NOT NULL, kind VARCHAR(64) NOT NULL, "
        "is_anonymous BOOLEAN NOT NULL)"
    )
    con.commit()
    con.close()

    counts = import_public.import_bundle(
        tmp_path / "bundle",
        database_url=f"sqlite:///{target}",
        storage=LocalStorageBackend(tmp_path / "dst"),
    )
    assert counts["generator"] == 1
    assert _generators(target) == [(1, "g1", "G1", "text_to_3d")]


def test_a_truncated_rows_file_is_refused_before_the_target_db_is_touched(tmp_path):
    """A rows.json cut short by an interrupted copy must fail the checksum, and the import must
    not have created or written the target database by then."""
    rows = _write_bundle(tmp_path / "bundle", {"generator": [_GEN_ROW]})
    (tmp_path / "bundle" / "rows.json").write_bytes(rows[: len(rows) // 2])
    target = tmp_path / "preview.db"
    with pytest.raises(import_public.BundleChecksumError, match="rows.json checksum != manifest"):
        import_public.import_bundle(
            tmp_path / "bundle",
            database_url=f"sqlite:///{target}",
            storage=LocalStorageBackend(tmp_path / "dst"),
        )
    assert not target.exists()

    # Positive control: the intact file imports.
    (tmp_path / "bundle" / "rows.json").write_bytes(rows)
    import_public.import_bundle(
        tmp_path / "bundle",
        database_url=f"sqlite:///{target}",
        storage=LocalStorageBackend(tmp_path / "dst"),
    )
    assert _generators(target) == [(1, "g1", "G1", "text_to_3d")]


def test_a_bundle_whose_manifest_was_never_written_is_refused(tmp_path):
    """The exporter writes manifest.json last, so a crashed export has rows.json and no manifest.
    The import must stop on that before it creates the target database."""
    _write_bundle(tmp_path / "bundle", {"generator": [_GEN_ROW]})
    (tmp_path / "bundle" / "manifest.json").unlink()
    target = tmp_path / "preview.db"
    with pytest.raises(FileNotFoundError):
        import_public.import_bundle(
            tmp_path / "bundle",
            database_url=f"sqlite:///{target}",
            storage=LocalStorageBackend(tmp_path / "dst"),
        )
    assert not target.exists()


def test_task_datetimes_survive_the_bundle_round_trip_exactly(tmp_path):
    """Export writes DateTime columns as ISO strings; import must parse them back. A naive and a
    UTC-aware value both land as the same wall-clock time in the SQLite target."""
    naive = dt.datetime(2026, 7, 1, 12, 30, 5, 123456)
    aware = dt.datetime(2026, 7, 2, 8, 0, 0, 7, tzinfo=dt.timezone.utc)
    rows = []
    for tid, created in ((1, naive), (2, aware)):
        d = _row_to_dict(Task(id=tid, category_id=1, title=f"t{tid}", prompt="p", created=created))
        rows.append(d)
    assert rows[0]["created"] == "2026-07-01T12:30:05.123456"
    assert rows[1]["created"] == "2026-07-02T08:00:00.000007+00:00"
    assert import_public._coerce_datetimes(Task, rows[0])["created"] == naive
    assert import_public._coerce_datetimes(Task, rows[1])["created"] == aware

    cat = {"id": 1, "slug": "plants", "name": "Plants", "description": ""}
    _write_bundle(tmp_path / "bundle", {"category": [cat], "task": rows})
    target = tmp_path / "preview.db"
    import_public.import_bundle(
        tmp_path / "bundle",
        database_url=f"sqlite:///{target}",
        storage=LocalStorageBackend(tmp_path / "dst"),
    )
    eng = create_engine(f"sqlite:///{target}", future=True)
    try:
        with eng.connect() as c:
            got = c.exec_driver_sql("SELECT id, title, created FROM task ORDER BY id").fetchall()
    finally:
        eng.dispose()
    assert [tuple(r) for r in got] == [
        (1, "t1", "2026-07-01 12:30:05.123456"),
        (2, "t2", "2026-07-02 08:00:00.000007"),
    ]


_MANIFEST_KEY = "reference/gallery/rosa/manifest.json"


def _bundle_with_asset(b: Path, rel: str, data: bytes) -> None:
    (b / "assets" / rel).parent.mkdir(parents=True)
    (b / "gt").mkdir()
    (b / "assets" / rel).write_bytes(data)


def test_the_uploader_skips_identical_and_replaces_resized_blobs(tmp_path):
    """Positive control for the same-size xfail below: an identical blob is skipped (resumable),
    and a changed blob of a different size replaces the stored one."""
    new = json.dumps([{"file": "2.jpg", "passed_qa": True}]).encode()
    b = tmp_path / "bundle"
    _bundle_with_asset(b, _MANIFEST_KEY, new)

    same = LocalStorageBackend(tmp_path / "same")
    same.save(_MANIFEST_KEY, new)
    assert import_public._upload_assets(b, same) == {
        "uploaded": 0,
        "already_present": 1,
        "replaced": 0,
    }

    older = LocalStorageBackend(tmp_path / "older")
    older.save(_MANIFEST_KEY, json.dumps([]).encode())
    assert import_public._upload_assets(b, older) == {
        "uploaded": 1,
        "already_present": 0,
        "replaced": 1,
    }
    assert older.read(_MANIFEST_KEY) == new


@pytest.mark.xfail(
    strict=True,
    reason="import_public._upload_assets treats an equal byte size as identical, so a re-published "
    "blob whose content changed but whose length did not (a gallery manifest naming 2.jpg instead "
    "of 1.jpg) is skipped and storage keeps the old one",
)
def test_the_uploader_replaces_a_changed_blob_of_the_same_size(tmp_path):
    old = json.dumps([{"file": "1.jpg", "passed_qa": True}]).encode()
    new = json.dumps([{"file": "2.jpg", "passed_qa": True}]).encode()
    assert len(old) == len(new) and old != new
    b = tmp_path / "bundle"
    _bundle_with_asset(b, _MANIFEST_KEY, new)
    store = LocalStorageBackend(tmp_path / "remote")
    store.save(_MANIFEST_KEY, old)

    res = import_public._upload_assets(b, store)

    assert store.read(_MANIFEST_KEY) == new
    assert res == {"uploaded": 1, "already_present": 0, "replaced": 1}


def _gallery(root: Path, slug: str, manifest) -> Path:
    d = root / "reference" / "gallery" / slug
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps(manifest))
    (d / "1.jpg").write_bytes(b"\xff\xd8JPEG-1")
    return d


def test_a_list_gallery_manifest_ships_exactly(tmp_path, monkeypatch):
    """Positive control for the object-manifest xfail below."""
    items = [{"file": "1.jpg", "passed_qa": True, "license": "cc-by", "attribution": "a"}]
    _gallery(tmp_path / "assets", "rosa", items)
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path / "assets")
    bundle = tmp_path / "bundle"
    (bundle / "assets").mkdir(parents=True)

    assert copy_reference_gallery(bundle, "display") == 1

    shipped = bundle / "assets" / "reference" / "gallery" / "rosa"
    assert json.loads((shipped / "manifest.json").read_text()) == items
    assert (shipped / "1.jpg").read_bytes() == b"\xff\xd8JPEG-1"


@pytest.mark.xfail(
    strict=True,
    reason="export_public.copy_reference_gallery iterates a manifest that parses as a JSON object "
    "instead of refusing it (the serving path raises on the same file), so it ships an empty [] "
    "manifest that the uploader then writes over the live gallery",
)
def test_a_gallery_manifest_that_is_not_a_list_is_refused(tmp_path, monkeypatch):
    items = [{"file": "1.jpg", "passed_qa": True, "license": "cc-by", "attribution": "a"}]
    _gallery(tmp_path / "assets", "rosa", {"items": items})
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path / "assets")
    bundle = tmp_path / "bundle"
    (bundle / "assets").mkdir(parents=True)

    with pytest.raises((ReferenceLicenseError, ValueError)):
        copy_reference_gallery(bundle, "display")
    assert not (bundle / "assets" / "reference" / "gallery" / "rosa" / "manifest.json").exists()


# --------------------------------------------------------------------------- gallery cache


def test_a_corrupt_gallery_manifest_is_not_cached_and_serves_once_repaired(tmp_path, monkeypatch):
    """The manifest read is lru_cached for the life of a deploy. A corrupt file must raise and
    must not be cached, so the repaired file is what the next request reads."""
    store = LocalStorageBackend(tmp_path / "assets")
    monkeypatch.setattr(service, "get_storage", lambda: store)
    service.reference_gallery_cache_clear()
    rel = "reference/gallery/audit_persist_rosa/manifest.json"
    try:
        store.save(rel, b'[{"file": "1.jpg"')  # cut short mid-write
        with pytest.raises(ValueError, match="gallery manifest is not valid JSON"):
            service._gallery_manifest("audit_persist_rosa")

        store.save(rel, b'[{"file": "1.jpg", "passed_qa": true}, "stray"]')
        assert service._gallery_manifest("audit_persist_rosa") == (
            {"file": "1.jpg", "passed_qa": True},
        )
        assert service._gallery_manifest("absent_audit_persist_slug") == ()
    finally:
        service.reference_gallery_cache_clear()


# --------------------------------------------------------------------------- vote harvest

_HARVEST_SCHEMA = """
create table comparison (
    id integer primary key, task_id integer, output_a_id integer, output_b_id integer,
    criterion_id integer, session_id text, is_gold integer default 0
);
create table vote (
    id integer primary key, comparison_id integer references comparison(id),
    winner text, session_id text
);
create table voter_session (
    session_id text primary key, trust real, gold_seen integer, gold_passed integer,
    n_votes integer, cohort text
);
"""


def _harvest_db(path: Path, comparisons: list[tuple], votes: list[tuple]) -> None:
    con = sqlite3.connect(path)
    con.executescript(_HARVEST_SCHEMA)
    con.executemany(
        "insert into comparison (id, task_id, session_id) values (?, ?, ?)", comparisons
    )
    con.executemany(
        "insert into vote (id, comparison_id, winner, session_id) values (?, ?, ?, ?)", votes
    )
    con.commit()
    con.close()


def test_harvest_plan_finds_a_live_vote_above_the_study_range(tmp_path):
    """Positive control for the collision xfail below: the public DB holds the study's votes
    unchanged plus one live vote, and the plan carries exactly that vote and its comparison."""
    study, public = tmp_path / "study.db", tmp_path / "public.db"
    _harvest_db(study, [(1, 7, "old"), (2, 7, "int")], [(1, 1, "a", "old"), (2, 2, "b", "int")])
    _harvest_db(
        public,
        [(1, 7, "old"), (2, 7, "int"), (4, 7, "live")],
        [(1, 1, "a", "old"), (2, 2, "b", "int"), (3, 4, "a", "live")],
    )
    p = harvest.plan(study, f"sqlite:///{public}")
    assert p["study_max_vote_id"] == 2
    assert p["votes"] == [{"id": 3, "comparison_id": 4, "winner": "a", "session_id": "live"}]
    assert [c["id"] for c in p["comparisons"]] == [4]
    assert (p["vote_collisions"], p["comparison_collisions"]) == ([], [])


@pytest.mark.xfail(
    strict=True,
    reason="harvest_live_votes.plan only reads public votes with id > the study's max id, so a "
    "live vote whose id the study already used for a different vote is neither harvested nor "
    "reported as a collision: it is silently left behind",
)
def test_harvest_plan_reports_a_live_vote_whose_id_the_study_already_used(tmp_path):
    study, public = tmp_path / "study.db", tmp_path / "public.db"
    # Vote 2 in the study is an internal vote the public instance never saw.
    _harvest_db(study, [(1, 7, "old"), (2, 7, "int")], [(1, 1, "a", "old"), (2, 2, "b", "int")])
    # The public instance's own sequence also reached 2, for a different (live) vote.
    _harvest_db(
        public,
        [(1, 7, "old"), (3, 7, "live"), (4, 7, "live")],
        [(1, 1, "a", "old"), (2, 3, "a", "live"), (3, 4, "b", "live")],
    )
    p = harvest.plan(study, f"sqlite:///{public}")
    assert 3 in [v["id"] for v in p["votes"]]  # control: the vote above the range is found
    assert p["vote_collisions"] == [2]


def test_harvest_snapshot_carries_rows_still_in_the_wal(tmp_path):
    """The snapshot taken before a harvest must hold committed rows that sit only in the -wal,
    which a plain file copy drops (how 80 votes were lost on 2026-07-26)."""
    study = tmp_path / "arena-study.db"
    writer = sqlite3.connect(study)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.executescript(_HARVEST_SCHEMA)
        writer.execute("insert into comparison (id, task_id, session_id) values (1, 7, 's')")
        writer.execute(
            "insert into vote (id, comparison_id, winner, session_id) values (1,1,'a','s')"
        )
        writer.commit()
        assert (tmp_path / "arena-study.db-wal").stat().st_size > 0

        # Control: copying the .db alone loses the vote.
        copied = tmp_path / "copied.db"
        shutil.copyfile(study, copied)
        con = sqlite3.connect(copied)
        try:
            with pytest.raises(sqlite3.OperationalError, match="no such table: vote"):
                con.execute("select id, winner from vote").fetchall()
        finally:
            con.close()

        snap = harvest.snapshot(study)
    finally:
        writer.close()

    con = sqlite3.connect(snap)
    try:
        assert con.execute("select id, winner, session_id from vote").fetchall() == [(1, "a", "s")]
    finally:
        con.close()


# --------------------------------------------------------------------------- judge sheet cache


class _OneOutputDB:
    def get(self, _model, oid):
        return SimpleNamespace(asset_path="seed/x.glb") if oid == 7 else None


def _png(size: int = 16) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), "red").save(buf, format="PNG")
    return buf.getvalue()


def _capture(_glb, azimuths, _elev):
    return [_png() for _ in azimuths]


def _mesh(asset_dir: Path) -> None:
    mesh = asset_dir / "seed" / "x.glb"
    mesh.parent.mkdir(parents=True)
    mesh.write_bytes(b"glTF-stub")
    past = 1_600_000_000 * 10**9  # 2020: the mesh is older than any sheet rendered below
    os.utime(mesh, ns=(past, past))


def _decodes(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as im:
            im.load()
            return im.size
    except OSError:
        return None


def test_a_complete_contact_sheet_is_reused_and_decodes(tmp_path, monkeypatch):
    """Positive control for the partial-write xfail below."""
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    _mesh(tmp_path)
    db = _OneOutputDB()
    first = judge_render.render_contact_sheets(db, [7], "multi4", capture_multi=_capture)
    second = judge_render.render_contact_sheets(db, [7], "multi4", capture_multi=_capture)
    assert first == {"rendered": 1, "errors": 0, "failures": []}
    assert second == {"rendered": 0, "errors": 0, "failures": []}
    assert _decodes(tmp_path / "renders" / "7_multi4.png") == (32, 32)


@pytest.mark.xfail(
    strict=True,
    reason="judge_render.render_contact_sheets writes the sheet in place, so a write cut short "
    "(ENOSPC) leaves a truncated PNG newer than its mesh, which sheet_is_current then accepts "
    "forever: the next run skips it and the judge is handed a corrupt image",
)
def test_a_partially_written_contact_sheet_is_rendered_again(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    _mesh(tmp_path)
    db = _OneOutputDB()
    real_write = Path.write_bytes

    def disk_fills_up(self, data):
        if "renders" in self.parts:
            real_write(self, data[:40])  # the first blocks reached the disk, then it filled
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(self, data)

    with monkeypatch.context() as m:
        m.setattr(Path, "write_bytes", disk_fills_up)
        first = judge_render.render_contact_sheets(db, [7], "multi4", capture_multi=_capture)
    assert first == {
        "rendered": 0,
        "errors": 1,
        "failures": [{"oid": 7, "error": "OSError: [Errno 28] No space left on device"}],
    }

    second = judge_render.render_contact_sheets(db, [7], "multi4", capture_multi=_capture)
    assert second == {"rendered": 1, "errors": 0, "failures": []}
    assert _decodes(tmp_path / "renders" / "7_multi4.png") == (32, 32)
