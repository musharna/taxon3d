"""Regression tests from the 2026-12-15 correctness review of app/ingest.py.

Each test was seen to fail on the code before its fix, and sits beside a positive control that
the valid path still works. Nothing here touches a GPU, Blender, a subprocess or the network;
storage is replaced with an in-memory recorder where a test needs to see what was written.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import uuid

import pytest
import trimesh
from sqlalchemy import select

from app import ingest
from app.database import SessionLocal, init_db
from app.ingest import IngestError
from app.models import Category, Generator, ModelOutput, Task


def setup_module(_m):
    init_db()


def _glb(size: float = 1.0) -> bytes:
    buf = io.BytesIO()
    trimesh.creation.box((size, size, size)).export(buf, file_type="glb")
    return buf.getvalue()


def _task(db) -> Task:
    cat = Category(slug=f"ic-{uuid.uuid4().hex[:8]}", name="C")
    db.add(cat)
    db.flush()
    t = Task(category_id=cat.id, title=f"ic-{uuid.uuid4().hex[:8]}", prompt="p")
    db.add(t)
    db.commit()
    return t


class _RecordingStorage:
    """Stands in for the storage backend: records every save, keeps the bytes readable."""

    def __init__(self):
        self.blobs: dict[str, bytes] = {}

    def save(self, rel_path: str, data: bytes) -> None:
        self.blobs[rel_path] = data

    def read(self, rel_path: str) -> bytes:
        return self.blobs[rel_path]


# ---------------------------------------------------------------- meta cannot restate sha256


def test_a_caller_meta_sha256_cannot_break_the_content_dedup():
    """`meta` was merged AFTER the computed sha256, so a meta carrying its own "sha256" key
    replaced the dedup key: re-posting identical bytes compared against the caller's string,
    never matched, and stored and registered the same asset again."""
    with SessionLocal() as db:
        t = _task(db)
        slug = f"ic-{uuid.uuid4().hex}"
        data = _glb()
        meta = {"sha256": "not-the-digest", "seed": 3}
        first, created = ingest.register_output(db, t.id, slug, data, meta=meta)
        db.commit()
        again, created_again = ingest.register_output(db, t.id, slug, data, meta=meta)
        db.commit()
        assert created and not created_again
        assert again.id == first.id
        assert db.query(ModelOutput).filter_by(task_id=t.id).count() == 1


def test_server_computed_provenance_wins_and_caller_keys_are_kept():
    """Positive control and the other half of the fix: the server's sha256 and geometry stats
    are what is recorded, and every caller key that does not collide survives untouched."""
    with SessionLocal() as db:
        t = _task(db)
        data = _glb()
        out, created = ingest.register_output(
            db,
            t.id,
            f"ic-{uuid.uuid4().hex}",
            data,
            meta={"sha256": "x", "kind": "fake", "vertices": -1, "seed": 7, "depiction": "leaf"},
        )
        db.commit()
        recorded = json.loads(out.meta_json)
        assert created
        assert recorded["sha256"] == ingest.sha256(data)
        assert recorded["kind"] == "mesh" and recorded["vertices"] > 0
        assert recorded["ingested"] is True
        assert recorded["seed"] == 7 and recorded["depiction"] == "leaf"


# ------------------------------------------------- a rejected asset leaves the session clean


def test_a_rejected_asset_does_not_create_its_generator():
    """register_output upserted (and flushed) the generator BEFORE validating the bytes, so an
    IngestError for an unparseable asset left a brand-new Generator row in the caller's session;
    a batch that skips bad items and commits once at the end persisted a phantom generator."""
    with SessionLocal() as db:
        t = _task(db)
        slug = f"ic-{uuid.uuid4().hex}"
        with pytest.raises(IngestError, match="Could not parse glb"):
            ingest.register_output(db, t.id, slug, b"not a glb", generator_name="Phantom")
        assert db.execute(select(Generator).where(Generator.slug == slug)).first() is None
        db.rollback()


def test_a_rejected_asset_does_not_rename_an_existing_generator():
    with SessionLocal() as db:
        t = _task(db)
        slug = f"ic-{uuid.uuid4().hex}"
        ingest.upsert_generator(db, slug, name="Original", paradigm="text_native")
        db.commit()
        with pytest.raises(IngestError, match="no geometry|Could not parse"):
            ingest.register_output(db, t.id, slug, b"", generator_name="Renamed")
        gen = db.execute(select(Generator).where(Generator.slug == slug)).scalars().one()
        assert gen.name == "Original"
        db.rollback()


def test_a_valid_asset_in_a_batch_after_a_rejected_one_still_registers():
    """Positive control for the batch path: the bad item raises alone and the good one lands."""
    with SessionLocal() as db:
        t = _task(db)
        slug = f"ic-{uuid.uuid4().hex}"
        results = []
        for data in (b"junk", _glb()):
            try:
                results.append(ingest.register_output(db, t.id, slug, data))
            except ingest.IngestError:
                results.append(None)
        db.commit()
        assert results[0] is None and results[1][1] is True
        gens = db.execute(select(Generator).where(Generator.slug == slug)).scalars().all()
        assert len(gens) == 1


# ------------------------------------------- no blob is written for a record that cannot exist


def test_unserializable_meta_writes_no_blob(monkeypatch):
    """The asset was saved to storage and only then was meta serialized, so a meta value
    json.dumps cannot encode raised after the write and left an orphaned upload in storage."""
    store = _RecordingStorage()
    monkeypatch.setattr(ingest, "get_storage", lambda: store)
    with SessionLocal() as db:
        t = _task(db)
        with pytest.raises(TypeError, match="not JSON serializable"):
            ingest.register_output(
                db, t.id, f"ic-{uuid.uuid4().hex}", _glb(), meta={"when": dt.datetime.now()}
            )
        assert store.blobs == {}
        db.rollback()


def test_a_serializable_meta_writes_exactly_one_blob(monkeypatch):
    """Positive control: the valid path still writes the asset once, under uploads/."""
    store = _RecordingStorage()
    monkeypatch.setattr(ingest, "get_storage", lambda: store)
    with SessionLocal() as db:
        t = _task(db)
        data = _glb()
        out, created = ingest.register_output(
            db, t.id, f"ic-{uuid.uuid4().hex}", data, meta={"when": "2026-12-15"}
        )
        assert created
        assert list(store.blobs) == [out.asset_path]
        assert out.asset_path.startswith("uploads/") and out.asset_path.endswith(".glb")
        assert store.blobs[out.asset_path] == data
        db.rollback()


# ---------------------------------------------------- an id no column can hold is just unknown


@pytest.mark.parametrize("task_id", [2**63, 2**70, -(2**63) - 1])
def test_a_task_id_beyond_the_integer_column_is_an_unknown_task(task_id):
    """db.get with an id past SQLite's signed 64-bit INTEGER raised OverflowError, so
    POST /api/outputs with such a task_id was a 500 instead of the documented 400."""
    with SessionLocal() as db:
        with pytest.raises(IngestError, match=f"Unknown task_id {task_id}"):
            ingest.register_output(db, task_id, "ic-gen", _glb())


@pytest.mark.parametrize("task_id", [0, -1, 2**63 - 1, -(2**63)])
def test_a_task_id_at_the_column_bounds_is_looked_up(task_id):
    """Positive control: ids the column can hold are looked up and answer unknown normally."""
    with SessionLocal() as db:
        with pytest.raises(IngestError, match=f"Unknown task_id {task_id}"):
            ingest.register_output(db, task_id, "ic-gen", _glb())


def test_the_route_answers_400_for_a_task_id_beyond_the_column():
    from fastapi.testclient import TestClient

    from app.main import app

    r = TestClient(app).post(
        "/api/outputs",
        data={"task_id": str(2**70), "generator_slug": "ic-gen"},
        files={"file": ("a.glb", _glb(), "model/gltf-binary")},
        headers={"X-Admin-Token": "test-token"},
    )
    assert r.status_code == 400 and "Unknown task_id" in r.json()["detail"]


# ------------------------------------------- only real line breaks split a molecular file

_V2000 = (
    "{title}\n  RDKit          3D\n\n"
    "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
    "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    "    1.5000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
    "  1  2  1  0\nM  END\n$$$$\n"
)


@pytest.mark.parametrize("sep", [" ", " ", "\x85", "\x0c", "\x0b", "\x1c", "\x1e"])
def test_a_mol_title_holding_a_unicode_line_separator_still_validates(sep):
    """str.splitlines() also breaks on \\x0b, \\x0c, \\x1c-\\x1e, \\x85, U+2028 and U+2029, so a
    molecule title holding one shifted every line down and the counts line was read from the
    wrong row: a valid MOL was rejected as "counts line missing V2000/V3000 tag". MOL/SDF/PDB
    are line-oriented on \\n, \\r\\n and \\r only (as 3Dmol.js parses them)."""
    data = _V2000.format(title=f"caffeine{sep}form").encode()
    stats = ingest.validate_asset(data, "sdf")
    assert stats["atoms"] == 2 and stats["molecules"] == 1


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_a_plain_mol_validates_under_every_real_line_ending(newline):
    """Positive control: \\n, \\r\\n and bare \\r all still split lines."""
    data = _V2000.format(title="caffeine").replace("\n", newline).encode()
    assert ingest.validate_asset(data, "mol")["atoms"] == 2


def test_a_pdb_remark_holding_a_form_feed_does_not_count_as_an_atom():
    """The same splitlines() quirk let text after a form feed inside a REMARK start a new
    "line", so "REMARK x\\x0cATOM..." was counted as an atom, and a PDB whose only "atom" was
    such a fragment passed validation with nothing for the viewer to draw."""
    data = b"REMARK   1 note\x0cATOM      1  N   ALA A   1       0.0   0.0   0.0\nEND\n"
    with pytest.raises(IngestError, match="no ATOM/HETATM"):
        ingest.validate_asset(data, "pdb")


def test_a_pdb_with_atom_records_counts_them():
    """Positive control."""
    data = (
        b"REMARK   1 note\n"
        b"ATOM      1  N   ALA A   1       0.0   0.0   0.0\r\n"
        b"HETATM    2  O   HOH A   2       1.0   0.0   0.0\n"
    )
    assert ingest.validate_asset(data, "pdb") == {"kind": "molecular", "atoms": 2}
