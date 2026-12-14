"""register_output's content dedup reads each existing output's recorded sha256."""

from __future__ import annotations

import io
import uuid

import pytest
import trimesh

from app import ingest
from app.database import SessionLocal, init_db
from app.models import Category, ModelOutput, Task


def setup_module(_m):
    init_db()


def _glb() -> bytes:
    buf = io.BytesIO()
    trimesh.creation.box((1, 1, 1)).export(buf, file_type="glb")
    return buf.getvalue()


def _task(db) -> Task:
    cat = Category(slug=f"dd-{uuid.uuid4().hex[:8]}", name="C")
    db.add(cat)
    db.flush()
    t = Task(category_id=cat.id, title=f"dd-{uuid.uuid4().hex[:8]}", prompt="p")
    db.add(t)
    db.commit()
    return t


def _register(db, task_id: int, slug: str, data: bytes):
    return ingest.register_output(
        db, task_id=task_id, generator_slug=slug, data=data, ext="glb", paradigm="text_native"
    )


def test_identical_bytes_dedup_to_the_existing_output():
    """Positive control: re-posting the same bytes returns the existing row."""
    with SessionLocal() as db:
        t = _task(db)
        slug = f"dd-{uuid.uuid4().hex}"
        first, created = _register(db, t.id, slug, _glb())
        db.commit()
        again, created_again = _register(db, t.id, slug, _glb())
        assert created and not created_again and again.id == first.id


def test_an_unparseable_meta_json_raises_instead_of_duplicating():
    """An existing output whose meta_json no longer parses used to be skipped, so its bytes
    were never compared and the same asset was stored and registered a second time."""
    with SessionLocal() as db:
        t = _task(db)
        slug = f"dd-{uuid.uuid4().hex}"
        first, _ = _register(db, t.id, slug, _glb())
        good_meta = first.meta_json
        first.meta_json = '{"sha256": "trunc'
        db.commit()
        try:
            with pytest.raises(
                ValueError, match=rf"output {first.id}: meta_json is not valid JSON"
            ):
                _register(db, t.id, slug, _glb())
            db.rollback()
            assert db.query(ModelOutput).filter_by(task_id=t.id).count() == 1
        finally:
            # The suite shares one database, and later tests read every output's meta_json.
            db.rollback()
            first.meta_json = good_meta
            db.commit()


@pytest.mark.parametrize(
    ("bad", "says"),
    [(None, "meta_json is not valid JSON"), ("null", "meta_json is a NoneType, not an object")],
)
def test_a_null_or_non_object_meta_json_raises_the_same_named_error(bad, says):
    """json.loads(None) raises TypeError and a meta_json of "null" parses to None, so neither
    reached the named ValueError: each escaped as a bare TypeError/AttributeError naming no
    output. The column is NOT NULL, so the NULL is held in memory (no autoflush)."""
    with SessionLocal() as db:
        t = _task(db)
        slug = f"dd-{uuid.uuid4().hex}"
        first, _ = _register(db, t.id, slug, _glb())
        db.commit()
        good_meta = first.meta_json
        try:
            with db.no_autoflush:
                first.meta_json = bad
                with pytest.raises(ValueError, match=rf"output {first.id}: {says}"):
                    _register(db, t.id, slug, _glb())
        finally:
            db.rollback()
            first.meta_json = good_meta
            db.commit()
