"""seed_all's two failure paths: a force reseed that fails part-way, and a bad bundled
benchmark entry.

Every test runs on a private SQLite file (FK enforcement on, as the app's own engine does),
so nothing here reads or writes the suite's shared database. Storage is the local backend
under the suite's temp ASSET_DIR, except where a test swaps in a remote stand-in whose
upload fails; no network call is made.
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import sessionmaker

from app import benchmarks, seed
from app.assets_gen import build_asset
from app.models import (
    Base,
    Category,
    Criterion,
    Generator,
    ModelOutput,
    ReconTask,
    Task,
    Vote,
)


def _private_factory(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'bio3d_test_seed_private.db'}", future=True)

    @event.listens_for(eng, "connect")
    def _fk_on(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng, autoflush=False, expire_on_commit=False, future=True)


def _counts(db) -> dict[str, int]:
    return {
        m.__tablename__: db.execute(select(func.count()).select_from(m)).scalar_one()
        for m in (Category, Criterion, Generator, Task, ModelOutput, ReconTask, Vote)
    }


class _UnreachableBucket:
    """A remote storage backend whose upload fails, as an S3 bucket does when unreachable."""

    remote = True

    def save(self, rel, data):  # noqa: ANN001
        raise OSError(f"bucket unreachable while saving {rel}")


# --- force reseed atomicity -----------------------------------------------------------------


def _seeded_with_marker(factory, monkeypatch):
    """A seeded private DB holding one extra category that only a wipe can remove."""
    monkeypatch.setattr(seed, "SessionLocal", factory)
    assert seed.seed_all()["status"] == "seeded"
    with factory() as db:
        db.add(Category(slug="marker", name="Marker"))
        db.commit()
        return _counts(db)


def test_a_force_reseed_whose_upload_fails_leaves_the_database_as_it_was(tmp_path, monkeypatch):
    """The wipe used to be committed before the reseed began, so a reseed that failed on its
    first upload left an empty database (every vote gone, no demo data either)."""
    factory = _private_factory(tmp_path)
    before = _seeded_with_marker(factory, monkeypatch)

    monkeypatch.setattr(seed, "get_storage", lambda: _UnreachableBucket())
    with pytest.raises(OSError, match="bucket unreachable while saving seed/"):
        seed.seed_all(force=True)

    with factory() as db:
        assert _counts(db) == before
        assert db.execute(select(Category.slug).where(Category.slug == "marker")).scalar_one()


def test_a_force_reseed_on_a_callers_session_is_undone_by_its_rollback(tmp_path, monkeypatch):
    """Same failure through a session the caller owns: the caller's rollback restores it."""
    factory = _private_factory(tmp_path)
    before = _seeded_with_marker(factory, monkeypatch)

    monkeypatch.setattr(seed, "get_storage", lambda: _UnreachableBucket())
    db = factory()
    try:
        with pytest.raises(OSError, match="bucket unreachable"):
            seed.seed_all(db, force=True)
        db.rollback()
        assert _counts(db) == before
    finally:
        db.close()


def test_a_force_reseed_that_succeeds_still_wipes_and_rebuilds(tmp_path, monkeypatch):
    """Positive control: with storage working, --force removes the marker and reseeds the
    same corpus a fresh seed builds."""
    factory = _private_factory(tmp_path)
    before = _seeded_with_marker(factory, monkeypatch)

    result = seed.seed_all(force=True)
    assert result["status"] == "seeded"
    with factory() as db:
        after = _counts(db)
        assert db.execute(select(Category).where(Category.slug == "marker")).first() is None
    assert after == {**before, "category": before["category"] - 1}


# --- bundled benchmark entries ------------------------------------------------------------


@pytest.fixture
def bench_dir(tmp_path):
    """Stands in for the bundled benchmark directory: entry files must lie inside it, as
    benchmarks.register_benchmark_entry refuses a path that leaves its assets directory."""
    d = tmp_path / "bench"
    d.mkdir()
    (d / "manifest.json").write_text("[]")  # read through the _read_manifest stand-in below
    return d


@pytest.fixture
def good_glb(bench_dir):
    path = bench_dir / "bench_good.glb"
    build_asset("cell", 7, path)
    return path


def _entry(file, title, *, category="plants", generator="bench-gen"):  # noqa: ANN001
    return {
        "task_slug": title.lower().replace(" ", "-"),
        "category": category,
        "title": title,
        "prompt": "p",
        "generator_slug": generator,
        "file": file.name,  # relative to the bench dir, as the bundled manifest's entries are
        "format": "glb",
    }


def _seed_with_manifest(tmp_path, monkeypatch, bench_dir, entries):
    """seed_all on a fresh private DB, with the bundled manifest replaced by `entries`."""
    factory = _private_factory(tmp_path)
    monkeypatch.setattr(seed, "BENCHMARK_DIR", bench_dir)
    monkeypatch.setattr(benchmarks, "_read_manifest", lambda _path: entries)
    db = factory()
    return db, seed.seed_all(db)


def test_a_bad_benchmark_entry_is_rolled_back_alone_and_named(
    tmp_path, monkeypatch, bench_dir, good_glb
):
    """A junk asset used to leave its category, task and generator committed (validation runs
    after they are created), drop the good entries from the summary, and report the whole
    load as skipped although the entries before it had been written."""
    junk = bench_dir / "junk.glb"
    junk.write_bytes(b"not a glb")
    entries = [
        _entry(good_glb, "Bench good"),
        _entry(junk, "Bench junk", category="bench-junk-cat", generator="bench-junk-gen"),
        _entry(good_glb, "Bench good after", generator="bench-gen-2"),
    ]
    db, result = _seed_with_manifest(tmp_path, monkeypatch, bench_dir, entries)
    try:
        assert result["status"] == "seeded"
        bench = result["benchmarks"]
        assert {k: bench[k] for k in ("tasks", "outputs", "skipped")} == {
            "tasks": 2,
            "outputs": 2,
            "skipped": 0,
        }
        assert len(bench["failed"]) == 1
        assert bench["failed"][0].startswith(f"entry 1 ({junk.name!r}): IngestError")

        titles = set(db.execute(select(Task.title)).scalars())
        assert {"Bench good", "Bench good after"} <= titles
        assert "Bench junk" not in titles
        assert db.execute(select(Category).where(Category.slug == "bench-junk-cat")).first() is None
        assert (
            db.execute(select(Generator).where(Generator.slug == "bench-junk-gen")).first() is None
        )
    finally:
        db.close()


def test_a_benchmark_entry_the_database_refuses_does_not_abort_the_seed(
    tmp_path, monkeypatch, bench_dir, good_glb
):
    """A NOT NULL refusal (a null title) left the session needing a rollback, so the very next
    seeding step raised PendingRollbackError and the seed died: the opposite of the "seeding
    must not fail on a bad asset" the except clause promised.

    The entry check now refuses a null title before any write, so the title is nulled after
    that check, at registration, to keep this a refusal by the database itself."""
    real_register = benchmarks.register_benchmark_entry

    def register_null_title(db, entry, assets_dir):  # noqa: ANN001
        if entry["generator_slug"] == "bench-null-gen":
            entry = {**entry, "title": None}
        return real_register(db, entry, assets_dir)

    monkeypatch.setattr(benchmarks, "register_benchmark_entry", register_null_title)
    bad = _entry(good_glb, "placeholder", generator="bench-null-gen")
    entries = [_entry(good_glb, "Bench good"), bad]
    db, result = _seed_with_manifest(tmp_path, monkeypatch, bench_dir, entries)
    try:
        assert result["status"] == "seeded"
        assert result["benchmarks"]["outputs"] == 1
        assert result["benchmarks"]["failed"][0].startswith(
            f"entry 1 ({good_glb.name!r}): IntegrityError"
        )
        # the steps after the benchmark load ran and were committed
        assert db.execute(select(func.count()).select_from(ReconTask)).scalar_one() == 4
        assert db.execute(select(Task).where(Task.title == "Bench good")).first() is not None
    finally:
        db.close()


def test_a_malformed_manifest_is_named_and_the_seed_goes_on(tmp_path, monkeypatch):
    def _refuse(_path):  # noqa: ANN001
        raise benchmarks.ingest.IngestError("Manifest must be a JSON list of entries.")

    factory = _private_factory(tmp_path)
    monkeypatch.setattr(benchmarks, "_read_manifest", _refuse)
    db = factory()
    try:
        result = seed.seed_all(db)
        assert result["status"] == "seeded"
        assert result["benchmarks"] == {
            "tasks": 0,
            "outputs": 0,
            "skipped": 0,
            "failed": ["manifest: IngestError: Manifest must be a JSON list of entries."],
        }
    finally:
        db.close()


def test_good_benchmark_entries_all_load(tmp_path, monkeypatch, bench_dir, good_glb):
    """Positive control: no failures, every entry counted, a repeat of the same bytes for the
    same (task, generator) counted as skipped by register_output's dedup."""
    entries = [
        _entry(good_glb, "Bench one"),
        _entry(good_glb, "Bench two", generator="bench-gen-2"),
        _entry(good_glb, "Bench one"),
    ]
    db, result = _seed_with_manifest(tmp_path, monkeypatch, bench_dir, entries)
    try:
        assert result["benchmarks"] == {"tasks": 2, "outputs": 2, "skipped": 1, "failed": []}
        metas = [
            json.loads(m)
            for m in db.execute(
                select(ModelOutput.meta_json)
                .join(Task, Task.id == ModelOutput.task_id)
                .where(Task.title.in_(["Bench one", "Bench two"]))
            ).scalars()
        ]
        assert sorted(m["task_slug"] for m in metas) == ["bench-one", "bench-two"]
    finally:
        db.close()
