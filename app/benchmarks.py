"""Curated benchmark loader — register real, openly-licensed 3D assets as tasks.

A manifest (JSON list of entries) maps a curated asset file to a (category, task,
generator). Each entry records source/license/attribution provenance, stored in
model_output.meta_json. Idempotent via the content-hash dedup in register_output.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import ingest
from .models import ModelOutput, Task

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ("task_slug", "category", "title", "prompt", "generator_slug", "file", "format")


def _read_manifest(path: Path) -> list:
    """Parse a manifest file into its list of (unchecked) entries.

    Read as bytes: json.loads detects UTF-8/16/32 and drops a UTF-8 BOM itself, where
    read_text() would decode with the locale's encoding and fail on a non-ASCII title
    under a C locale, or on the BOM a Windows editor writes.
    """
    entries = json.loads(Path(path).read_bytes())
    if not isinstance(entries, list):
        raise ingest.IngestError("Manifest must be a JSON list of entries.")
    return entries


def _check_entry(i: int, e: object) -> None:
    """Raise IngestError naming entry `i` if it is not an object with every required string."""
    if not isinstance(e, dict):
        # A string entry would otherwise pass `field in e` as a substring test.
        raise ingest.IngestError(f"Manifest entry {i} is a {type(e).__name__}, not an object.")
    missing = [f for f in REQUIRED_FIELDS if f not in e]
    if missing:
        raise ingest.IngestError(f"Manifest entry {i} missing fields: {missing}")
    not_str = [f for f in REQUIRED_FIELDS if not isinstance(e[f], str)]
    if not_str:
        raise ingest.IngestError(f"Manifest entry {i} fields must be strings: {not_str}")


def load_manifest(path: Path) -> list[dict]:
    """Parse + lightly validate a benchmark manifest. Raises on malformed entries."""
    entries = _read_manifest(path)
    for i, e in enumerate(entries):
        _check_entry(i, e)
    return entries


def _asset_path(assets_dir: Path, file: str) -> Path:
    """Resolve entry["file"] against assets_dir, refusing a path that leaves it.

    The check is lexical (abspath, not resolve), so `..` and absolute paths cannot reach
    outside assets_dir, while a symlink a curator placed inside it still works.
    """
    root = os.path.abspath(assets_dir)
    path = os.path.abspath(os.path.join(root, file))
    if os.path.commonpath([root, path]) != root:
        raise ingest.IngestError(
            f"Benchmark file {file!r} is outside the assets directory {str(assets_dir)!r}."
        )
    return Path(path)


def _task_for_slug(db: Session, entry: dict) -> Task:
    """Find-or-create the task for an entry, keyed by title (the grouping key by design)."""
    existing = db.execute(select(Task).where(Task.title == entry["title"])).scalars().first()
    if existing is not None:
        return existing
    ingest.upsert_category(db, entry["category"])
    return ingest.create_task(
        db,
        category_slug=entry["category"],
        title=entry["title"],
        prompt=entry["prompt"],
        criteria_note=entry.get("criteria_note", ""),
    )


_PROVENANCE_FIELDS = ("source", "license", "attribution")


def _provenance(entry: dict) -> dict[str, str]:
    """The entry's optional source/license/attribution, checked against the row's columns.

    These are what the release LICENSE and the export gate read (public_export.is_own_output keys
    off `source`), so they must land on the ModelOutput row, not only in meta_json. A value the
    column cannot hold (Postgres refuses an over-long VARCHAR at flush) or that is not a string is
    that entry's IngestError: truncating it would publish a different licence or attribution.
    """
    out = {}
    for field in _PROVENANCE_FIELDS:
        value = entry.get(field, "")
        if value is None:
            value = ""
        if not isinstance(value, str):
            raise ingest.IngestError(
                f"Manifest entry {entry.get('title')!r}: {field!r} must be a string, not "
                f"{type(value).__name__}."
            )
        width = ModelOutput.__table__.c[field].type.length
        if len(value) > width:
            raise ingest.IngestError(
                f"Manifest entry {entry.get('title')!r}: {field!r} is {len(value)} characters; "
                f"the column holds {width}."
            )
        out[field] = value
    return out


def register_benchmark_entry(db: Session, entry: dict, assets_dir: Path) -> tuple[int, bool]:
    """Register one manifest entry's asset as a ModelOutput. Returns (output_id, created).

    entry["file"] is resolved relative to assets_dir; a path that leaves it raises IngestError.
    The entry's source/license/attribution are written to the row's own columns (and kept in
    meta_json): left only in meta_json, the row read source=bio3d-arena with no licence, and the
    release LICENSE declared a third-party asset our own CC-BY-4.0 work.
    """
    prov = _provenance(entry)
    data = _asset_path(assets_dir, entry["file"]).read_bytes()
    task = _task_for_slug(db, entry)
    meta = {
        "benchmark": True,
        "task_slug": entry["task_slug"],
        **prov,
    }
    output, created = ingest.register_output(
        db,
        task_id=task.id,
        generator_slug=entry["generator_slug"],
        data=data,
        ext=entry["format"],
        title=entry.get("output_title", ""),
        meta=meta,
        generator_name=entry.get("generator_name"),
        source=prov["source"] or None,
    )
    if created:
        output.license = prov["license"] or None
        output.attribution = prov["attribution"] or None
        db.flush()
    return output.id, created


def load_benchmarks(db: Session, manifest_path: Path, assets_dir: Path) -> dict:
    """Register every entry in a manifest. Idempotent (content-hash dedup).

    entry["file"] paths are resolved relative to assets_dir.
    Multiple entries sharing the same title map to the same Task (by design).

    One bad entry is that entry's failure, not the batch's: an entry that is not an object,
    lacks a required string field, names a file that is missing or outside assets_dir, or
    holds an asset that does not validate is rolled back to its own savepoint (so no Task,
    Category or Generator it created is left in the session), logged at ERROR, listed in
    summary["failed"] as {"index", "file", "error"}, and the remaining entries still load.
    A manifest that cannot be read or is not a JSON list raises.
    """
    entries = _read_manifest(manifest_path)
    tasks: set[str] = set()
    outputs = skipped = 0
    failed: list[dict] = []
    for i, entry in enumerate(entries):
        try:
            with db.begin_nested():
                _check_entry(i, entry)
                _, created = register_benchmark_entry(db, entry, Path(assets_dir))
        except (ValueError, OSError) as exc:  # IngestError, JSON/Unicode errors, unreadable file
            file = entry.get("file") if isinstance(entry, dict) else None
            logger.error("benchmark manifest entry %d (file %r) not loaded: %s", i, file, exc)
            failed.append({"index": i, "file": file, "error": str(exc)})
            continue
        tasks.add(entry["title"])
        if created:
            outputs += 1
        else:
            skipped += 1
    db.flush()
    return {"tasks": len(tasks), "outputs": outputs, "skipped": skipped, "failed": failed}
