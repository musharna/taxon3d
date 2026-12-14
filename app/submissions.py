"""Community submission + moderation queue.

Authors submit a 3D output for a task; it is validated + stored immediately but
held as `pending`. An admin approves (→ a ModelOutput reusing the stored blob
enters the arena) or rejects (with a note). Keeps untrusted content out of the
rankings until a human signs off.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from pathlib import Path

from sqlalchemy import delete, func, insert, literal, select, text
from sqlalchemy.orm import Session

from . import ingest
from .models import ModelOutput, Submission, Task
from .storage import get_storage


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


#: A row the public submit route inserts BEFORE it reads the upload, to hold one of the session's
#: SUBMIT_MAX_PENDING slots while the bytes arrive. It becomes `pending` once the asset is stored,
#: or is deleted if the request fails. The moderation queue lists `pending` only.
RESERVED = "reserved"
_HOLDS_SLOT = ("pending", RESERVED)


def reserve_slot(db: Session, session_id: str, task_id: int, cap: int) -> int | None:
    """Atomically claim one of `session_id`'s `cap` unmoderated-submission slots.

    Returns the id of a new `reserved` row, or None when the session already holds `cap`. The
    count and the insert are one INSERT ... SELECT ... WHERE (count) < cap, committed before the
    caller awaits anything, so a concurrent request from the same session sees this slot taken.
    Counting first and inserting after the upload (the earlier design) let every request in a
    burst read the same stale count. On Postgres, READ COMMITTED would still let two concurrent
    statements see the same count, so a transaction-scoped advisory lock on the session
    serializes them; SQLite runs one writer at a time and needs none.
    """
    if db.get_bind().dialect.name == "postgresql":
        db.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": f"submit-slot:{session_id}"}
        )
    held = (
        select(func.count(Submission.id))
        .where(Submission.session_id == session_id, Submission.status.in_(_HOLDS_SLOT))
        .scalar_subquery()
    )
    row = {
        Submission.task_id: task_id,
        Submission.generator_slug: "",
        Submission.generator_name: "",
        Submission.title: "",
        Submission.asset_path: "",
        Submission.asset_format: "",
        Submission.meta_json: "{}",
        Submission.submitter: "",
        Submission.session_id: session_id,
        Submission.status: RESERVED,
        Submission.review_note: "",
        Submission.created: _utcnow(),
    }
    source = select(*(literal(v, c.type) for c, v in row.items())).where(held < cap)
    stmt = (
        insert(Submission)
        .from_select(list(row), source, include_defaults=False)
        .returning(Submission.id)
    )
    slot = db.execute(stmt).scalar()
    db.commit()
    return slot


def release_slot(db: Session, slot: int) -> None:
    """Give back a reservation whose request failed before its asset was stored."""
    db.execute(delete(Submission).where(Submission.id == slot, Submission.status == RESERVED))
    db.commit()


def create_submission(
    db: Session,
    task_id: int,
    generator_slug: str,
    data: bytes,
    ext: str = "glb",
    title: str = "",
    meta: dict | None = None,
    submitter: str = "",
    session_id: str = "",
    generator_name: str = "",
    slot: int | None = None,
) -> Submission:
    """Validate + store a submitted asset and queue it for moderation.

    `slot` is a row from `reserve_slot`; it is filled in and becomes `pending`, rather than a
    second row being added."""
    task = db.get(Task, task_id)
    if task is None:
        raise ingest.IngestError(f"Unknown task_id {task_id}.")
    if not generator_slug:
        raise ingest.IngestError("generator_slug is required.")
    stats = ingest.validate_asset(data, ext)  # reject unparseable/empty up front
    # Submitter-supplied keys first, server-computed ones last: the moderator reads sha256 and
    # the geometry stats from this record, so the submitter must not be able to restate them.
    provenance = {**(meta or {}), "sha256": ingest.sha256(data), "submitted": True, **stats}
    rel = str(Path("submissions") / f"{uuid.uuid4().hex}.{ext.lower()}").replace("\\", "/")
    get_storage().save(rel, data)
    fields = {
        "task_id": task_id,
        "generator_slug": generator_slug,
        "generator_name": generator_name or "",
        "title": title,
        "asset_path": rel,
        "asset_format": ext.lower(),
        "meta_json": json.dumps(provenance),
        "submitter": submitter,
        "session_id": session_id,
        "status": "pending",
    }
    if slot is None:
        sub = Submission(**fields)
        db.add(sub)
    else:
        sub = db.get(Submission, slot)
        if sub is None or sub.status != RESERVED:
            raise ingest.IngestError("Submission slot is no longer reserved.")
        for name, value in fields.items():
            setattr(sub, name, value)
    db.flush()
    return sub


def approve(db: Session, submission_id: int, note: str = "") -> ModelOutput:
    """Approve a pending submission → create a ModelOutput reusing the stored blob."""
    sub = db.get(Submission, submission_id)
    if sub is None:
        raise ingest.IngestError("Unknown submission.")
    if sub.status != "pending":
        raise ingest.IngestError(f"Submission already {sub.status}.")
    gen = ingest.upsert_generator(db, sub.generator_slug, name=sub.generator_name or None)
    task = db.get(Task, sub.task_id)
    output = ModelOutput(
        task_id=sub.task_id,
        generator_id=gen.id,
        title=sub.title or f"{task.title} — {gen.name}",
        asset_path=sub.asset_path,
        asset_format=sub.asset_format,
        meta_json=sub.meta_json,
    )
    db.add(output)
    db.flush()
    sub.status = "approved"
    sub.review_note = note
    sub.model_output_id = output.id
    sub.reviewed_at = _utcnow()
    return output


def reject(db: Session, submission_id: int, note: str = "") -> Submission:
    sub = db.get(Submission, submission_id)
    if sub is None:
        raise ingest.IngestError("Unknown submission.")
    if sub.status != "pending":
        raise ingest.IngestError(f"Submission already {sub.status}.")
    sub.status = "rejected"
    sub.review_note = note
    sub.reviewed_at = _utcnow()
    return sub


def list_submissions(db: Session, status: str | None = None) -> list[Submission]:
    stmt = select(Submission).order_by(Submission.created.desc())
    if status:
        stmt = stmt.where(Submission.status == status)
    return list(db.execute(stmt).scalars().all())
