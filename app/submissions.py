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
from typing import NoReturn

from sqlalchemy import delete, func, insert, literal, select, text, update
from sqlalchemy.orm import Session

from . import ingest, paradigms
from .models import Generator, ModelOutput, Submission, Task
from .storage import get_storage


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class UnknownSubmission(ingest.IngestError):
    """No submission has this id. A distinct type from "already moderated" so the admin routes
    can answer it as the 404 their sibling routes give an unknown id, not as a 400 conflict."""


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
    second row being added.

    Every check that can refuse the submission runs before the upload is written to storage:
    storage has no delete, so a blob written ahead of a refusal is an orphan nothing reclaims."""
    task = db.get(Task, task_id)
    if task is None:
        raise ingest.IngestError(f"Unknown task_id {task_id}.")
    if not generator_slug:
        raise ingest.IngestError("generator_slug is required.")
    sub = None
    if slot is not None:
        sub = db.get(Submission, slot)
        if sub is None or sub.status != RESERVED:
            raise ingest.IngestError("Submission slot is no longer reserved.")
    stats = ingest.validate_asset(data, ext)  # reject unparseable/empty up front
    # Submitter-supplied keys first, server-computed ones last: the moderator reads sha256 and
    # the geometry stats from this record, so the submitter must not be able to restate them.
    # `lod` is server-owned too: the export stamps it on outputs it generated a decimated
    # companion for, and the ballot advertises /media/o/{id}.lod.glb on its word alone
    # (routes/vote._arena_lod_url). A submitted asset has no companion, so the flag is dropped.
    submitted = {k: v for k, v in (meta or {}).items() if k != "lod"}
    provenance = {**submitted, "sha256": ingest.sha256(data), "submitted": True, **stats}
    meta_json = json.dumps(provenance)
    rel = str(Path("submissions") / f"{uuid.uuid4().hex}.{ext.lower()}").replace("\\", "/")
    fields = {
        "task_id": task_id,
        "generator_slug": generator_slug,
        "generator_name": generator_name or "",
        "title": title,
        "asset_path": rel,
        "asset_format": ext.lower(),
        "meta_json": meta_json,
        "submitter": submitter,
        "session_id": session_id,
        "status": "pending",
    }
    get_storage().save(rel, data)
    if sub is None:
        sub = Submission(**fields)
        db.add(sub)
    else:
        for name, value in fields.items():
            setattr(sub, name, value)
    db.flush()
    return sub


def _claim_pending(db: Session, submission_id: int, status: str, note: str) -> Submission:
    """Move one `pending` submission to `status` in a single conditional UPDATE.

    Reading `status == "pending"` and writing afterwards let two moderators who both read the
    row before either committed both act: two approvals made two ModelOutputs from one blob, and
    an approval plus a rejection left a `rejected` row whose output was in the arena. The WHERE
    clause makes the database the arbiter: the second UPDATE matches no row and is refused."""
    claimed = db.execute(
        update(Submission)
        .where(Submission.id == submission_id, Submission.status == "pending")
        .values(status=status, review_note=note, reviewed_at=_utcnow())
        .execution_options(synchronize_session=False)
    )
    if claimed.rowcount != 1:
        _refuse(db, submission_id)
    return db.get(Submission, submission_id, populate_existing=True)


def _refuse(db: Session, submission_id: int) -> NoReturn:
    """Raise the reason `submission_id` cannot be moderated: it does not exist, or it is not
    `pending` (already moderated, or a `reserved` slot with no asset yet)."""
    current = db.execute(select(Submission.status).where(Submission.id == submission_id)).scalar()
    if current is None:
        raise UnknownSubmission("Unknown submission.")
    raise ingest.IngestError(f"Submission already {current}.")


def approve(db: Session, submission_id: int, note: str = "") -> ModelOutput:
    """Approve a pending submission → create a ModelOutput reusing the stored blob.

    `generator_name` is the submitter's; it names a generator this approval creates and never
    renames one that already exists under the slug.

    The generator goes through `ingest.upsert_generator` with the paradigm the canonical
    classifier gives its slug, as `ingest.register_output` does, whether or not the slug is new:
    a generator with no paradigm is off the arena vote roster, so an approved output under it
    would never be served, and an existing blank row is healed here rather than left off it.
    The claim (the conditional UPDATE that decides between concurrent moderators) comes after."""
    pending = db.execute(
        select(Submission.generator_slug, Submission.generator_name).where(
            Submission.id == submission_id, Submission.status == "pending"
        )
    ).first()
    if pending is None:
        _refuse(db, submission_id)
    slug, name = pending
    known = db.execute(select(Generator.id).where(Generator.slug == slug)).first() is not None
    gen = ingest.upsert_generator(
        db,
        slug,
        name=None if known else (name or None),
        paradigm=paradigms.classify_paradigm(slug, "model", set()),
    )
    sub = _claim_pending(db, submission_id, "approved", note)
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
    sub.model_output_id = output.id
    return output


def reject(db: Session, submission_id: int, note: str = "") -> Submission:
    return _claim_pending(db, submission_id, "rejected", note)


def list_submissions(db: Session, status: str | None = None) -> list[Submission]:
    stmt = select(Submission).order_by(Submission.created.desc())
    if status:
        stmt = stmt.where(Submission.status == status)
    return list(db.execute(stmt).scalars().all())
