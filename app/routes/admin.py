"""Admin surface: the moderation cookie, the token dependencies, and every /admin route."""

from __future__ import annotations

import hmac
import json
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import config, ingest, service, submissions
from ..database import get_db
from ..models import Category, Criterion, Generator, ModelOutput, OutputFlag, Task
from ..models import _utcnow as _models_utcnow
from ..web_common import storage, templates

router = APIRouter()


#: Set by `POST /admin/login` in exchange for the token, so that the admin pages and the forms on
#: them never carry the secret in URLs, which land in edge/access logs, browser history and
#: Referer headers. HttpOnly; the browser sends it, scripts cannot read it.
ADMIN_COOKIE = "bio3d_admin"

#: The range an id can take: a Postgres INTEGER primary key. Outside it a path or form id reached
#: the database anyway, where SQLite's driver raises OverflowError beyond 64 bits (and Postgres a
#: DataError beyond 32): a 500, not a refusal. FastAPI now answers 422 before the handler runs.
_DB_ID_MIN, _DB_ID_MAX = -(2**31), 2**31 - 1
_PathId = Annotated[int, PathParam(ge=_DB_ID_MIN, le=_DB_ID_MAX)]


def is_admin_token(token: str | None) -> bool:
    """Does `token` equal the admin secret? Constant-time, and total over every str.

    Compared as UTF-8 bytes: `hmac.compare_digest` takes two `str` only when both are ASCII and
    raises TypeError otherwise, so a non-ASCII character in a login form, header or cookie was a
    500 instead of a refusal. surrogatepass because a str is not guaranteed to be encodable."""
    if not token:
        return False
    return hmac.compare_digest(
        token.encode("utf-8", "surrogatepass"), config.ADMIN_TOKEN.encode("utf-8", "surrogatepass")
    )


def _require_admin(token: str | None) -> None:
    if not is_admin_token(token):
        raise HTTPException(status_code=401, detail="Invalid or missing admin token")


def _admin_token_of(request: Request, token: str | None) -> str | None:
    """The token a request presents: explicit (query/form) first, else the admin cookie."""
    return token or request.cookies.get(ADMIN_COOKIE)


def require_admin_header(x_admin_token: str | None = Header(default=None)) -> None:
    """Dependency for programmatic JSON/upload endpoints (token via X-Admin-Token)."""
    _require_admin(x_admin_token)


def require_admin_cookie(request: Request) -> None:
    """Dependency for admin HTML pages: the admin cookie set by `POST /admin/login`, and nothing
    else. These GET pages render admin/moderation data (incl. submitter PII + un-vetted asset
    URLs), so they must not be world-readable even though the mutating POSTs are token-gated.

    Until 2026-09-06 these pages also took `?token=`. A secret in a URL is a secret in browser
    history, in the Referer header of every asset the page loads, and in every proxy log between
    the operator and this process; the cookie path already existed, so the query form is gone."""
    _require_admin(request.cookies.get(ADMIN_COOKIE))


_ADMIN_NEXT_ALLOWED = ("/admin", "/admin/moderation")


def _set_admin_cookie(resp: Response, request: Request) -> None:
    resp.set_cookie(
        ADMIN_COOKIE,
        config.ADMIN_TOKEN,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
        max_age=8 * 3600,
    )


@router.get("/admin/login", response_class=HTMLResponse)
def admin_login_page(request: Request, next: str = "/admin"):
    return templates.TemplateResponse(request, "admin_login.html", {"next": next})


@router.post("/admin/login")
def admin_login(request: Request, token: str = Form(...), next: str = Form("/admin")):
    """Exchange the admin token, sent once in a POST body, for the admin cookie. `next` is
    restricted to admin paths: an open redirect here would turn a phishing link into a bounce
    through a logged-in operator."""
    _require_admin(token)
    target = next if next in _ADMIN_NEXT_ALLOWED else "/admin"
    resp = RedirectResponse(target, status_code=303)
    _set_admin_cookie(resp, request)
    return resp


# ------------------------------------------------------------------------ admin


def _create_by_slug(db: Session, row: Category | Criterion | Generator) -> None:
    """Insert a slug-keyed row; a slug that already exists is a 409 naming it.

    The UNIQUE index is the check, not a SELECT before the insert: two forms posted at once would
    both pass a SELECT and the second would still die on the index. Only a slug that is there
    after the rollback is reported as a duplicate; any other integrity failure propagates."""
    model = type(row)
    db.add(row)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        if db.execute(select(model.id).where(model.slug == row.slug)).first() is None:
            raise
        raise HTTPException(
            409, f"A {model.__tablename__} with slug {row.slug!r} already exists."
        ) from None


def _require_row(db: Session, model: type, row_id: int, field: str) -> None:
    """400 naming `field` when no `model` row has id `row_id` (the FK would refuse it as a 500)."""
    if db.get(model, row_id) is None:
        raise HTTPException(400, f"Unknown {field} {row_id}.")


@router.get("/admin", response_class=HTMLResponse, dependencies=[Depends(require_admin_cookie)])
def admin_page(request: Request, db: Session = Depends(get_db)):
    ctx = {
        "categories": db.execute(select(Category)).scalars().all(),
        "criteria": db.execute(select(Criterion)).scalars().all(),
        "generators": db.execute(select(Generator)).scalars().all(),
        "tasks": db.execute(select(Task)).scalars().all(),
    }
    return templates.TemplateResponse(request, "admin.html", ctx)


@router.post("/admin/category")
def admin_create_category(
    token: str = Form(...),
    slug: str = Form(...),
    name: str = Form(...),
    description: str = Form(""),
    db: Session = Depends(get_db),
):
    _require_admin(token)
    _create_by_slug(db, Category(slug=slug, name=name, description=description))
    return RedirectResponse("/admin", status_code=303)


@router.post("/admin/criterion")
def admin_create_criterion(
    token: str = Form(...),
    slug: str = Form(...),
    name: str = Form(...),
    description: str = Form(""),
    db: Session = Depends(get_db),
):
    _require_admin(token)
    _create_by_slug(db, Criterion(slug=slug, name=name, description=description))
    return RedirectResponse("/admin", status_code=303)


@router.post("/admin/generator")
def admin_create_generator(
    token: str = Form(...),
    slug: str = Form(...),
    name: str = Form(...),
    kind: str = Form("model"),
    description: str = Form(""),
    db: Session = Depends(get_db),
):
    _require_admin(token)
    _create_by_slug(db, Generator(slug=slug, name=name, kind=kind, description=description))
    return RedirectResponse("/admin", status_code=303)


@router.post("/admin/task")
def admin_create_task(
    token: str = Form(...),
    category_id: int = Form(..., ge=_DB_ID_MIN, le=_DB_ID_MAX),
    title: str = Form(...),
    prompt: str = Form(...),
    criteria_note: str = Form(""),
    db: Session = Depends(get_db),
):
    _require_admin(token)
    _require_row(db, Category, category_id, "category_id")
    db.add(Task(category_id=category_id, title=title, prompt=prompt, criteria_note=criteria_note))
    db.commit()
    return RedirectResponse("/admin", status_code=303)


@router.post("/admin/output")
async def admin_upload_output(
    token: str = Form(...),
    task_id: int = Form(..., ge=_DB_ID_MIN, le=_DB_ID_MAX),
    generator_id: int = Form(..., ge=_DB_ID_MIN, le=_DB_ID_MAX),
    title: str = Form(""),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    _require_admin(token)
    ext = (file.filename or "asset.glb").rsplit(".", 1)[-1].lower()
    data = await file.read()
    # The same gate /ingest and /submissions run: the extension must be a format the arena
    # renders and the bytes must parse as one. Without it the filename's tail went straight
    # into the stored path and asset_format: a NUL byte 500'd in the filesystem call, a '/'
    # made a subdirectory, and any bytes at all were recorded as a renderable output.
    try:
        ingest.validate_asset(data, ext)
    except ingest.IngestError as exc:
        raise HTTPException(400, str(exc)) from exc
    _require_row(db, Task, task_id, "task_id")
    _require_row(db, Generator, generator_id, "generator_id")
    rel = str(Path("uploads") / f"{uuid.uuid4().hex}.{ext}").replace("\\", "/")
    db.add(
        ModelOutput(
            task_id=task_id,
            generator_id=generator_id,
            title=title,
            asset_path=rel,
            asset_format=ext,
            meta_json=json.dumps({"uploaded": True, "filename": file.filename}),
        )
    )
    # Insert before writing the blob: a row the database refuses must not leave a file under
    # uploads/ that nothing points at. (A failure between save and commit still can; storage
    # has no delete to undo it with.)
    db.flush()
    storage.save(rel, data)
    db.commit()
    return RedirectResponse("/admin", status_code=303)


@router.post("/admin/recompute")
def admin_recompute(token: str = Form(...), db: Session = Depends(get_db)):
    _require_admin(token)
    detail = service.recompute_all(db)
    return JSONResponse({"status": "recomputed", "detail": detail})


@router.post("/admin/recompute_judge")
def admin_recompute_judge(
    token: str = Form(...), view_condition: str = Form("multi4"), db: Session = Depends(get_db)
):
    _require_admin(token)
    detail = service.recompute_judge_all(db, view_condition=view_condition)
    return JSONResponse({"status": "recomputed", "detail": detail})


@router.post("/admin/rescore")
def admin_rescore(token: str = Form(...), db: Session = Depends(get_db)):
    _require_admin(token)
    from .. import recon_service, structure_service

    detail = recon_service.rescore_all(db)
    # Second Mode-B axis: organ-structure fidelity for structure-known (procedural) outputs.
    organ_detail = structure_service.rescore_all(db)
    return JSONResponse({"status": "rescored", "detail": detail, "organ": organ_detail})


@router.get(
    "/admin/moderation",
    response_class=HTMLResponse,
    dependencies=[Depends(require_admin_cookie)],
)
def moderation_page(request: Request, db: Session = Depends(get_db)):
    pending = submissions.list_submissions(db, status="pending")
    rows = []
    for s in pending:
        task = db.get(Task, s.task_id)
        rows.append(
            {
                "id": s.id,
                "task": task.title if task else f"#{s.task_id}",
                "generator_slug": s.generator_slug,
                "generator_name": s.generator_name,
                "title": s.title,
                "submitter": s.submitter,
                "asset_url": storage.url_for(s.asset_path),
                "format": s.asset_format,
            }
        )

    from .. import flags as _flags

    flagged_outputs = (
        db.query(ModelOutput)
        .join(OutputFlag, OutputFlag.output_id == ModelOutput.id)
        .distinct()
        .all()
    )
    flagged = []
    for o in flagged_outputs:
        flagged.append(
            {
                "id": o.id,
                "asset_url": storage.url_for(o.asset_path),
                "task": o.task.title if o.task else f"#{o.task_id}",
                "flags": _flags.distinct_flag_count(db, o.id),
                "hidden": o.hidden_at is not None,
            }
        )
    resp = templates.TemplateResponse(
        request, "moderation.html", {"pending": rows, "flagged": flagged}
    )
    return resp


@router.post("/admin/submissions/{submission_id}/approve")
def admin_approve(
    submission_id: _PathId,
    request: Request,
    token: str = Form(default=""),
    note: str = Form(default=""),
    db: Session = Depends(get_db),
):
    _require_admin(_admin_token_of(request, token))
    try:
        submissions.approve(db, submission_id, note)
    except submissions.UnknownSubmission as exc:
        raise HTTPException(404, f"Unknown submission {submission_id}.") from exc
    except ingest.IngestError as exc:
        raise HTTPException(400, str(exc)) from exc
    db.commit()
    return RedirectResponse("/admin/moderation", status_code=303)


@router.post("/admin/submissions/{submission_id}/reject")
def admin_reject(
    submission_id: _PathId,
    request: Request,
    token: str = Form(default=""),
    note: str = Form(default=""),
    db: Session = Depends(get_db),
):
    _require_admin(_admin_token_of(request, token))
    try:
        submissions.reject(db, submission_id, note)
    except submissions.UnknownSubmission as exc:
        raise HTTPException(404, f"Unknown submission {submission_id}.") from exc
    except ingest.IngestError as exc:
        raise HTTPException(400, str(exc)) from exc
    db.commit()
    return RedirectResponse("/admin/moderation", status_code=303)


@router.post("/admin/outputs/{output_id}/hide")
def admin_hide_output(
    output_id: _PathId,
    request: Request,
    token: str = Form(default=""),
    db: Session = Depends(get_db),
):
    _require_admin(_admin_token_of(request, token))
    out = db.get(ModelOutput, output_id)
    if out is None:
        raise HTTPException(404, "Unknown output")
    if out.hidden_at is None:
        out.hidden_at = _models_utcnow()
    db.commit()
    return RedirectResponse("/admin/moderation", status_code=303)


@router.post("/admin/outputs/{output_id}/restore")
def admin_restore_output(
    output_id: _PathId,
    request: Request,
    token: str = Form(default=""),
    db: Session = Depends(get_db),
):
    _require_admin(_admin_token_of(request, token))
    out = db.get(ModelOutput, output_id)
    if out is None:
        raise HTTPException(404, "Unknown output")
    out.hidden_at = None
    db.commit()
    return RedirectResponse("/admin/moderation", status_code=303)
