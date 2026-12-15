"""Multi-view contact-sheet rendering for the VLM judge.

Pure logic + an injected `capture_multi`; no browser import here (the Playwright
driver lives in scripts/judge_capture.py). Sheets cache to disk by convention
`renders/{output_id}_{condition}.png` under ASSET_DIR, and are reused only while
they are newer than the mesh they depict — see `sheet_is_current`."""

from __future__ import annotations

import io
import logging
import os
import uuid
from pathlib import Path

from PIL import Image

from . import config
from .models import ModelOutput

logger = logging.getLogger(__name__)

CONDITIONS: dict[str, dict] = {
    "single": {"azimuths": [30], "elev": 75, "cols": 1, "rows": 1},
    "multi4": {"azimuths": [0, 90, 180, 270], "elev": 70, "cols": 2, "rows": 2},
    "turntable": {
        "azimuths": [0, 45, 90, 135, 180, 225, 270, 315],
        "elev": 70,
        "cols": 4,
        "rows": 2,
    },
}


def contact_sheet_path(output_id: int, condition: str) -> str:
    return f"renders/{output_id}_{condition}.png"


def sheet_is_current(sheet_abs: Path, glb_abs: Path) -> bool:
    """Is a cached contact sheet still a picture of the mesh it was rendered from?

    A contact sheet is a derived artifact, so the make rule applies: it is reusable only
    while it is newer than its source. The cache used to ask only whether a file existed
    at `renders/{output_id}_{condition}.png`, which made every sheet look permanently
    fresh. Meshes are rewritten in place — the default-cube fix, the ground-plane strip —
    and each rewrite silently left the judge scoring an object that no longer existed. On
    2026-08-10 that accounted for 18 wrong completeness verdicts across 42 stale sheets,
    with the `agentic` paradigm still being judged on damage repaired weeks earlier.

    A missing or unreadable source means freshness cannot be established at all, so the
    cached sheet is not trusted: re-rendering surfaces the real problem through the normal
    capture-failure path instead of blessing an image nothing can vouch for.
    """
    try:
        sheet = sheet_abs.stat()
    except OSError:
        return False
    if sheet.st_size == 0:
        return False
    try:
        source = glb_abs.stat()
    except OSError:
        return False
    return sheet.st_mtime_ns >= source.st_mtime_ns


def _source_mtime_ns(glb_abs: Path) -> int | None:
    """The mesh's mtime as observed *before* capture, or None if it cannot be read."""
    try:
        return glb_abs.stat().st_mtime_ns
    except OSError:
        return None


def _write_sheet(sheet_abs: Path, png: bytes, source_ns: int | None) -> None:
    """Publish a sheet at its cached path whole or not at all, stamped with its source.

    Write-then-rename: the bytes go to a sibling temporary file and are moved into place
    with one `os.replace`, so a write that dies part-way (disk full, the batch killed by
    score_semantic's timeout) never leaves a truncated PNG at the cached path — which
    `sheet_is_current` would then bless forever, being non-empty and newer than the mesh —
    and a concurrent reader sees the old file or the new one, never half of either.

    The sheet's mtime is set to the mesh's mtime as it was *before* capture. Stamping it
    with the write time instead (or only nudging it forward when it was older) let a mesh
    rewritten while the browser was capturing it look older than a sheet that shows its
    previous contents. With the pre-capture stamp, any rewrite after capture began is newer
    than the sheet and is re-rendered next run; and a mesh whose mtime is in the future
    (clock skew, a restored file) is still caught up to by construction.
    """
    tmp = sheet_abs.with_name(f".{sheet_abs.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "xb") as f:
            f.write(png)
        if source_ns is not None:
            os.utime(tmp, ns=(source_ns, source_ns))
        os.replace(tmp, sheet_abs)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _discard_rejected(sheet_abs: Path, oid, condition: str) -> None:
    """Remove a cached sheet `sheet_is_current` rejected, after its re-render failed.

    Every caller decides whether a render worked by whether a non-empty sheet exists at
    the cached path afterwards. Leaving the rejected sheet there handed those callers the
    picture of a mesh that no longer exists, as a success.
    """
    try:
        sheet_abs.unlink(missing_ok=True)
    except OSError as exc:
        logger.error(
            "could not remove stale contact sheet %s for output %s (%s): %s",
            sheet_abs,
            oid,
            condition,
            exc,
        )


def tile_contact_sheet(pngs: list[bytes], cols: int, rows: int) -> bytes:
    """Composite PNG bytes row-major into a single PNG.

    The tiles must fill the `cols` x `rows` grid exactly and share one size; anything else
    raises `ValueError` rather than producing a sheet with views silently dropped (extra
    tiles land off the canvas), left grey (missing tiles) or cropped (mixed sizes)."""
    if cols < 1 or rows < 1:
        raise ValueError(f"contact-sheet grid must be at least 1x1, got {cols}x{rows}")
    if not pngs:
        raise ValueError("no tiles to composite")
    if len(pngs) != cols * rows:
        raise ValueError(f"{len(pngs)} tiles do not fill a {cols}x{rows} contact-sheet grid")
    tiles = [Image.open(io.BytesIO(p)).convert("RGB") for p in pngs]
    tw, th = tiles[0].size
    for i, tile in enumerate(tiles):
        if tile.size != (tw, th):
            raise ValueError(
                f"tile {i} size {tile.size[0]}x{tile.size[1]} != tile 0 size {tw}x{th}"
            )
    sheet = Image.new("RGB", (cols * tw, rows * th), (111, 118, 124))  # match render gray
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(tile, (c * tw, r * th))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()


def render_contact_sheets(db, output_ids: list[int], condition: str, *, capture_multi) -> dict:
    """Render+tile a contact sheet per output for `condition`. Idempotent: skips outputs
    whose cached sheet is still current with its mesh (`sheet_is_current`), and re-renders
    the rest. `capture_multi(glb_abs, azimuths, elev) -> list[bytes]` (one PNG per azimuth)
    is injected (Playwright in prod, stub in tests)."""
    spec = CONDITIONS[condition]
    renders_dir = Path(config.ASSET_DIR) / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    rendered = 0
    failures: list[dict] = []  # {oid, error} per output that failed — surfaced, not swallowed
    for oid in output_ids:
        abs_path = Path(config.ASSET_DIR) / contact_sheet_path(oid, condition)
        rejected = False  # set once a cached sheet here is known not to depict the mesh
        try:
            # The mesh is looked up before the skip decision, not after: without it there
            # is nothing to judge the cached sheet's freshness against.
            out = db.get(ModelOutput, oid)
            if out is None:
                raise LookupError(f"ModelOutput {oid} not found")
            glb_abs = Path(config.ASSET_DIR) / out.asset_path
            if sheet_is_current(abs_path, glb_abs):
                continue
            rejected = True
            source_ns = _source_mtime_ns(glb_abs)  # before capture: what the sheet will show
            tiles = capture_multi(str(glb_abs), spec["azimuths"], spec["elev"])
            sheet = tile_contact_sheet(tiles, spec["cols"], spec["rows"])
            _write_sheet(abs_path, sheet, source_ns)
            rendered += 1
        except Exception as exc:  # noqa: BLE001 — best-effort batch: log + record, don't abort
            logger.warning(
                "contact-sheet render failed for output %s (%s): %s",
                oid,
                condition,
                exc,
                exc_info=True,
            )
            failures.append({"oid": oid, "error": f"{type(exc).__name__}: {exc}"})
            if rejected:
                _discard_rejected(abs_path, oid, condition)
    return {"rendered": rendered, "errors": len(failures), "failures": failures}
