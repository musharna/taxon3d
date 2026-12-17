# tests/test_scope_judge_sheet.py
"""scope_judge's production sheet provider (`_real_sheet_b64_factory`) and how run_batch scopes
its failure to the one output.

The provider renders through judge_render.render_contact_sheets, which records a failed
re-render in its result and leaves whatever sheet was on disk alone. The provider used to read
only the file, so an output whose mesh had changed since its sheet was drawn, and whose
re-render then failed, was classified from the old picture and the scope row stored for good
(the pass is resumable, so it is never redone). No browser here: capture_multi is a stub."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

from PIL import Image

from app import config, judge_render
from app.database import SessionLocal, init_db
from app.models import ModelScope
from scripts import scope_judge
from tests.factories import make_outputs

_OIDS: list[int] = []
_ASSETS: dict[int, Path] = {}


def setup_module(_m):
    init_db()
    with SessionLocal() as db:
        outs = make_outputs(db, 2)
        _OIDS[:] = [o.id for o in outs]
        for o in outs:
            _ASSETS[o.id] = Path(config.ASSET_DIR) / o.asset_path


def _png(color=(10, 200, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


def _sheet(oid: int) -> Path:
    return Path(config.ASSET_DIR) / judge_render.contact_sheet_path(oid, scope_judge.GRID_CONDITION)


def _stale_sheet(oid: int, content: bytes = b"STALE-SHEET") -> None:
    """A cached sheet strictly older than the mesh it claims to depict."""
    glb = _ASSETS[oid]
    glb.parent.mkdir(parents=True, exist_ok=True)
    glb.write_bytes(b"glTF-new-mesh")
    sheet = _sheet(oid)
    sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.write_bytes(content)
    g = glb.stat().st_mtime_ns
    os.utime(sheet, ns=(g - 10**9, g - 10**9))
    assert not judge_render.sheet_is_current(sheet, glb)


def _clear(db):
    db.query(ModelScope).filter(ModelScope.output_id.in_(_OIDS)).delete(False)
    db.commit()


def _failing_capture(glb_abs, azimuths, elev):
    raise RuntimeError("browser crashed")


def _good_capture(glb_abs, azimuths, elev):
    return [_png() for _ in azimuths]


def test_failed_rerender_over_a_stale_sheet_raises_naming_the_failure():
    oid = _OIDS[0]
    _stale_sheet(oid)
    with SessionLocal() as db:
        sheet_b64 = scope_judge._real_sheet_b64_factory(db, _failing_capture)
        try:
            got = sheet_b64(oid)
        except RuntimeError as e:
            assert str(oid) in str(e) and "browser crashed" in str(e)
        else:
            raise AssertionError(
                f"classified a stale sheet: got {base64.b64decode(got)!r} after a failed render"
            )


def test_rerender_that_succeeds_replaces_the_stale_sheet():
    # positive control: the same stale state, but the render works → the fresh sheet is served
    oid = _OIDS[0]
    _stale_sheet(oid)
    with SessionLocal() as db:
        got = base64.b64decode(scope_judge._real_sheet_b64_factory(db, _good_capture)(oid))
    assert got != b"STALE-SHEET"
    assert got == _sheet(oid).read_bytes()
    assert Image.open(io.BytesIO(got)).size == (8, 8)  # multi4 = 2x2 tiles of 4x4


def test_current_sheet_is_served_without_a_capture():
    oid = _OIDS[0]
    _stale_sheet(oid, content=_png((1, 2, 3)))
    g = _ASSETS[oid].stat().st_mtime_ns
    os.utime(_sheet(oid), ns=(g + 10**9, g + 10**9))  # now newer than the mesh: current
    calls = []

    def capture(*a):
        calls.append(a)
        raise AssertionError("a current sheet must not be re-rendered")

    with SessionLocal() as db:
        got = base64.b64decode(scope_judge._real_sheet_b64_factory(db, capture)(oid))
    assert calls == [] and got == _png((1, 2, 3))


def test_missing_output_raises_naming_the_lookup_failure():
    missing = max(_OIDS) + 10_000
    with SessionLocal() as db:
        try:
            scope_judge._real_sheet_b64_factory(db, _good_capture)(missing)
        except RuntimeError as e:
            assert str(missing) in str(e) and "not found" in str(e)
        else:
            raise AssertionError("an output with no row produced a sheet")


def test_render_that_writes_nothing_raises(monkeypatch):
    # render_contact_sheets reports success but no file exists: still refused, not empty bytes
    oid = _OIDS[1]
    _sheet(oid).unlink(missing_ok=True)
    monkeypatch.setattr(
        judge_render,
        "render_contact_sheets",
        lambda *a, **k: {"rendered": 0, "errors": 0, "failures": []},
    )
    with SessionLocal() as db:
        try:
            scope_judge._real_sheet_b64_factory(db, _good_capture)(oid)
        except RuntimeError as e:
            assert str(oid) in str(e)
        else:
            raise AssertionError("no sheet on disk but bytes were returned")


def test_run_batch_scopes_a_failed_rerender_to_its_output():
    # one stale output whose re-render fails, one fresh output: the bad one is an error and
    # never reaches the paid classifier; the good one is still classified and stored.
    bad, good = _OIDS
    _stale_sheet(bad)
    _ASSETS[good].parent.mkdir(parents=True, exist_ok=True)
    _ASSETS[good].write_bytes(b"glTF-good")
    _sheet(good).unlink(missing_ok=True)

    def capture(glb_abs, azimuths, elev):
        if Path(glb_abs) == _ASSETS[bad]:
            raise RuntimeError("browser crashed")
        return [_png() for _ in azimuths]

    classified = []

    def classify_fn(species, prompt, b64):
        classified.append(base64.b64decode(b64))
        return {"is_plant": True, "visible_parts": ["foliage"], "rationale": "leaves"}

    with SessionLocal() as db:
        _clear(db)
        res = scope_judge.run_batch(
            db,
            classify_fn=classify_fn,
            sheet_b64=scope_judge._real_sheet_b64_factory(db, capture),
            work=[
                {"output_id": bad, "species": "Rosa", "prompt": "a rose"},
                {"output_id": good, "species": "Rosa", "prompt": "a rose"},
            ],
            judge_model="sheet-test",
        )
        rows = {
            r.output_id: r
            for r in db.query(ModelScope).filter(ModelScope.judge_model == "sheet-test")
        }
        _clear(db)
    assert res == {"written": 1, "skipped": 0, "errors": 1}
    assert b"STALE-SHEET" not in classified and len(classified) == 1
    assert set(rows) == {good} and json.loads(rows[good].parts_json) == ["foliage"]
