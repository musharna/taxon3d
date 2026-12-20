"""scripts/flag_untextured.py on a meta_json that is valid JSON but not an object.

No storage, GPU or network: the GLB is built in memory and get_storage is a stand-in."""

from __future__ import annotations

import json
import struct
from types import SimpleNamespace as NS

import pytest

from app.models import ModelOutput
from scripts import flag_untextured as fu
from tests._service_db import cat, close_db, gen, new_db, out, task


def _grey_glb() -> bytes:
    """A geometry-only binary glTF: one primitive with POSITION and nothing else."""
    raw = json.dumps({"meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}).encode()
    raw += b" " * (-len(raw) % 4)
    chunk = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    return b"glTF" + struct.pack("<II", 2, 12 + len(chunk)) + chunk


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_a_null_meta_is_reported_and_the_batch_goes_on(db, monkeypatch, capsys):
    """json.loads("null") is None, and `None.get` used to end the whole run at that row."""
    t, g = task(db, cat(db, "plants")), gen(db, "g")
    null = out(db, t, g, meta_json="null")
    listed = out(db, t, g, meta_json='["sha256"]')
    clean = out(db, t, g, meta_json='{"sha256": "abc"}')
    db.commit()
    monkeypatch.setattr(fu, "SessionLocal", lambda: db)
    monkeypatch.setattr(fu, "get_storage", lambda: NS(read=lambda p: _grey_glb()))
    monkeypatch.setattr(db, "close", lambda: None)
    monkeypatch.setattr("sys.argv", ["flag_untextured.py"])
    assert fu.main() == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == "done: flagged 1, cleared 0, errors 2"
    assert f"  error id={null.id} {null.asset_path}: meta_json is not a JSON object" in lines
    db.expire_all()
    assert db.get(ModelOutput, null.id).meta_json == "null"
    assert db.get(ModelOutput, listed.id).meta_json == '["sha256"]'
    # positive control: a readable row behind them is still flagged, provenance kept
    assert json.loads(db.get(ModelOutput, clean.id).meta_json) == {
        "sha256": "abc",
        "untextured": True,
    }
