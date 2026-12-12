"""`commission.ingest_attempt`, which records one commissioned attempt and, for a mesh that is the
cell's first, enters it in the arena.

Its tests read a few fields of the rows it wrote, so 47 of its 142 mutants survived mutmut (#195):
what the attempt stores when the run lacks a field, its duration and stats, the default protocol
and one-shot status, the entrant's title, metadata and directory, and whether a cell counts as
covered by an entrant on another task could all change unseen. Each test here gets a private in-memory database and compares every column of
every row written, and the bytes of every file copied, with literals.

The four mutants left are equivalent: `asset_format=None` and no `asset_format` both store the
column's own default, "glb", and `run.get("stderr", None) or ""` and `run.get("stderr") or ""` give
the same text as `run.get("stderr", "") or ""`.
"""

from __future__ import annotations

import json

import pytest
import trimesh
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import commission
from app.models import Base, CommissionAttempt, Generator, ModelOutput

_BOX = trimesh.creation.box().export(file_type="glb")
_BALL = trimesh.creation.icosphere(subdivisions=1).export(file_type="glb")
_SLUG = "openrouter-vendor-model-1"


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def _attempts(db) -> list[dict]:
    return [
        {
            "id": a.id,
            "task_id": a.task_id,
            "model_id": a.model_id,
            "generator_id": a.generator_id,
            "output_id": a.output_id,
            "status": a.status,
            "error": a.error,
            "script": a.script,
            "mesh_stats": json.loads(a.mesh_stats_json),
            "duration_ms": a.duration_ms,
            "protocol": a.protocol,
            "status_oneshot": a.status_oneshot,
            "rounds": a.rounds,
        }
        for a in db.query(CommissionAttempt).order_by(CommissionAttempt.id)
    ]


def _outputs(db) -> list[dict]:
    return [
        {
            "id": o.id,
            "task_id": o.task_id,
            "generator_id": o.generator_id,
            "title": o.title,
            "asset_path": o.asset_path,
            "asset_format": o.asset_format,
            "source": o.source,
            "meta": json.loads(o.meta_json),
        }
        for o in db.query(ModelOutput).order_by(ModelOutput.id)
    ]


def _files(root) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def _glb(tmp_path, name, data) -> str:
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def test_a_valid_mesh_on_an_empty_cell_is_recorded_and_entered(db, tmp_path):
    assets = tmp_path / "deep" / "assets"  # nothing of it exists yet
    run = {
        "status": "ok",
        "stderr": "Blender quit\n",
        "duration_ms": 1234,
        "glb_path": _glb(tmp_path, "gen.glb", _BOX),
        "mesh_stats": {"meshes": 1, "vertices": 8, "faces": 12},
    }

    att = commission.ingest_attempt(
        db,
        task_id=7,
        model_id="vendor/model.1",
        run=run,
        script="import bpy",
        asset_dir=assets,
        protocol="lift",
        status_oneshot="script_error",
        rounds=2,
    )

    assert _attempts(db) == [
        {
            "id": 1,
            "task_id": 7,
            "model_id": "vendor/model.1",
            "generator_id": 1,
            "output_id": 1,
            "status": "ok",
            "error": "Blender quit\n",
            "script": "import bpy",
            "mesh_stats": {"meshes": 1, "vertices": 8, "faces": 12},
            "duration_ms": 1234,
            "protocol": "lift",
            "status_oneshot": "script_error",
            "rounds": 2,
        }
    ]
    assert att.id == 1
    assert _outputs(db) == [
        {
            "id": 1,
            "task_id": 7,
            "generator_id": 1,
            "title": "vendor/model.1",
            "asset_path": f"commissioned/{_SLUG}_7.glb",
            "asset_format": "glb",
            "source": "commissioned",
            "meta": {
                "model_id": "vendor/model.1",
                "mesh_stats": {"meshes": 1, "vertices": 8, "faces": 12},
            },
        }
    ]
    assert _files(assets) == {f"commissioned/{_SLUG}_7.glb": _BOX}
    assert [(g.slug, g.paradigm) for g in db.query(Generator)] == [(_SLUG, "procedural_llm")]


def test_the_defaults_are_the_repair_protocol_one_round_and_no_oneshot_status(db, tmp_path):
    run = {"status": "script_error", "stderr": "boom", "duration_ms": 50, "glb_path": None}

    commission.ingest_attempt(
        db, task_id=3, model_id="vendor/model.1", run=run, script="bad", asset_dir=tmp_path
    )

    assert _attempts(db) == [
        {
            "id": 1,
            "task_id": 3,
            "model_id": "vendor/model.1",
            "generator_id": 1,
            "output_id": None,
            "status": "script_error",
            "error": "boom",
            "script": "bad",
            "mesh_stats": {},
            "duration_ms": 50,
            "protocol": "repair",
            "status_oneshot": "",
            "rounds": 1,
        }
    ]
    assert _outputs(db) == [] and _files(tmp_path) == {}


def test_a_run_missing_its_fields_is_recorded_as_an_error_with_empty_values(db, tmp_path):
    commission.ingest_attempt(db, task_id=3, model_id="m", run={}, script=None, asset_dir=tmp_path)
    commission.ingest_attempt(
        db,
        task_id=4,
        model_id="m",
        run={"status": "timeout", "stderr": None, "duration_ms": 9.9},
        script="",
        asset_dir=tmp_path,
    )

    rows = _attempts(db)
    assert [
        (r["status"], r["error"], r["script"], r["mesh_stats"], r["duration_ms"]) for r in rows
    ] == [("error", "", "", {}, 0), ("timeout", "", "", {}, 9)]
    assert [r["output_id"] for r in rows] == [None, None]
    assert _outputs(db) == []


def test_an_ok_run_without_a_mesh_path_enters_nothing(db, tmp_path):
    commission.ingest_attempt(
        db,
        task_id=5,
        model_id="m",
        run={"status": "ok", "glb_path": None, "mesh_stats": {"vertices": 8}},
        script="s",
        asset_dir=tmp_path / "a",
    )
    commission.ingest_attempt(
        db,
        task_id=6,
        model_id="m",
        run={"status": "ok", "glb_path": "", "mesh_stats": {"vertices": 8}},
        script="s",
        asset_dir=tmp_path / "a",
    )

    assert [(r["status"], r["output_id"]) for r in _attempts(db)] == [("ok", None), ("ok", None)]
    assert _outputs(db) == [] and not (tmp_path / "a").exists()
    # the same cell with its mesh path is entered (re-measured under another protocol)
    run = {"status": "ok", "glb_path": _glb(tmp_path, "g.glb", _BOX)}
    commission.ingest_attempt(
        db, task_id=5, model_id="m", run=run, script="s", asset_dir=tmp_path / "a", protocol="lift"
    )
    assert [(o["task_id"], o["asset_path"]) for o in _outputs(db)] == [
        (5, "commissioned/openrouter-m_5.glb")
    ]


def test_a_failed_run_carrying_a_mesh_path_enters_nothing(db, tmp_path):
    run = {"status": "invalid_mesh", "glb_path": _glb(tmp_path, "g.glb", _BOX)}

    commission.ingest_attempt(
        db, task_id=5, model_id="m", run=run, script="s", asset_dir=tmp_path / "a"
    )

    assert [r["output_id"] for r in _attempts(db)] == [None]
    assert _outputs(db) == [] and not (tmp_path / "a").exists()
    # the same mesh from a run that ended ok is entered (re-measured under another protocol)
    ok = {**run, "status": "ok"}
    commission.ingest_attempt(
        db, task_id=5, model_id="m", run=ok, script="s", asset_dir=tmp_path / "a", protocol="lift"
    )
    assert [o["asset_path"] for o in _outputs(db)] == ["commissioned/openrouter-m_5.glb"]


def test_a_cell_that_already_has_an_entrant_keeps_it_and_its_mesh(db, tmp_path):
    assets = tmp_path / "assets"
    first = {"status": "ok", "glb_path": _glb(tmp_path, "1.glb", _BOX), "mesh_stats": {"v": 8}}
    second = {"status": "ok", "glb_path": _glb(tmp_path, "2.glb", _BALL), "mesh_stats": {"v": 42}}

    commission.ingest_attempt(
        db,
        task_id=7,
        model_id="vendor/model.1",
        run=first,
        script="a",
        asset_dir=assets,
        protocol="legacy",
    )
    commission.ingest_attempt(
        db, task_id=7, model_id="vendor/model.1", run=second, script="b", asset_dir=assets
    )

    assert [(r["protocol"], r["output_id"], r["mesh_stats"]) for r in _attempts(db)] == [
        ("legacy", 1, {"v": 8}),
        ("repair", None, {"v": 42}),
    ]
    assert [o["id"] for o in _outputs(db)] == [1]
    assert _files(assets) == {f"commissioned/{_SLUG}_7.glb": _BOX}


def test_another_models_entrant_or_another_task_does_not_cover_the_cell(db, tmp_path):
    assets = tmp_path / "assets"
    ok = {"status": "ok", "glb_path": _glb(tmp_path, "1.glb", _BOX)}

    commission.ingest_attempt(
        db, task_id=7, model_id="other/m", run=ok, script="", asset_dir=assets
    )
    commission.ingest_attempt(
        db, task_id=8, model_id="vendor/model.1", run=ok, script="", asset_dir=assets
    )
    commission.ingest_attempt(
        db, task_id=7, model_id="vendor/model.1", run=ok, script="", asset_dir=assets
    )

    assert [(o["task_id"], o["generator_id"], o["asset_path"]) for o in _outputs(db)] == [
        (7, 1, "commissioned/openrouter-other-m_7.glb"),
        (8, 2, f"commissioned/{_SLUG}_8.glb"),
        (7, 2, f"commissioned/{_SLUG}_7.glb"),
    ]
    assert [o["meta"] for o in _outputs(db)] == [
        {"model_id": "other/m", "mesh_stats": {}},
        {"model_id": "vendor/model.1", "mesh_stats": {}},
        {"model_id": "vendor/model.1", "mesh_stats": {}},
    ]
    assert [r["output_id"] for r in _attempts(db)] == [1, 2, 3]
