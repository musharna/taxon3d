"""Warnings hygiene: the public paths run with every warning an error.

The suite runs with Python's default filters, under which a DeprecationWarning, a RuntimeWarning
or a ResourceWarning is a line in pytest's summary that nothing reads and no check fails on. A
full run on 2026-12-15 printed 105 of them. Each test here runs one public entry point with
`warnings.simplefilter("error")` and pins its whole result, so a warning the code starts to
trigger turns into a failure, and the result is checked too, so the run is not empty.

What is checked, by warning class:

- ResourceWarning, sqlite. From Python 3.13, a `sqlite3.Connection` that is garbage collected
  while still open emits `ResourceWarning: unclosed database`. The test cannot wait for the
  collector: that depends on reference cycles and on the Python version (3.12, which CI runs,
  emits nothing). So `_SqliteLedger` records every connection a call opens, through
  `sqlite3.connect` and through SQLAlchemy's pysqlite dialect, which calls the same function,
  and asks each one afterwards whether it is closed. A connection still open after the call
  returns is the one that warns when it is collected.
- ResourceWarning, files. Recorded, not raised: it is emitted from `__del__`, where an error
  cannot propagate.
- DeprecationWarning / FutureWarning / RuntimeWarning. Raised: the call fails with it.

Subprocess, Blender, the GPU and the network are never reached: the Blender runner is executed
in-process against a stub `bpy` module, and no test here calls a provider or an HTTP endpoint
outside the app.

A test marked `xfail(strict=True)` reproduces a bug that is still in the code. Strict means it
fails the suite the day it starts passing, so whoever fixes the bug also removes the mark.
"""

from __future__ import annotations

import gc
import hashlib
import json
import sqlite3
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import tifffile
import trimesh
from fastapi.testclient import TestClient

from app import commission, hero_points, reorient, structural
from app.storage import LocalStorageBackend
from app.volume_convert import volume_to_glb
from scripts import harvest_live_votes as harvest
from scripts import import_public, promote_generators, rederive_completeness
from scripts import tag_cohorts_from_study

# --- helpers ---------------------------------------------------------------------------------


class _SqliteLedger:
    """Every sqlite3 connection opened while the ledger is installed, held so it can be asked
    whether it was closed. Holding them keeps the collector away, which is the point: the
    question is whether the CODE closed them, not whether the collector happened to run."""

    def __init__(self) -> None:
        self.connections: list[sqlite3.Connection] = []

    def open_after_call(self) -> int:
        return sum(1 for con in self.connections if not _is_closed(con))


def _is_closed(con: sqlite3.Connection) -> bool:
    try:
        con.total_changes  # noqa: B018 - any attribute access raises on a closed connection
    except sqlite3.ProgrammingError:
        return True
    return False


@pytest.fixture
def ledger(monkeypatch):
    """Install the ledger on both names sqlite3's connect is reached by. The scripts call
    `sqlite3.connect`; SQLAlchemy's pysqlite dialect calls `sqlite3.dbapi2.connect`. Both are
    looked up at call time, so patching the module attribute reaches each."""
    book = _SqliteLedger()
    real = sqlite3.dbapi2.connect

    def connect(*args, **kwargs):
        con = real(*args, **kwargs)
        book.connections.append(con)
        return con

    monkeypatch.setattr(sqlite3, "connect", connect)
    monkeypatch.setattr(sqlite3.dbapi2, "connect", connect)
    return book


def _strict(fn):
    """Call fn with every warning an error. Returns ("returned", value) or ("raised", type name,
    message) so the caller can pin either outcome exactly."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            return ("returned", fn())
        except Exception as exc:  # noqa: BLE001 - the outcome is the assertion
            return ("raised", type(exc).__name__, str(exc))


def _raw_sqlite(path, script: str = "") -> None:
    """Make a DB without going through the ledger, so setup is not counted as the call's."""
    con = sqlite3.dbapi2.Connection(str(path))
    try:
        con.executescript(script)
        con.commit()
    finally:
        con.close()


_HARVEST_SCHEMA = """
create table comparison (
    id integer primary key, task_id integer, output_a_id integer, output_b_id integer,
    criterion_id integer, session_id text, is_gold integer default 0
);
create table vote (
    id integer primary key, comparison_id integer references comparison(id),
    winner text, session_id text
);
create table voter_session (
    session_id text primary key, trust real, gold_seen integer, gold_passed integer,
    n_votes integer, cohort text
);
insert into comparison (id, task_id, session_id) values (1, 7, 'old');
insert into vote (id, comparison_id, winner, session_id) values (1, 1, 'a', 'old');
"""

_PUBLIC_EXTRA = """
insert into comparison (id, task_id, session_id, is_gold) values (9, 7, 'live', 0);
insert into vote (id, comparison_id, winner, session_id) values (2, 9, 'b', 'live');
insert into voter_session values ('live', 0.5, 2, 1, 1, 'pilot-1');
"""


# --- the ledger itself -------------------------------------------------------------------------


def test_the_ledger_sees_a_connection_left_open_and_one_closed(ledger):
    """Control for every sqlite test below: the ledger counts what was opened, tells an open
    connection from a closed one, and sees SQLAlchemy's connections as well as the stdlib's."""
    from sqlalchemy import create_engine, text

    kept = sqlite3.connect(":memory:")
    shut = sqlite3.connect(":memory:")
    shut.close()
    eng = create_engine("sqlite://")
    with eng.connect() as c:
        assert c.execute(text("select 41 + 1")).scalar_one() == 42

    assert len(ledger.connections) == 3
    assert [_is_closed(c) for c in ledger.connections] == [False, True, False]
    eng.dispose()
    kept.close()
    assert ledger.open_after_call() == 0


# --- scripts that open sqlite: the ones that close what they open -----------------------------


def test_harvest_apply_closes_the_study_database(ledger, tmp_path):
    """apply() opens the study DB in a try/finally, so it is closed on return."""
    study = tmp_path / "study.db"
    _raw_sqlite(study, _HARVEST_SCHEMA)
    plan = {
        "votes": [{"id": 2, "comparison_id": 9, "winner": "b", "session_id": "live"}],
        "comparisons": [{"id": 9, "task_id": 7, "session_id": "live", "is_gold": 0}],
        "voter_sessions": [],
        "vote_collisions": [],
        "comparison_collisions": [],
        "columns": {
            "vote": ["id", "comparison_id", "winner", "session_id"],
            "comparison": ["id", "task_id", "session_id", "is_gold"],
            "voter_session": ["session_id", "trust", "gold_seen", "gold_passed", "n_votes"],
        },
    }

    outcome = _strict(lambda: harvest.apply(study, plan))

    assert outcome == (
        "returned",
        {"votes_total": 2, "comparisons_total": 2, "voter_sessions_total": 0},
    )
    assert len(ledger.connections) == 1
    assert ledger.open_after_call() == 0


def test_promote_closes_both_databases_when_it_refuses(ledger, tmp_path):
    """promote() closes source and target in a finally, so a refusal leaves nothing open."""
    src, dst = tmp_path / "src.db", tmp_path / "dst.db"
    for p in (src, dst):
        _raw_sqlite(p, "create table generator (id integer primary key, slug text);")

    outcome = _strict(lambda: promote_generators.promote(str(src), str(dst), ["ghost"]))

    assert outcome == ("raised", "PromoteError", "generator(s) not found in source: ['ghost']")
    assert len(ledger.connections) == 2
    assert ledger.open_after_call() == 0


def test_rederive_closes_its_database_on_a_dry_run(ledger, tmp_path):
    """Positive control for the error-path test below: same function, the path that closes."""
    db = tmp_path / "c.db"
    _raw_sqlite(
        db,
        """
        create table completeness (id integer primary key, output_id int, category text,
                                   score real, checklist_json text);
        create table model_output (id integer primary key, task_id int);
        create table trait_rubric (id integer primary key, task_id int, taxon text);
        """,
    )

    outcome = _strict(lambda: rederive_completeness._rederive(str(db), apply=False))

    assert outcome == ("returned", 0)
    assert len(ledger.connections) == 1
    assert ledger.open_after_call() == 0


def test_tag_cohorts_closes_both_databases_on_success(ledger, tmp_path):
    """Positive control for the error-path test below."""
    ddl = """
    create table voter_session (session_id text primary key, trust real, gold_seen integer,
        gold_passed integer, n_votes integer, captcha_verified boolean, created datetime,
        updated datetime, user_id integer, cohort text);
    create table vote (id integer primary key, session_id text, comparison_id integer,
        winner text, created datetime);
    """
    study, prod = tmp_path / "study.db", tmp_path / "prod.db"
    _raw_sqlite(
        study,
        ddl + "insert into voter_session values "
        "('s1', 1.0, 0, 0, 0, 0, '2026-06-01', '2026-06-01', null, 'pilot-1');",
    )
    _raw_sqlite(prod, ddl + "insert into vote (session_id, comparison_id) values ('s1', 1);")

    outcome = _strict(lambda: tag_cohorts_from_study.apply_tags(study, prod))

    assert outcome == (
        "returned",
        {"created": 1, "updated": 0, "unchanged": 0, "votes_now_tagged": 1},
    )
    assert len(ledger.connections) == 2
    assert ledger.open_after_call() == 0


# --- scripts that open sqlite: the leaks -------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="harvest_live_votes.plan never disposes the engine it opens on the public DB, so "
    "its pooled sqlite connection stays open (ResourceWarning when collected)",
)
def test_harvest_plan_closes_the_public_database(ledger, tmp_path):
    """plan() opens the study DB with sqlite3 and closes it, then opens the PUBLIC database with
    `create_engine` (scripts/harvest_live_votes.py:103) and never calls `dispose()`. The engine's
    pool keeps the connection it checked in, open, until the collector finds the engine; on
    Python 3.13 that is an `unclosed database` ResourceWarning on every harvest. Production's
    public DB is a SQLite file, so this is the path a real harvest takes."""
    study, public = tmp_path / "study.db", tmp_path / "public.db"
    _raw_sqlite(study, _HARVEST_SCHEMA)
    _raw_sqlite(public, _HARVEST_SCHEMA + _PUBLIC_EXTRA)

    outcome = _strict(lambda: harvest.plan(study, f"sqlite:///{public}"))

    # Positive control: the plan is the one the public DB holds (one live vote, its comparison
    # and its session), read with every warning an error.
    assert outcome[0] == "returned"
    p = outcome[1]
    assert {k: p[k] for k in p if k != "columns"} == {
        "study_max_vote_id": 1,
        "votes": [{"id": 2, "comparison_id": 9, "winner": "b", "session_id": "live"}],
        "comparisons": [
            {
                "id": 9,
                "task_id": 7,
                "output_a_id": None,
                "output_b_id": None,
                "criterion_id": None,
                "session_id": "live",
                "is_gold": 0,
            }
        ],
        "voter_sessions": [
            {
                "session_id": "live",
                "trust": 0.5,
                "gold_seen": 2,
                "gold_passed": 1,
                "n_votes": 1,
                "cohort": "pilot-1",
            }
        ],
        "vote_collisions": [],
        "comparison_collisions": [],
        "gold_votes": 0,
        "sessions": 1,
        "cohorts": ["pilot-1"],
    }
    # Two connections: the study (closed by plan) and the public engine's (left open).
    assert len(ledger.connections) == 2
    assert _is_closed(ledger.connections[0]) is True
    assert ledger.open_after_call() == 0


def _empty_bundle(root: Path) -> Path:
    b = root / "bundle"
    b.mkdir()
    rows = b"{}"
    (b / "rows.json").write_bytes(rows)
    (b / "manifest.json").write_text(json.dumps({"sha256": hashlib.sha256(rows).hexdigest()}))
    return b


_EMPTY_IMPORT_COUNTS = {
    "category": 0,
    "criterion": 0,
    "generator": 0,
    "task": 0,
    "model_output": 0,
    "comparison": 0,
    "vote": 0,
    "metric": 0,
    "gold_pair": 0,
    "recon_task": 0,
    "task_difficulty": 0,
    "admissibility": 0,
    "completeness": 0,
    "uploaded": 0,
    "already_present": 0,
    "replaced": 0,
}


def test_import_bundle_assets_only_opens_no_database(ledger, tmp_path):
    """Positive control for the test below: with rows=False the import never builds an engine,
    so nothing is left open, and the counts are the asset sync's alone."""
    b = _empty_bundle(tmp_path)

    outcome = _strict(
        lambda: import_public.import_bundle(
            b,
            database_url=f"sqlite:///{tmp_path / 'public.db'}",
            storage=LocalStorageBackend(tmp_path / "store"),
            rows=False,
        )
    )

    assert outcome == ("returned", {"uploaded": 0, "already_present": 0, "replaced": 0})
    assert ledger.connections == []


@pytest.mark.xfail(
    strict=True,
    reason="import_public.import_bundle never disposes the engine it builds for the target "
    "DB, so its pooled sqlite connection stays open (ResourceWarning when collected)",
)
def test_import_bundle_closes_the_target_database(ledger, tmp_path):
    """import_bundle() builds `eng = create_engine(database_url, ...)` (scripts/import_public.py
    :186), uses it for the merge, the board caches and the sequence sync, and returns without
    `eng.dispose()`. The release import against the SQLite public DB leaves its connection to
    the collector: an `unclosed database` ResourceWarning on Python 3.13."""
    b = _empty_bundle(tmp_path)

    outcome = _strict(
        lambda: import_public.import_bundle(
            b,
            database_url=f"sqlite:///{tmp_path / 'public.db'}",
            storage=LocalStorageBackend(tmp_path / "store"),
        )
    )

    # Positive control: an empty bundle imports, every table counted at zero, with every
    # warning an error.
    assert outcome == ("returned", _EMPTY_IMPORT_COUNTS)
    assert len(ledger.connections) >= 1
    assert ledger.open_after_call() == 0


@pytest.mark.xfail(
    strict=True,
    reason="rederive_completeness._rederive leaves its sqlite connection open when a query "
    "raises (no try/finally)",
)
def test_rederive_closes_its_database_when_the_query_fails(ledger, tmp_path):
    """`_rederive` (scripts/rederive_completeness.py:32) opens the DB and closes it only at the
    two `return`s. Pointed at a DB without the `completeness` table, e.g. a wrong `--db`, its
    first query raises and the connection is left to the collector."""
    db = tmp_path / "not_a_study.db"
    _raw_sqlite(db, "create table unrelated (id integer primary key);")

    outcome = _strict(lambda: rederive_completeness._rederive(str(db), apply=False))

    # Positive control: the error the operator sees names the missing table.
    assert outcome == ("raised", "OperationalError", "no such table: completeness")
    assert len(ledger.connections) == 1
    assert ledger.open_after_call() == 0


@pytest.mark.xfail(
    strict=True,
    reason="tag_cohorts_from_study.apply_tags leaves the prod-copy sqlite connection open when "
    "a statement on it raises (no try/finally)",
)
def test_tag_cohorts_closes_the_prod_copy_when_a_statement_fails(ledger, tmp_path):
    """`apply_tags` (scripts/tag_cohorts_from_study.py:33) opens the prod copy and closes it
    only after the last statement. A copy without `voter_session` (a wrong path) raises on the
    first SELECT and the connection is never closed."""
    study, prod = tmp_path / "study.db", tmp_path / "prod.db"
    _raw_sqlite(
        study,
        "create table voter_session (session_id text primary key, cohort text);"
        "insert into voter_session values ('s1', 'pilot-1');",
    )
    _raw_sqlite(prod, "create table unrelated (id integer primary key);")

    outcome = _strict(lambda: tag_cohorts_from_study.apply_tags(study, prod))

    # Positive control: the study side was read and closed; the error names the missing table.
    assert outcome == ("raised", "OperationalError", "no such table: voter_session")
    assert len(ledger.connections) == 2
    assert _is_closed(ledger.connections[0]) is True
    assert ledger.open_after_call() == 0


# --- the Blender runner, in-process against a stub bpy -----------------------------------------


@pytest.fixture
def stub_bpy(monkeypatch, tmp_path):
    """A `bpy` that records the two operators RUNNER_SRC calls, and the env it reads."""
    calls: list[tuple[str, dict]] = []
    bpy = types.ModuleType("bpy")
    bpy.ops = types.SimpleNamespace(
        wm=types.SimpleNamespace(read_factory_settings=lambda **kw: calls.append(("reset", kw))),
        export_scene=types.SimpleNamespace(gltf=lambda **kw: calls.append(("export", kw))),
    )
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    gen = tmp_path / "gen.py"
    out = tmp_path / "out.glb"
    monkeypatch.setenv("GEN_SCRIPT", str(gen))
    monkeypatch.setenv("OUT_GLB", str(out))
    return types.SimpleNamespace(calls=calls, gen=gen, out=out)


def _run_runner() -> tuple[int | None, list[tuple[str, str]]]:
    """Execute RUNNER_SRC as Blender would (as __main__), with DeprecationWarning, FutureWarning
    and RuntimeWarning errors and ResourceWarning recorded. Returns (exit code, warnings)."""
    gc.collect()  # garbage from earlier tests is not this run's
    code = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        warnings.simplefilter("always", ResourceWarning)
        try:
            exec(compile(commission.RUNNER_SRC, "runner.py", "exec"), {"__name__": "__main__"})
        except SystemExit as e:
            code = e.code
        gc.collect()
    return code, [(w.category.__name__, str(w.message)) for w in caught]


def test_runner_reports_a_model_error_with_exit_3(stub_bpy, capsys):
    """Positive control for the runner harness: a script that raises exits 3 with the marker,
    and the export is never reached."""
    stub_bpy.gen.write_text("raise ValueError('boom')\n")

    code, _ = _run_runner()

    assert code == commission.EXIT_MODEL_ERROR == 3
    assert stub_bpy.calls == [("reset", {"use_empty": True})]
    assert capsys.readouterr().err.endswith("ValueError: boom\n\n@@BIO3D_MODEL_ERROR@@\n")


@pytest.mark.xfail(
    strict=True,
    reason="commission.RUNNER_SRC reads the model's script with open(GEN).read() and never "
    "closes the file (ResourceWarning: unclosed file)",
)
def test_runner_closes_the_model_script_it_reads(stub_bpy):
    """RUNNER_SRC line 15 (app/commission.py:349) is `src = open(GEN).read()`. The file object
    is dropped unclosed, which CPython reports as `ResourceWarning: unclosed file` on every
    generation attempt. Blender's Python hides ResourceWarning by default, so nobody sees it;
    with warnings on it is one per attempt."""
    stub_bpy.gen.write_text("import bpy\nbuilt = 'organism'\n")

    code, caught = _run_runner()

    # Positive control: the script ran, the scene was reset first and exported once, exit 0.
    assert code == 0
    assert stub_bpy.calls == [
        ("reset", {"use_empty": True}),
        ("export", {"filepath": str(stub_bpy.out), "export_format": "GLB"}),
    ]
    assert caught == []


# --- numeric paths: degenerate input with RuntimeWarning an error ------------------------------


def test_structural_verdict_on_a_zero_extent_mesh_warns_nothing():
    """A mesh whose vertices all coincide has a zero bbox diagonal. The `if diag > 0` guard
    (app/structural.py:44) is what keeps `0 / 0` from a RuntimeWarning and a NaN ratio."""
    point = trimesh.Trimesh(
        vertices=np.zeros((10, 3)), faces=np.array([[0, 1, 2]] * 10), process=False
    )
    cube = trimesh.creation.box()

    flat = _strict(lambda: structural.evaluate_bytes(point.export(file_type="glb"), "glb"))
    ok = _strict(lambda: structural.evaluate_bytes(cube.export(file_type="glb"), "glb"))

    assert flat == (
        "returned",
        structural.Verdict(False, "degenerate_bbox", {"extent_ratio": 0.0}),
    )
    assert ok == (
        "returned",
        structural.Verdict(True, "", {"verts": 8, "faces": 12, "extent_ratio": 1 / 3**0.5}),
    )


def test_hero_cloud_of_coincident_points_warns_nothing():
    """All points at one place: zero spread for outlier removal, zero scale for normalize. The
    `or 1.0` (app/hero_points.py:179) keeps `0 / 0` out; a box's cloud is the control."""
    same = _strict(lambda: hero_points.prepare_cloud(np.full((40, 3), 2.0), None, target=3))
    single = _strict(lambda: hero_points.prepare_cloud(np.ones((1, 3)), None, target=3))
    cube = trimesh.creation.box()
    box = _strict(
        lambda: hero_points.prepare_cloud(
            np.asarray(cube.vertices), np.asarray(cube.faces), n=200, target=50
        )
    )

    assert same == ("returned", [[0.0, 0.0, 0.0]] * 3)
    assert single == ("returned", [[0.0, 0.0, 0.0]])
    assert box[0] == "returned"
    assert len(box[1]) == 50
    # Normalised: the largest half-extent is 1, so every coordinate is within [-1, 1] and at
    # least one point sits on the boundary.
    flat = np.asarray(box[1])
    assert float(np.abs(flat).max()) == 1.0


def test_needs_reorient_on_no_points_and_on_an_offset_cloud():
    """Empty input must not reach `max()` of nothing; an offset cloud is the positive case."""
    assert _strict(lambda: reorient.needs_reorient(np.empty((0, 3)))) == ("returned", False)
    offset = np.array([[10.0, 0, 0], [10.5, 0.5, 0.5]])
    assert _strict(lambda: reorient.needs_reorient(offset)) == ("returned", True)
    centred = np.array([[-1.0, -1, -1], [1.0, 1, 1]])
    assert _strict(lambda: reorient.needs_reorient(centred)) == ("returned", False)


# --- library deprecations the code triggers ----------------------------------------------------


def _lone_voxel_tiff(tmp_path) -> str:
    voxels = np.zeros((5, 5, 5), np.uint8)
    voxels[2, 2, 2] = 255
    path = tmp_path / "voxel.tif"
    tifffile.imwrite(str(path), voxels, photometric="minisblack")
    return str(path)


def _glb_counts(glb: bytes) -> tuple[int, int]:
    """(vertex count, triangle count) read from the GLB's own accessors."""
    js_len = int.from_bytes(glb[12:16], "little")
    doc = json.loads(glb[20 : 20 + js_len])
    (prim,) = doc["meshes"][0]["primitives"]
    return (
        doc["accessors"][prim["attributes"]["POSITION"]]["count"],
        doc["accessors"][prim["indices"]]["count"] // 3,
    )


_NUMPY_SHAPE_DEPRECATION = r"Setting the shape on a NumPy array has been deprecated"


def test_volume_to_glb_works_with_only_the_known_numpy_deprecation_silenced(tmp_path):
    """Positive control for the xfail below, and a fence around it: with the one NumPy shape
    deprecation ignored, every other warning is still an error and the lone voxel still becomes
    its octahedron (6 vertices, 8 triangles). A second, different warning fails here."""
    path = _lone_voxel_tiff(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=_NUMPY_SHAPE_DEPRECATION)
        glb = volume_to_glb(path)
    assert _glb_counts(glb) == (6, 8)


@pytest.mark.xfail(
    strict=True,
    reason="volume_to_glb triggers NumPy 2.5's 'Setting the shape on a NumPy array' "
    "DeprecationWarning inside scikit-image 0.26 marching_cubes; it breaks when NumPy removes it",
)
def test_volume_to_glb_triggers_no_deprecation(tmp_path):
    """app/volume_convert.py:130 calls `skimage.measure.marching_cubes`, whose Lewiner path
    assigns `ar.shape = ...` (skimage/measure/_marching_cubes_lewiner.py:213 and :237). The
    pinned NumPy (2.5.3) deprecates that assignment; the pinned scikit-image (0.26.0) still does
    it. Every volume conversion warns, and the NumPy release that removes the setter turns
    `volume_to_glb` into an AttributeError for every scan. The pins are the fix's lever."""
    path = _lone_voxel_tiff(tmp_path)

    outcome = _strict(lambda: _glb_counts(volume_to_glb(path)))

    assert outcome == ("returned", (6, 8))


# --- web routes: a warning in a request fails the request --------------------------------------


@pytest.fixture
def strict_client():
    from app.main import app

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield TestClient(app)


@pytest.mark.parametrize(
    ("path", "content_type"),
    [
        ("/healthz", "application/json"),
        ("/robots.txt", "text/plain; charset=utf-8"),
        ("/llms.txt", "text/plain; charset=utf-8"),
        ("/terms", "text/html; charset=utf-8"),
        ("/privacy", "text/html; charset=utf-8"),
        ("/methodology", "text/html; charset=utf-8"),
    ],
)
def test_static_pages_render_with_every_warning_an_error(strict_client, path, content_type):
    r = strict_client.get(path)
    assert (r.status_code, r.headers["content-type"]) == (200, content_type)


def test_a_warning_inside_a_request_does_fail_it(strict_client, monkeypatch):
    """Control for the test above: the filter reaches the thread a sync endpoint runs in, so a
    DeprecationWarning raised while rendering surfaces as the request's error."""
    from app import main

    real = main.templates.TemplateResponse

    def warning_template_response(*args, **kwargs):
        warnings.warn("planted", DeprecationWarning, stacklevel=1)
        return real(*args, **kwargs)

    monkeypatch.setattr(main.templates, "TemplateResponse", warning_template_response)
    with pytest.raises(DeprecationWarning, match=r"\Aplanted\Z"):
        strict_client.get("/terms")
