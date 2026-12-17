"""scripts/archive/rerun_cube_only_agentic.py: detect, clear and regenerate cube-only agentic GLBs.

Nothing here reaches Blender, a GPU or OpenRouter: `preflight_sandbox`, `run_bpy`,
`openrouter_complete`, `vision_complete` and `render_glb_png` are replaced in every test that
drives `main(["--apply"])`. The suite shares one SQLite DB per process (conftest.py), so every
test builds its own task/generator rows and asserts only on those.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import trimesh
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import text
from sqlalchemy.engine import make_url

from app import agentic, commission, config
from app.database import SessionLocal, init_db
from app.models import Admissibility, Category, Generator, Metric, ModelOutput, Task, TraitRubric
from scripts.archive import rerun_cube_only_agentic as mod

TAXON = "Zea mays"


def setup_module(_m):
    init_db()


# ---------------------------------------------------------------- GLB builders


def _cube_only_glb(path: Path) -> Path:
    s = trimesh.Scene()
    s.add_geometry(trimesh.creation.box(extents=(2, 2, 2)), geom_name="Cube")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(s.export(file_type="glb"))
    return path


def _organism_glb(path: Path, *, with_cube: bool = False) -> Path:
    s = trimesh.Scene()
    s.add_geometry(trimesh.creation.cylinder(radius=0.1, height=3), geom_name="Stem")
    if with_cube:
        s.add_geometry(trimesh.creation.box(extents=(2, 2, 2)), geom_name="Cube")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(s.export(file_type="glb"))
    return path


# ---------------------------------------------------------------- DB builders


def _make_target(db, asset_dir: Path, *, taxon: str | None = TAXON, glb: str = "cube"):
    """One agentic output row + its GLB on disk. Returns (model_id, task_id, filename, out_id)."""
    model_id = f"x/m-{uuid.uuid4().hex[:8]}"
    cat = db.query(Category).filter_by(slug="plants").first()
    if cat is None:
        cat = Category(slug="plants", name="P")
        db.add(cat)
        db.flush()
    task = Task(category_id=cat.id, title=f"t {model_id}", prompt="p")
    db.add(task)
    db.flush()
    if taxon is not None:
        db.add(TraitRubric(taxon=taxon, task_id=task.id))
    gen = agentic.get_or_create_agentic_generator(db, model_id)
    filename = f"{gen.slug}_{task.id}.glb"
    out = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"agentic/{filename}")
    db.add(out)
    db.flush()
    db.add(Admissibility(output_id=out.id, predicate="valid_mesh"))
    db.commit()
    p = asset_dir / "agentic" / filename
    if glb == "cube":
        _cube_only_glb(p)
    elif glb == "organism":
        _organism_glb(p)
    elif glb == "garbage":
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"not a glb at all")
    return model_id, task.id, filename, out.id


def _rows(db, filename: str) -> int:
    db.expire_all()
    return db.query(ModelOutput).filter_by(asset_path=f"agentic/{filename}").count()


# ---------------------------------------------------------------- main() harness


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Point main() at an isolated data dir and replace every external call."""
    data = tmp_path / "data"
    assets = data / "assets"
    (assets / "agentic").mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "ASSET_DIR", assets)
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    calls = {"preflight": 0, "snapshot": [], "generate": [], "order": []}

    def preflight(*a, **k):
        calls["preflight"] += 1
        calls["order"].append("preflight")

    def snapshot(db_path):
        calls["snapshot"].append(db_path)
        calls["order"].append("snapshot")
        return Path(db_path).with_name("snap")

    monkeypatch.setattr(commission, "preflight_sandbox", preflight)
    monkeypatch.setattr(mod, "snapshot_db", snapshot)

    # A run that "builds" a real organism: the real agentic_generate with fake model/runner.
    monkeypatch.setattr(commission, "openrouter_complete", lambda *a, **k: "```python\nx\n```")
    monkeypatch.setattr(agentic, "vision_complete", lambda *a, **k: "```python\nx\n```")
    monkeypatch.setattr(agentic, "render_glb_png", lambda glb: b"png")

    def run_bpy(script, out_glb):
        _organism_glb(Path(out_glb))
        return {"status": "ok", "glb_path": out_glb, "mesh_stats": {"vertices": 8}}

    monkeypatch.setattr(commission, "run_bpy", run_bpy)

    real_generate = agentic.agentic_generate

    def generate(db, **kw):
        calls["generate"].append(kw)
        calls["order"].append("generate")
        return real_generate(db, **kw)

    monkeypatch.setattr(agentic, "agentic_generate", generate)
    db = SessionLocal()
    try:
        yield {"assets": assets, "data": data, "calls": calls, "db": db, "mp": monkeypatch}
    finally:
        db.close()


def _manifest(data: Path) -> Path:
    return data / "_backups" / "cube_only_rerun" / "targets.json"


# ---------------------------------------------------------------- positive controls


def test_dry_run_lists_targets_and_touches_nothing(env, capsys):
    db, assets = env["db"], env["assets"]
    _, _, cube_name, _ = _make_target(db, assets)
    _, _, good_name, _ = _make_target(db, assets, glb="organism")
    assert mod.main([]) == 0
    out = capsys.readouterr().out
    assert f"PENDING {cube_name}" in out and good_name not in out
    assert "DRY RUN" in out
    assert _rows(db, cube_name) == 1 and (assets / "agentic" / cube_name).exists()
    assert env["calls"]["generate"] == [] and env["calls"]["snapshot"] == []


def test_apply_replaces_a_cube_only_output_with_the_regenerated_organism(env, capsys):
    db, assets = env["db"], env["assets"]
    model_id, task_id, name, old_id = _make_target(db, assets)
    assert mod.main(["--apply", "--iters", "1"]) == 0
    db.expire_all()
    new = db.query(ModelOutput).filter_by(asset_path=f"agentic/{name}").one()
    assert new.source == f"agentic:{model_id}"  # the regenerated row, not the old one
    assert db.query(Admissibility).filter_by(output_id=old_id).count() == 0
    assert not mod.is_cube_only(assets / "agentic" / name)
    backup = env["data"] / "_backups" / "cube_only_rerun" / name
    assert backup.exists() and mod.is_cube_only(backup)
    (kw,) = env["calls"]["generate"]
    assert (kw["model_id"], kw["task_id"], kw["species"]) == (model_id, task_id, TAXON)
    assert "regenerated real organism   : 1/1" in capsys.readouterr().out


def test_resume_skips_a_target_already_regenerated(env):
    db, assets = env["db"], env["assets"]
    _, _, name, _ = _make_target(db, assets)
    assert mod.main(["--apply", "--iters", "1"]) == 0
    before = (assets / "agentic" / name).read_bytes()
    env["calls"]["generate"].clear()
    assert mod.main(["--apply"]) == 0
    assert env["calls"]["generate"] == []
    assert (assets / "agentic" / name).read_bytes() == before
    assert _rows(db, name) == 1


def test_resume_after_the_delete_reads_targets_from_the_manifest(env):
    """The cube GLB was moved away and the row deleted before the crash: detection alone
    cannot find it, the manifest must."""
    db, assets = env["db"], env["assets"]
    _, _, name, _ = _make_target(db, assets)
    assert mod.main([]) == 0  # manifest written
    (assets / "agentic" / name).unlink()
    db.execute(
        text(
            "DELETE FROM admissibility WHERE output_id IN "
            "(SELECT id FROM model_output WHERE asset_path = :ap)"
        ),
        {"ap": f"agentic/{name}"},
    )
    db.execute(text("DELETE FROM model_output WHERE asset_path = :ap"), {"ap": f"agentic/{name}"})
    db.commit()
    assert mod.main(["--apply", "--iters", "1"]) == 0
    assert len(env["calls"]["generate"]) == 1 and _rows(db, name) == 1


def test_apply_without_a_key_refuses_before_touching_anything(env):
    db, assets = env["db"], env["assets"]
    _, _, name, _ = _make_target(db, assets)
    env["mp"].delenv("OPENROUTER_API_KEY")
    assert mod.main(["--apply"]) == 1
    assert _rows(db, name) == 1 and (assets / "agentic" / name).exists()


def test_apply_with_nothing_pending_returns_zero(env, capsys):
    _make_target(env["db"], env["assets"], glb="organism")
    assert mod.main(["--apply"]) == 0
    assert "nothing pending" in capsys.readouterr().out


def test_orphan_cube_glb_is_warned_and_not_a_target(env, capsys):
    _cube_only_glb(env["assets"] / "agentic" / "orphan.glb")
    assert mod.main([]) == 0
    assert "orphan.glb has no DB row" in capsys.readouterr().out
    assert json.loads(_manifest(env["data"]).read_text()) == []


def test_resolve_target_strips_the_agentic_suffix(env):
    db = env["db"]
    model_id, task_id, name, _ = _make_target(db, env["assets"])
    assert mod.resolve_target(db, name) == {
        "filename": name,
        "model_id": model_id,
        "task_id": task_id,
        "taxon": TAXON,
    }
    assert mod.resolve_target(db, "no-such.glb") is None


def test_is_cube_only_classifies_the_three_populations(tmp_path):
    assert mod.is_cube_only(_cube_only_glb(tmp_path / "a.glb"))
    assert not mod.is_cube_only(_organism_glb(tmp_path / "b.glb"))
    assert not mod.is_cube_only(_organism_glb(tmp_path / "c.glb", with_cube=True))


def test_snapshot_db_copies_a_real_database(tmp_path):
    src = tmp_path / "a.db"
    with sqlite3.connect(src) as c:
        c.execute("CREATE TABLE t (x)")
        c.execute("INSERT INTO t VALUES (7)")
    c.close()
    dst = mod.snapshot_db(src)
    assert dst.name.startswith("a.db.PRE-CUBEONLY-RERUN-")
    with sqlite3.connect(dst) as c2:
        assert c2.execute("SELECT x FROM t").fetchall() == [(7,)]
    c2.close()


# ---------------------------------------------------------------- regressions


def test_one_target_whose_regeneration_raises_does_not_abort_the_others(env, capsys):
    """agentic_generate raises on a render/dispatch/sandbox failure (its docstring). The
    sibling batch (scripts/generate_agentic.py) scopes that to the pair; this one aborted
    every later target and never printed its summary."""
    db, assets = env["db"], env["assets"]
    t1 = _make_target(db, assets)
    t2 = _make_target(db, assets)
    first = sorted([t1, t2], key=lambda t: t[2])[0]
    real = agentic.agentic_generate

    def generate(db_, **kw):
        if kw["model_id"] == first[0]:
            raise RuntimeError("vision dispatch failed")
        return real(db_, **kw)

    env["mp"].setattr(agentic, "agentic_generate", generate)
    assert mod.main(["--apply", "--iters", "1"]) == 1
    out = capsys.readouterr().out
    second = t2 if first is t1 else t1
    assert _rows(db, second[2]) == 1  # the other target was still regenerated
    assert "vision dispatch failed" in out and "=== summary ===" in out


def test_output_still_referenced_is_left_whole_and_the_rest_proceed(env, capsys):
    """SQLite runs with foreign_keys=ON (app/database.py). A cube-only output that was scored
    has a child row the script does not delete, so its DELETE is refused. Before the fix that
    IntegrityError aborted the run after earlier targets' GLBs had already been moved to the
    backup dir, while their row deletes rolled back: live rows pointing at missing files."""
    db, assets = env["db"], env["assets"]
    a = _make_target(db, assets)
    b = _make_target(db, assets)
    scored, free = sorted([a, b], key=lambda t: t[2])[::-1]  # the scored one sorts LAST
    db.add(Metric(output_id=scored[3]))
    db.commit()
    rc = mod.main(["--apply", "--iters", "1"])
    assert rc == 1
    # scored target: row, admissibility and GLB all untouched, no paid regeneration
    assert _rows(db, scored[2]) == 1
    assert db.query(Admissibility).filter_by(output_id=scored[3]).count() == 1
    assert mod.is_cube_only(assets / "agentic" / scored[2])
    assert [kw["model_id"] for kw in env["calls"]["generate"]] == [free[0]]
    # free target: replaced
    assert _rows(db, free[2]) == 1 and not mod.is_cube_only(assets / "agentic" / free[2])
    assert scored[2] in capsys.readouterr().out


def test_every_row_sharing_the_asset_path_is_cleared(env):
    """asset_path is not unique. Clearing only the first matching row left a duplicate
    pointing at a GLB that had just been moved to the backup dir."""
    db, assets = env["db"], env["assets"]
    model_id, task_id, name, out_id = _make_target(db, assets)
    gen = db.query(Generator).filter_by(slug=agentic.agentic_slug(model_id)).one()
    other_task = Task(category_id=db.get(Task, task_id).category_id, title="dup", prompt="p")
    db.add(other_task)
    db.flush()
    dup = ModelOutput(task_id=other_task.id, generator_id=gen.id, asset_path=f"agentic/{name}")
    db.add(dup)
    db.commit()
    dup_id = dup.id
    assert mod.main(["--apply", "--iters", "1"]) == 0
    db.expire_all()
    rows = db.query(ModelOutput).filter_by(asset_path=f"agentic/{name}").all()
    # SQLite may reuse out_id for the regenerated row, so identify it by its source.
    assert [r.source for r in rows] == [f"agentic:{model_id}"]
    assert dup_id not in {r.id for r in rows} or db.get(ModelOutput, dup_id).task_id == task_id


def test_sandbox_preflight_runs_before_anything_is_deleted(env):
    """generate_agentic.py proves Blender runs before spending anything; here the preflight ran
    after the rows were deleted and the GLBs moved, so an unrunnable Blender cleared every
    target and regenerated none."""
    db, assets = env["db"], env["assets"]
    _, _, name, _ = _make_target(db, assets)

    def broken(*a, **k):
        raise commission.HarnessError("blender not found")

    env["mp"].setattr(commission, "preflight_sandbox", broken)
    with pytest.raises(commission.HarnessError):
        mod.main(["--apply"])
    assert _rows(db, name) == 1 and mod.is_cube_only(assets / "agentic" / name)
    assert env["calls"]["snapshot"] == []


def test_a_target_with_no_taxon_is_not_deleted_or_sent_to_a_model(env, capsys):
    """No trait_rubric row -> taxon None. The row was deleted, then a paid generation ran
    with species=None (the prompt asks for a 'None')."""
    db, assets = env["db"], env["assets"]
    _, _, name, _ = _make_target(db, assets, taxon=None)
    ok = _make_target(db, assets)
    assert mod.main(["--apply", "--iters", "1"]) == 1
    assert all(kw["species"] for kw in env["calls"]["generate"])
    assert [kw["model_id"] for kw in env["calls"]["generate"]] == [ok[0]]
    assert _rows(db, name) == 1 and mod.is_cube_only(assets / "agentic" / name)
    assert "no taxon" in capsys.readouterr().out


def test_an_unreadable_glb_in_the_scan_is_reported_not_fatal(env, capsys):
    """trimesh raises on a truncated/garbage GLB; detection and the final summary scan every
    file under agentic/, so one bad file aborted the run (the summary one AFTER the work)."""
    db, assets = env["db"], env["assets"]
    (assets / "agentic" / "aaa-broken.glb").write_bytes(b"\x00garbage")
    _, _, name, _ = _make_target(db, assets)
    assert mod.main(["--apply", "--iters", "1"]) == 0
    assert _rows(db, name) == 1 and not mod.is_cube_only(assets / "agentic" / name)
    err = capsys.readouterr().err
    assert "aaa-broken.glb" in err


def test_an_unreadable_target_asset_is_held_and_the_rest_proceed(env, capsys):
    """On a resume the target path can hold a truncated file (agentic_generate copies the GLB
    before writing its row). It is neither 'done' nor known cube-only: leave it alone, report
    it, keep going."""
    db, assets = env["db"], env["assets"]
    bad = _make_target(db, assets)
    good = _make_target(db, assets)
    assert mod.main([]) == 0  # manifest written while both are cube-only
    (assets / "agentic" / bad[2]).write_bytes(b"truncated")
    assert mod.main(["--apply", "--iters", "1"]) == 1
    assert _rows(db, bad[2]) == 1 and (assets / "agentic" / bad[2]).read_bytes() == b"truncated"
    assert [kw["model_id"] for kw in env["calls"]["generate"]] == [good[0]]
    assert bad[2] in capsys.readouterr().out


def test_snapshot_db_of_a_missing_file_raises_and_creates_nothing(tmp_path):
    """sqlite3.connect creates a missing file, so the 'snapshot' was an empty DB copied from a
    freshly created empty source, and the destructive step went ahead."""
    missing = tmp_path / "nope.db"
    with pytest.raises(sqlite3.OperationalError):
        mod.snapshot_db(missing)
    assert list(tmp_path.iterdir()) == []


def test_snapshot_db_of_a_non_database_leaves_no_partial_snapshot(tmp_path):
    src = tmp_path / "x.db"
    src.write_text("not sqlite " * 100)
    with pytest.raises(sqlite3.DatabaseError):
        mod.snapshot_db(src)
    assert list(tmp_path.iterdir()) == [src]


def test_snapshot_path_comes_from_the_url_not_a_string_split(env):
    """`sqlite:////abs/db?timeout=30` split on 'sqlite:///' kept the query string in the file
    name: a missing path, so an empty 'snapshot', then the delete."""
    db, assets = env["db"], env["assets"]
    _make_target(db, assets)
    real = make_url(config.DATABASE_URL).database
    env["mp"].setattr(config, "DATABASE_URL", f"sqlite:///{real}?timeout=30")
    assert mod.main(["--apply", "--iters", "1"]) == 0
    assert [Path(p) for p in env["calls"]["snapshot"]] == [Path(real)]


@pytest.mark.parametrize("url", ["postgresql+psycopg://u@h/db", "sqlite://", "sqlite:///:memory:"])
def test_a_database_that_cannot_be_snapshotted_refuses_before_deleting(env, url):
    db, assets = env["db"], env["assets"]
    _, _, name, _ = _make_target(db, assets)
    env["mp"].setattr(config, "DATABASE_URL", url)
    assert mod.main(["--apply"]) == 1
    assert _rows(db, name) == 1 and mod.is_cube_only(assets / "agentic" / name)
    assert env["calls"]["snapshot"] == [] and env["calls"]["generate"] == []


def test_manifest_write_that_dies_midway_does_not_brick_the_resume(env, monkeypatch):
    """The manifest was written in place: a write that died after the open (disk full, kill)
    left an empty targets.json, and every later run crashed on json.loads."""
    db, assets = env["db"], env["assets"]
    _make_target(db, assets)
    manifest = _manifest(env["data"])
    # An unencodable character makes the write fail after the file is opened.
    monkeypatch.setattr(mod.json, "dumps", lambda *a, **k: '[{"filename": "\ud800')
    with pytest.raises(UnicodeEncodeError):
        mod.load_or_build_targets(db, assets, manifest)
    monkeypatch.undo()
    assert not manifest.exists()
    assert len(mod.load_or_build_targets(db, assets, manifest)) == 1


def test_default_iters_runs_the_critique_round(env):
    db, assets = env["db"], env["assets"]
    seen = []
    env["mp"].setattr(
        agentic,
        "vision_complete",
        lambda post, m, prompt, png, api_key: seen.append((m, png)) or "x",
    )
    model_id, _, name, _ = _make_target(db, assets)
    assert mod.main(["--apply"]) == 0
    assert seen == [(model_id, b"png")] and _rows(db, name) == 1


def test_only_held_targets_left_is_not_reported_as_resolved(env, capsys):
    _make_target(env["db"], env["assets"], taxon=None)
    assert mod.main(["--apply"]) == 1
    out = capsys.readouterr().out
    assert "held targets need a look" in out and "all targets already resolved" not in out


def test_a_glb_that_cannot_be_moved_is_held_then_picked_up_on_the_next_run(env):
    """Rows are committed before the move, so a failed move leaves a row-less cube GLB: not
    regenerated now (it would overwrite the unmoved file), pending on the resume."""
    db, assets = env["db"], env["assets"]
    _, _, name, _ = _make_target(db, assets)
    real_move = mod.shutil.move

    def refuse(src, dst):
        raise PermissionError(13, "read-only", src)

    env["mp"].setattr(mod.shutil, "move", refuse)
    assert mod.main(["--apply", "--iters", "1"]) == 1
    assert _rows(db, name) == 0 and mod.is_cube_only(assets / "agentic" / name)
    assert env["calls"]["generate"] == []
    env["mp"].setattr(mod.shutil, "move", real_move)
    assert mod.main(["--apply", "--iters", "1"]) == 0
    assert _rows(db, name) == 1 and not mod.is_cube_only(assets / "agentic" / name)


def test_the_script_runs_as_documented_from_outside_the_repo(tmp_path):
    """Moved to scripts/archive/, the sys.path insert of `parent.parent` pointed at scripts/,
    so `python scripts/archive/rerun_cube_only_agentic.py` died on `import scripts`."""
    script = Path(mod.__file__).resolve()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["BIO3D_DATA_DIR"] = str(tmp_path)  # never the checkout's data/ (LESSONS 2026-09-16)
    r = subprocess.run(  # nosec B603 - fixed argv: this interpreter + this repo's script
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert "--apply" in r.stdout


def test_a_model_error_status_is_not_counted_as_a_raise(env, capsys):
    """agentic_generate returns status 'error' when the model's script fails: that is a
    recorded outcome (no row), not a harness exception, and must not fail the run."""
    db, assets = env["db"], env["assets"]
    _make_target(db, assets)
    env["mp"].setattr(
        commission, "run_bpy", lambda script, out_glb: {"status": "error", "error": "boom"}
    )
    assert mod.main(["--apply", "--iters", "1"]) == 0
    out = capsys.readouterr().out
    assert "raised (still pending)      : 0" in out and "{'error': 1}" in out


# ---------------------------------------------------------------- properties

# Asset state per target: what the partition must decide from.
_STATES = st.sampled_from(["missing", "cube", "organism", "organism+cube", "garbage"])


@settings(
    max_examples=25,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(states=st.lists(_STATES, min_size=0, max_size=6), taxa=st.lists(st.booleans(), max_size=6))
def test_partition_is_exhaustive_and_never_marks_a_doubtful_target_for_deletion(
    tmp_path_factory, states, taxa
):
    """Every target lands in exactly one of pending / done / held, in manifest order; only a
    missing or cube-only asset with a taxon is pending; a real organism is never pending."""
    assets = tmp_path_factory.mktemp("assets")
    targets = []
    for i, s in enumerate(states):
        name = f"t{i}.glb"
        p = assets / "agentic" / name
        if s == "cube":
            _cube_only_glb(p)
        elif s == "organism":
            _organism_glb(p)
        elif s == "organism+cube":
            _organism_glb(p, with_cube=True)
        elif s == "garbage":
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"junk")
        has_taxon = taxa[i] if i < len(taxa) else True
        targets.append(
            {"filename": name, "model_id": "m", "task_id": i, "taxon": TAXON if has_taxon else None}
        )
    pending, done, held = mod.partition_targets(targets, assets)
    names = (
        [t["filename"] for t in pending]
        + [t["filename"] for t in done]
        + [t["filename"] for t, _ in held]
    )
    assert sorted(names) == sorted(t["filename"] for t in targets)
    assert len(set(names)) == len(names)
    for t in pending:
        i = t["task_id"]
        assert states[i] in ("missing", "cube") and t["taxon"]
    for t in done:
        assert states[t["task_id"]] in ("organism", "organism+cube")
    order = [t["task_id"] for t in pending]
    assert order == sorted(order)


@settings(
    max_examples=40,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    targets=st.lists(
        st.fixed_dictionaries(
            {
                "filename": st.text(min_size=1, max_size=20),
                "model_id": st.text(max_size=20),
                "task_id": st.integers(min_value=-(2**63), max_value=2**63 - 1),
                "taxon": st.one_of(st.none(), st.text(max_size=20)),
            }
        ),
        max_size=5,
    )
)
def test_manifest_round_trips_any_target_list(tmp_path_factory, targets):
    """Resume stability: whatever the first run persisted (unicode, huge ids, nulls) is read
    back unchanged, and the scan is not consulted again."""
    d = tmp_path_factory.mktemp("m")
    manifest = d / "sub" / "targets.json"
    mod._write_manifest(manifest, targets)
    assert mod.load_or_build_targets(None, d / "no-assets", manifest) == targets
    assert [p.name for p in manifest.parent.iterdir()] == ["targets.json"]
