#!/usr/bin/env python3
"""Re-run agentic outputs that are ONLY the leftover default cube.

Companion to the RUNNER_SRC empty-scene fix (`app/commission.py`) and
`strip_default_cube.py`. Some pre-fix agentic runs built *nothing valid*: the
model's Blender script produced no organism, but the export still succeeded
because Blender's startup scene ships a default cube — so the output passed
`is_valid_mesh` and was recorded as a real agentic result. Stripping such a file
would leave it empty, so those are excluded from the strip and handled here.

The right correction is to re-run them through the fixed harness: an empty scene
means "the model built nothing" now yields an invalid mesh, so `agentic_generate`
records NO output (a correct failure) instead of a scored cube — and if the model
*does* build an organism this time, we keep that.

Resumable by design. The set of targets is persisted to a manifest the first time
(so a run interrupted after the destructive delete can still finish — detection
alone can't recover a target whose cube GLB was already moved away). Each target
is processed idempotently:

  * asset present AND not cube-only  -> already done (a real organism); skip. This
    protects a good regeneration from being deleted on a resume.
  * asset missing, or still cube-only -> delete its ModelOutput row(s) (+
    admissibility) if present, move any cube GLB to the backup dir, then call
    `agentic_generate`. If the model still builds nothing, no row is written.
  * held (left exactly as it is, reported, exit status 1): the asset cannot be read,
    the target has no taxon to prompt for, or the database refuses the delete because
    another row (a vote, a score) still references the output.

A failure on one target (an unreadable GLB, a refused delete, a regeneration that
raises) is reported and the run carries on with the others.

Dry-run by default. Requires OPENROUTER_API_KEY (loaded from .env). Point at the
study DB explicitly, e.g.:

    BIO3D_DATABASE_URL=sqlite:////abs/path/data/study/arena-study.db \\
    BIO3D_DATA_DIR=/abs/path/data \\
    python -u scripts/archive/rerun_cube_only_agentic.py            # dry run
    ... same env ...  python -u scripts/archive/rerun_cube_only_agentic.py --apply
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# The repo root (scripts/archive/<this> -> parents[2]), so `scripts.` and `app.` import when run
# as a script; `parent.parent` was right before the move into archive/ and is scripts/ now.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import trimesh  # noqa: E402
from sqlalchemy import text  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402
from sqlalchemy.exc import IntegrityError  # noqa: E402

from scripts.archive.strip_default_cube import classify  # noqa: E402


# Not an agentic_generate status (those include "error" for a model whose script failed, a
# recorded outcome): marks a target whose regeneration raised and so is still pending.
RAISED = "raised"


def is_cube_only(path: Path) -> bool:
    scene = trimesh.load(str(path), force="scene")
    cubes, plants = classify(scene)
    return bool(cubes) and not plants


def _cube_only_or_none(path: Path) -> bool | None:
    """`is_cube_only`, or None (reported on stderr) when the file cannot be read. trimesh raises
    a different type per corruption (ValueError, IndexError, KeyError, ...), so the catch is
    broad but scoped to this one file: one truncated GLB must not abort a scan of all of them."""
    try:
        return is_cube_only(path)
    except Exception as e:  # noqa: BLE001 — scoped to one file, reported, never read as a verdict
        print(f"  WARN cannot read {path.name}: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def resolve_target(db, filename: str) -> dict | None:
    """Build a manifest entry for a cube-only agentic GLB from its ModelOutput row."""
    row = db.execute(
        text(
            "SELECT mo.task_id, g.name FROM model_output mo "
            "JOIN generator g ON g.id = mo.generator_id WHERE mo.asset_path = :ap"
        ),
        {"ap": f"agentic/{filename}"},
    ).first()
    if row is None:
        return None
    task_id, gname = row
    taxon = db.execute(
        text("SELECT taxon FROM trait_rubric WHERE task_id = :t"), {"t": task_id}
    ).scalar()
    return {
        "filename": filename,
        "model_id": gname.removesuffix(" (agentic)"),
        "task_id": task_id,
        "taxon": taxon,
    }


def load_or_build_targets(db, asset_dir: Path, manifest: Path) -> list[dict]:
    """Read the target manifest if it exists (resume); otherwise detect the cube-only
    agentic GLBs, resolve each, and persist the manifest for a future resume."""
    if manifest.exists():
        return json.loads(manifest.read_text())
    targets = []
    for p in sorted(asset_dir.glob("agentic/*.glb")):
        if _cube_only_or_none(p):
            t = resolve_target(db, p.name)
            if t is None:
                print(f"  WARN cube-only {p.name} has no DB row (orphan) — skipping")
                continue
            targets.append(t)
    _write_manifest(manifest, targets)
    return targets


def _write_manifest(manifest: Path, targets: list[dict]) -> None:
    """Write via a temp file + os.replace: a write that dies part way (disk full, kill) must
    leave no manifest rather than a truncated one every later run fails to parse."""
    manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest.with_name(manifest.name + ".tmp")
    try:
        tmp.write_text(json.dumps(targets, indent=1))
        os.replace(tmp, manifest)
    finally:
        tmp.unlink(missing_ok=True)


def partition_targets(targets: list[dict], asset_dir: Path):
    """Split manifest targets into (pending, done, held), each in manifest order.

    pending: asset missing or still cube-only, so it is cleared and regenerated. done: the asset
    is a real organism (a good regeneration) and is never touched. held: (target, reason) pairs
    left exactly as they are — an asset that cannot be read is neither known-good nor known-cube,
    and a target with no taxon cannot be prompted for, so deleting it would only lose the row."""
    pending, done, held = [], [], []
    for t in targets:
        p = asset_dir / "agentic" / t["filename"]
        if p.exists():
            cube = _cube_only_or_none(p)
            if cube is None:
                held.append((t, "asset cannot be read"))
                continue
            if not cube:
                done.append(t)  # a good regeneration already exists — never touch it
                continue
        if not t.get("taxon"):
            held.append((t, "no taxon (no trait_rubric row for its task)"))
            continue
        pending.append(t)
    return pending, done, held


def clear_target(db, asset_dir: Path, backup_dir: Path, t: dict) -> str | None:
    """Delete every ModelOutput row at the target's asset path (+ admissibility), commit, then
    move its cube GLB to the backup dir. Returns None, or the reason the target was left whole.

    Rows first and committed before the move: a move that then fails leaves a row-less cube GLB,
    which the next run picks up as pending. The reverse order left live rows pointing at a moved
    file whenever the delete was refused."""
    ap = f"agentic/{t['filename']}"
    ids = [
        r[0]
        for r in db.execute(
            text("SELECT id FROM model_output WHERE asset_path = :ap"), {"ap": ap}
        ).all()
    ]
    try:
        for oid in ids:
            db.execute(text("DELETE FROM admissibility WHERE output_id = :o"), {"o": oid})
            db.execute(text("DELETE FROM model_output WHERE id = :o"), {"o": oid})
        db.commit()
    except IntegrityError as e:
        db.rollback()
        return f"delete refused, output still referenced: {e.orig}"
    src = asset_dir / "agentic" / t["filename"]
    if src.exists():
        try:
            shutil.move(str(src), str(backup_dir / t["filename"]))
        except OSError as e:
            return f"rows deleted but the GLB could not be moved: {e}"
    return None


def sqlite_db_path(url: str) -> Path | None:
    """The database file behind a SQLAlchemy URL, or None when there is no file to snapshot
    (another backend, or an in-memory SQLite DB)."""
    u = make_url(url)
    if u.get_backend_name() != "sqlite" or u.database in (None, "", ":memory:"):
        return None
    return Path(u.database)


def snapshot_db(db_path: Path) -> Path:
    """Copy the DB with SQLite's online backup. The source opens read-only, so a missing path
    raises instead of being created empty and 'backed up'; a failed backup leaves no partial
    snapshot behind."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = db_path.with_name(f"{db_path.name}.PRE-CUBEONLY-RERUN-{stamp}")
    src = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        dst_conn = sqlite3.connect(str(dst))
        try:
            src.backup(dst_conn)
        except BaseException:
            dst_conn.close()
            dst.unlink(missing_ok=True)
            raise
        dst_conn.close()
    finally:
        src.close()
    return dst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--apply", action="store_true", help="delete + regenerate (default: dry run)")
    ap.add_argument("--iters", type=int, default=2)
    args = ap.parse_args(argv)

    from app import agentic, commission, config
    from app.database import SessionLocal

    asset_dir = Path(config.ASSET_DIR)
    backup_dir = Path(config.DATA_DIR) / "_backups" / "cube_only_rerun"
    manifest = backup_dir / "targets.json"

    db = SessionLocal()
    try:
        targets = load_or_build_targets(db, asset_dir, manifest)

        # Partition into done vs pending vs held (idempotent + resume-safe).
        pending, done, held = partition_targets(targets, asset_dir)

        print(
            f"targets: {len(targets)}  already-done: {len(done)}  pending: {len(pending)}"
            f"  held: {len(held)}"
        )
        for t in pending:
            print(
                f"  PENDING {t['filename']}  model={t['model_id']}  task={t['task_id']}  taxon={t['taxon']!r}"
            )
        for t, why in held:
            print(f"  HELD    {t['filename']}  ({why})")

        if not args.apply:
            print("\nDRY RUN (pass --apply to delete + regenerate)")
            return 0
        if not pending:
            print(
                "\nnothing pending"
                + (" — held targets need a look" if held else " — all targets already resolved")
            )
            return 1 if held else 0

        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            print("no OPENROUTER_API_KEY in env — cannot regenerate", file=sys.stderr)
            return 1

        db_path = sqlite_db_path(config.DATABASE_URL)
        if db_path is None:
            print(
                "DATABASE_URL is not a SQLite file — cannot snapshot it, refusing to delete",
                file=sys.stderr,
            )
            return 1

        # Prove Blender runs BEFORE the destructive step, as generate_agentic.py does: an
        # unrunnable sandbox would otherwise clear every target and regenerate none.
        commission.preflight_sandbox()

        print(f"\nsnapshot: {snapshot_db(db_path)}", flush=True)

        backup_dir.mkdir(parents=True, exist_ok=True)
        cleared = []
        for t in pending:
            why = clear_target(db, asset_dir, backup_dir, t)
            if why is None:
                cleared.append(t)
            else:
                held.append((t, why))
                print(f"  HELD    {t['filename']}  ({why})", flush=True)
        print(
            f"cleared {len(cleared)} pending outputs (rows + admissibility), cube GLBs -> {backup_dir}",
            flush=True,
        )

        import httpx

        def complete_fn(prompt, _m):
            return commission.openrouter_complete(httpx.post, _m, prompt, api_key=key)

        def vision_fn(prompt, png, _m):
            return agentic.vision_complete(httpx.post, _m, prompt, png, api_key=key)

        print("\nregenerating (fixed harness) ...", flush=True)
        statuses = []
        for t in cleared:
            model_id, taxon = t["model_id"], t["taxon"]
            common = commission.SPECIES_COMMON.get(taxon, taxon)
            # agentic_generate raises on a render, dispatch or sandbox failure and records
            # nothing, so the target stays pending for the next run; keep going with the rest.
            try:
                rep = agentic.agentic_generate(
                    db,
                    model_id=model_id,
                    task_id=t["task_id"],
                    species=taxon,
                    common=common,
                    complete_fn=lambda prompt, _m=model_id: complete_fn(prompt, _m),
                    vision_fn=lambda prompt, png, _m=model_id: vision_fn(prompt, png, _m),
                    run_fn=lambda script, out_glb: commission.run_bpy(script, out_glb=out_glb),
                    render_fn=agentic.render_glb_png,
                    asset_dir=str(asset_dir),
                    n_iters=args.iters,
                )
            except Exception as e:  # noqa: BLE001 — one target's failure must not abort the rest
                db.rollback()
                statuses.append(RAISED)
                print(f"  {model_id} / {taxon}: ERROR {type(e).__name__}: {e}", flush=True)
                continue
            statuses.append(rep.get("status"))
            print(
                f"  {model_id} / {taxon}: {rep.get('status')} (iters={rep.get('n_iterations')})",
                flush=True,
            )

        ok = statuses.count("ok")
        raised = statuses.count(RAISED)
        no_organism = Counter(s for s in statuses if s not in ("ok", RAISED))
        remaining = [
            p.name for p in sorted(asset_dir.glob("agentic/*.glb")) if _cube_only_or_none(p)
        ]
        print("\n=== summary ===")
        print(f"  regenerated real organism   : {ok}/{len(statuses)}")
        print(f"  no organism, by status      : {dict(no_organism)}")
        print(f"  raised (still pending)      : {raised}")
        print(f"  held, left untouched        : {len(held)} {[t['filename'] for t, _ in held]}")
        print(f"  cube-only agentic GLBs remaining: {len(remaining)} {remaining}")
        return 1 if (raised or held) else 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
