#!/usr/bin/env python3
"""Ingest a recon bake-off (TRELLIS/Hunyuan3D × species GLBs) into Taxon3D and
score it against the live recon service — the B5 launch step for the Mode-B benchmark.

The bake-off dir holds `<species_slug>__<method>.glb` files (e.g.
`arabidopsis_thaliana__trellis.glb`) plus a manifest; the species slugs MUST match the
seeded ReconTask bindings (see app/seed.py:seed_recon_benchmark). This script is
idempotent: it ensures the recon scaffolding exists (without wiping the DB), registers
each GLB on its species Task under its method Generator (deduped by content), then runs
the batch scorer so the /benchmark Mode-B board fills in.

Usage:
    # 1. start the AgriGen scorer:
    #    cd ~/agrigen/backend && AGRIGEN_GT_BUNDLE=data/gt_bundle_prod \\
    #      .venv/bin/uvicorn agrigen.scoring_service.app:app --port 8077
    # 2. ingest + score:
    BIO3D_RECON_SCORER_URL=http://localhost:8077 \\
      python scripts/ingest_bakeoff.py --bakeoff-dir /path/to/bakeoff_v1
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_bakeoff_name(base: str) -> tuple[str, str, str | None] | None:
    """Parse '<species_slug>__<method>[__<photo_id>]' → (species, method, photo_id|None).

    The species slug uses single underscores; '__' is the field separator. The optional
    third field is the P1 error-bar harvest's per-photo id (N photos/species → N distinct
    recons per method). Returns None for a malformed name.
    """
    parts = base.split("__")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return None
    return parts[0], parts[1], (parts[2] if len(parts) > 2 and parts[2] else None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bakeoff-dir", required=True, help="dir of <species>__<method>.glb files")
    ap.add_argument(
        "--scorer-url",
        default=os.environ.get("BIO3D_RECON_SCORER_URL"),
        help="recon /score service base URL (default: config.RECON_SCORER_URL)",
    )
    ap.add_argument("--no-rescore", action="store_true", help="ingest only, skip scoring")
    args = ap.parse_args()
    # A typo'd path used to glob nothing, print "ingested 0", rescore everything and exit 0.
    if not os.path.isdir(args.bakeoff_dir):
        ap.error(f"--bakeoff-dir {args.bakeoff_dir!r} is not a directory")
    # abspath, not the raw argument: `.` or `dir/.` would otherwise be recorded as "."
    bakeoff = os.path.basename(os.path.abspath(args.bakeoff_dir))

    from app import config, ingest, recon_service, seed
    from app.database import SessionLocal, init_db
    from app.models import ReconTask

    if args.scorer_url:
        config.RECON_SCORER_URL = args.scorer_url

    init_db()
    db = SessionLocal()
    try:
        seed.seed_recon_benchmark(db)  # idempotent — ensure species Tasks + slug map + gens
        db.commit()

        slug_to_task = {rt.species_slug: rt.task_id for rt in db.query(ReconTask).all()}
        ingested = failed = 0
        # escape: the dir is a path, not a pattern (`bake[1]/*.glb` globs `bake1/`)
        for path in sorted(glob.glob(os.path.join(glob.escape(args.bakeoff_dir), "*.glb"))):
            base = os.path.basename(path)[: -len(".glb")]
            parsed = parse_bakeoff_name(base)
            if parsed is None:
                print(f"  SKIP {base}: expected <species>__<method>[__<photo>].glb")
                continue
            species, method, photo = parsed
            task_id = slug_to_task.get(species)
            if task_id is None:
                print(f"  SKIP {base}: no seeded Task for species '{species}'")
                continue
            meta = {"bakeoff": bakeoff, "method": method}
            if photo:
                meta["photo"] = photo  # per-photo recon → distinct ModelOutput (content-deduped)
            # One file per transaction. A file that cannot be read (OSError) or registered
            # (ValueError: IngestError for bytes that are not a mesh, or a corrupt existing row
            # for this task+method) is that file's failure: roll back only its writes (incl. a
            # generator row created for it) and go on. Anything else is not about this file
            # and propagates.
            try:
                data = Path(path).read_bytes()
                out, created = ingest.register_output(
                    db,
                    task_id=task_id,
                    generator_slug=method,
                    data=data,
                    ext="glb",
                    title=f"{species} — {method}" + (f" #{photo}" if photo else ""),
                    meta=meta,
                )
                db.commit()
            except (OSError, ValueError) as e:
                db.rollback()
                failed += 1
                print(f"  FAIL {base}: {type(e).__name__}: {e}")
                continue
            ingested += 1
            print(f"  ingested {base} -> output #{out.id} ({len(data)} bytes, created={created})")
        print(f"ingested {ingested} GLB(s)" + (f", {failed} failed" if failed else ""))

        if not args.no_rescore:
            detail = recon_service.rescore_all(db)
            print(f"rescore: {detail}")
    finally:
        db.close()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
