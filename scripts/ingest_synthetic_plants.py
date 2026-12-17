#!/usr/bin/env python3
"""Register generated-plant GLBs into the synthetic-plants botanical-plausibility arena.

GLB names follow `<species_slug>__<generator>[__<id>].glb` (same as the recon bake-off, so the
recon GLBs can seed the cross-paradigm matchup). Resolves each to its synth-plant type Task (by
species slug) and registers it under its generator (content-deduped). Votes-only — no scoring;
the existing arena ranks generators by botanical-plausibility votes.

Usage:
    python scripts/ingest_synthetic_plants.py --dir /path/to/glbs --paradigm image_recon

`--paradigm` is required rather than defaulted. This script exists to make entrants VOTABLE,
and the arena vote pool is an allowlist over paradigms — so a generator ingested without one
is stored, displayed, and then never served for voting. There is no majority case to default
to either: the docstring above says the recon bake-off GLBs are deliberately reused here
alongside genuinely generated plants, so any default would silently file half the corpus onto
the wrong board. Every GLB in one run is assumed to share a paradigm; ingest separate runs per
paradigm if a directory mixes them. A generator that already carries a different paradigm
keeps it (see ingest.upsert_generator); the run names each such generator.

Each GLB is registered and committed on its own. One that cannot be read or is refused
(unparseable, no geometry, a corrupt row in its way) is reported as FAIL and the rest of the
directory is still ingested; the run then exits 1. Names that do not parse, or name no
synthetic-plants species, are SKIPped as before and do not change the exit code.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="dir of <species>__<generator>[__<id>].glb files")
    ap.add_argument(
        "--paradigm",
        required=True,
        help="what kind of entrant these GLBs are, e.g. image_recon or text_native. "
        "Required: a generator ingested without one is never served for voting.",
    )
    args = ap.parse_args()

    from app import config, ingest, seed
    from app.database import SessionLocal, init_db
    from scripts.ingest_bakeoff import parse_bakeoff_name

    # Say so loudly rather than producing a corpus nobody can vote on. Not an error: the
    # off-roster paradigms are legitimate (they keep everything except an arena slot).
    if config.ARENA_VOTE_PARADIGMS and args.paradigm not in config.ARENA_VOTE_PARADIGMS:
        print(
            f"NOTE: paradigm '{args.paradigm}' is not on the arena vote roster "
            f"({sorted(config.ARENA_VOTE_PARADIGMS)}), so these entrants will be ingested and "
            "displayed but never served for voting."
        )

    init_db()
    db = SessionLocal()
    try:
        seed.seed_synthetic_plants(db)  # idempotent — ensure the scope exists
        db.commit()

        n = 0
        failed: list[str] = []
        kept_paradigm: set[str] = set()
        # The directory is a path, not a pattern: unescaped, `run[1]` would match `run1`.
        for path in sorted(glob.glob(os.path.join(glob.escape(args.dir), "*.glb"))):
            base = os.path.basename(path)[: -len(".glb")]
            parsed = parse_bakeoff_name(base)
            if parsed is None:
                print(f"  SKIP {base}: expected <species>__<generator>[__<id>].glb")
                continue
            species, generator, _photo = parsed
            task = seed.synth_task_for_slug(db, species)
            if task is None:
                print(f"  SKIP {base}: no synthetic-plants task for '{species}'")
                continue
            # One GLB per transaction, so a bad one costs only itself. register_output
            # validates before it writes a blob and raises ValueError (IngestError included)
            # for this item's own problems; anything else is the harness failing and stops
            # the run, with every GLB before it already committed.
            try:
                data = Path(path).read_bytes()
                out, created = ingest.register_output(
                    db,
                    task_id=task.id,
                    generator_slug=generator,
                    data=data,
                    ext="glb",
                    title=f"{species} — {generator}",
                    meta={"synthetic": True},
                    paradigm=args.paradigm,
                )
                db.commit()
            except (OSError, ValueError) as e:
                db.rollback()
                failed.append(base)
                reason = str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
                print(f"  FAIL {base}: {reason}")
                continue
            n += 1
            print(f"  ingested {base} -> output #{out.id} (created={created})")
            gen = out.generator
            if gen.paradigm != args.paradigm and gen.slug not in kept_paradigm:
                kept_paradigm.add(gen.slug)
                print(
                    f"  NOTE generator '{gen.slug}' already carries paradigm '{gen.paradigm}', "
                    f"which is kept: its entrants are filed under '{gen.paradigm}', "
                    f"not '{args.paradigm}'"
                )
    finally:
        db.close()
    print(f"ingested {n} GLB(s)")
    if failed:
        print(f"FAILED {len(failed)} GLB(s): {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
