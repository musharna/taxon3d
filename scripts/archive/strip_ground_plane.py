#!/usr/bin/env python3
"""Strip stray scenery ground/floor planes from existing LLM-authored GLBs.

Background
----------
Some code-gen models (grok-4.20 in the commissioned paradigm, gpt-5-6-sol in the
agentic paradigm; a few others as one-offs) added a large horizontal
``Plane``/``Soil`` the organism sits on, despite the prompt asking for "ONE whole
specimen — not a scene". That floor is not the organism: it renders as a slab
through the subject in the turntable that both human voters and the VLM judge
score. Both paradigms author their mesh through ``app.commission.run_bpy`` (the
agentic runner injects it as its ``run_fn``), which now strips the floor at
generation time (-> ``app.mesh_subject``); this script removes it from GLBs
generated before that fix. Point ``--dir`` at ``data/assets/commissioned`` or
``data/assets/agentic`` (with a paradigm-specific ``--backup-dir``).

It is the ground-plane analogue of ``strip_default_cube.py`` and reuses the same
classifier the runner uses, so on-disk files and future outputs stay consistent.

Safety
------
* Dry-run by default. Pass ``--apply`` to write.
* Every modified file is copied to ``--backup-dir`` first.
* Atomic (temp + ``os.replace``) and verified, so a concurrent reader (a running
  server) never sees a truncated GLB and a bad rewrite never lands.
* Conservative: only a scenery-NAMED, flat, horizontal plane whose footprint is
  at least as large as the biggest real organism mesh is removed; a scene made
  entirely of planes (no organism reference) is left untouched for manual review.
* Idempotent: a clean file is skipped, so re-running is safe. A file whose
  backup already holds DIFFERENT bytes was rewritten by an earlier ``--apply``;
  it is reported as ``skip_backup_exists`` and left alone, because stripping it
  again would overwrite the only copy of the original.
* One bad file (unreadable GLB, failed verify) is reported on stderr and the
  rest of the directory is still processed; the exit status is then 1.

Usage
-----
    python scripts/archive/strip_ground_plane.py              # dry run, default dir
    python scripts/archive/strip_ground_plane.py --apply      # write, with backups
    python scripts/archive/strip_ground_plane.py --dir path --apply
"""

from __future__ import annotations

import argparse
import filecmp
import sys
from pathlib import Path

# The repo root: this file lives at scripts/archive/, two levels below it.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app import mesh_subject  # noqa: E402

DEFAULT_DIR = Path("data/assets/commissioned")


def _say(text: str, stream=None) -> None:
    """Print ``text`` so that it cannot raise UnicodeEncodeError.

    A file name that is not valid UTF-8 comes back from ``glob`` with surrogate
    escapes, and a console's encoding may lack a character; either one used to
    crash the run AFTER the file had been rewritten. Such characters are
    printed as backslash escapes instead.
    """
    stream = sys.stdout if stream is None else stream
    enc = getattr(stream, "encoding", None) or "utf-8"
    print(text.encode(enc, "backslashreplace").decode(enc), file=stream)


def _backup_differs(path: Path, backup_dir: Path) -> bool:
    """True iff ``backup_dir`` already holds a copy of ``path`` with different
    bytes: an earlier ``--apply`` rewrote ``path``, so the backup is the only
    copy of the original and a second rewrite would overwrite it. A backup with
    the SAME bytes is what a rewrite that never landed leaves; that is safe to
    retry."""
    backup = backup_dir / path.name
    return backup.exists() and not filecmp.cmp(path, backup, shallow=False)


def _process(path: Path, *, apply: bool, backup_dir: Path) -> dict:
    """Classify (and with ``apply``, strip) one GLB; see ``mesh_subject``."""
    if _backup_differs(path, backup_dir):
        res = mesh_subject.strip_scenery_from_glb(path, apply=False)
        if res["action"] == "would_strip":
            return {**res, "action": "skip_backup_exists"}
        return res
    return mesh_subject.strip_scenery_from_glb(
        path, apply=apply, backup_dir=backup_dir if apply else None
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="directory of GLBs to scan")
    ap.add_argument(
        "--backup-dir", type=Path, default=Path("data/_backups/commissioned_ground_plane_strip")
    )
    ap.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    args = ap.parse_args(argv)

    glbs = sorted(args.dir.glob("*.glb"))
    if not glbs:
        _say(f"no GLBs under {args.dir}", sys.stderr)
        return 1

    counts = {"stripped": 0, "would_strip": 0, "skip_no_scenery": 0, "skip_backup_exists": 0}
    errors = 0
    for path in glbs:
        # One bad file is that file's failure, not the directory's: report it
        # and carry on, so the rest are still stripped and the summary prints.
        try:
            res = _process(path, apply=args.apply, backup_dir=args.backup_dir)
        except Exception as exc:  # noqa: BLE001 - scoped to this file, reported, exit 1
            errors += 1
            _say(f"  error       {path.name}  {type(exc).__name__}: {exc}", sys.stderr)
            continue
        counts[res["action"]] = counts.get(res["action"], 0) + 1
        if res["action"] in ("stripped", "would_strip"):
            _say(f"  {res['action']:11} {res['file']}  strip={res['stripped']} kept={res['kept']}")
        elif res["action"] == "skip_backup_exists":
            _say(
                f"  skip_backup_exists {res['file']}  strip={res['stripped']}: "
                f"{args.backup_dir / path.name} already holds a different original; "
                "review by hand"
            )

    mode = "APPLIED" if args.apply else "DRY RUN (pass --apply to write)"
    _say(f"\n{mode}")
    _say(f"  stripped/would-strip : {counts['stripped'] + counts['would_strip']}")
    _say(f"  skipped (no scenery) : {counts['skip_no_scenery']}")
    _say(f"  skipped (backup held): {counts['skip_backup_exists']}")
    _say(f"  errors               : {errors}")
    if args.apply:
        _say(f"  backups              : {args.backup_dir}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
