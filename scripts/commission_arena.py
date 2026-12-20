"""Commissioned-generation arena driver: for each (model in roster) x (6-taxa task), ask the
model (via OpenRouter) for a bpy script, sandbox-run it, and ingest the result. Resumable
(skips attempted pairs), capped (--max), dry-run-able. Core logic lives in app/commission.py.

Env: OPENROUTER_API_KEY. Run against whatever DB BIO3D_DATABASE_URL points at (do NOT point
tests here). Mirrors scripts/trait_judge.py / scripts/scope_judge.py."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import commission, config  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.rosters import PROCEDURAL_ROSTER  # noqa: E402


def parse_roster(text: str | None) -> list[str]:
    """The --roster value as distinct model ids, in first-named order; None or "" is the default
    roster. A model named twice is ONE contestant: run_batch walks the roster as given, so a repeat
    re-billed any cell whose first call failed to dispatch (no row is written, so the pair is
    still open) and the plan counted every cell once per mention."""
    names = [m.strip() for m in text.split(",")] if text else list(PROCEDURAL_ROSTER)
    return list(dict.fromkeys(m for m in names if m))


def _count(minimum: int, what: str):
    """An argparse type for an int of at least `minimum`, refused at the parser (exit 2)."""

    def parse(value: str) -> int:
        n = int(value)
        if n < minimum:
            raise argparse.ArgumentTypeError(f"must be {what}, got {n}")
        return n

    parse.__name__ = "int"  # argparse names the type in its "invalid int value" message
    return parse


def taxon_tasks_for(db, crop: str | None) -> list[tuple[str, int]]:
    """The roster's (taxon, task_id) pairs, optionally narrowed to one species by substring.
    Each pair costs an LLM call plus a sandboxed Blender run, so a validation slice scopes to the
    taxa it is validating. Mirrors --crop in scripts/generate_agentic.py."""
    tt = commission.resolve_taxon_tasks(db)
    if crop:
        tt = [(s, t) for s, t in tt if crop.lower() in s.lower()]
        if not tt:
            raise SystemExit(f"--crop {crop!r} matched no taxon with a task")
    return tt


def plan(
    db, *, roster: list[str], crop: str | None = None, protocol: str = "repair", pairs=None
) -> dict:
    """What the run will cost. Scoped to the SAME protocol run_batch will write under — a plan
    counted against a different protocol would report a call count the run does not make. When
    `pairs` restricts the run (a targeted re-measurement), the count reflects only those cells."""
    roster = list(dict.fromkeys(roster))  # a repeated model is one contestant; see parse_roster
    tt = taxon_tasks_for(db, crop)
    seen = commission.existing_pairs(db, protocol)

    def scope(m, tid):
        return pairs is None or (m, tid) in pairs

    needed = sum(1 for m in roster for _, tid in tt if scope(m, tid) and (m, tid) not in seen)
    return {"tasks": len(tt), "roster": len(roster), "calls_needed": needed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--roster",
        default=None,
        help="comma-separated OpenRouter model ids (default: app.rosters.PROCEDURAL_ROSTER)",
    )
    ap.add_argument("--blender-bin", default="blender")
    # subprocess.run(timeout=0) raises TimeoutExpired before Blender starts, so a non-positive
    # timeout would bill every call and file every cell as the MODEL timing out.
    ap.add_argument("--timeout", type=_count(1, "a positive number of seconds"), default=120)
    ap.add_argument(
        "--sandbox-prefix",
        # Shell words, so a quoted wrapper path with a space stays one argv element; an
        # unbalanced quote is a usage error here, before any LLM call is spent.
        type=shlex.split,
        default="heavy-run",
        help=(
            "command prefix for the untrusted bpy subprocess; default 'heavy-run' (mem cap). "
            "Use '' to disable, or e.g. 'heavy-run unshare -rn' to add network isolation."
        ),
    )
    ap.add_argument("--max", type=_count(0, "0 or more"), default=None)
    ap.add_argument("--crop", default=None, help="substring of a species, to run just one taxon")
    ap.add_argument(
        "--max-repairs",
        type=_count(0, "0 or more"),
        default=2,
        help=(
            "repair rounds allowed after a failing script, each handed the Blender traceback "
            "(default 2). 0 reproduces the old unaided-only protocol."
        ),
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help=(
            "sampling temperature, pinned for every model (default 0.2). The first sweep sent "
            "none, so each cell ran at its provider's default and the board partly ranked noise."
        ),
    )
    ap.add_argument(
        "--protocol",
        default="repair",
        help="recorded on every row; the scorecard groups by it and excludes 'legacy'",
    )
    ap.add_argument(
        "--rerun-failed-of",
        default=None,
        metavar="SRC_PROTOCOL",
        help=(
            "re-measure ONLY the cells that failed under SRC_PROTOCOL (e.g. 'repair'), under the "
            "new --protocol, to prove a harness improvement's lift without re-running the whole "
            "roster. Use a fresh --protocol tag so the source measurement stays intact."
        ),
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.rerun_failed_of and args.rerun_failed_of == args.protocol:
        # Every failed cell of a protocol already has its row under that protocol, so re-running
        # them under it again skips every one: a run that announces a re-measurement and makes
        # none.
        ap.error(
            f"--rerun-failed-of {args.rerun_failed_of!r} needs a --protocol other than "
            f"{args.protocol!r}: its failed cells already have rows under it, so none would run"
        )
    roster = parse_roster(args.roster)

    pairs = None
    if args.rerun_failed_of:
        with SessionLocal() as db:
            pairs = commission.failed_pairs(db, args.rerun_failed_of)
        if not pairs:
            print(f"no failed cells under protocol {args.rerun_failed_of!r} — nothing to re-run")
            return 0
        # narrow the roster to the models that actually failed, so the plan count is honest
        roster = [m for m in roster if any(pm == m for pm, _ in pairs)]
        print(f"re-measuring {len(pairs)} failed cells from protocol {args.rerun_failed_of!r}")

    with SessionLocal() as db:
        p = plan(db, roster=roster, crop=args.crop, protocol=args.protocol, pairs=pairs)
        print(
            f"commission plan: {p['roster']} models x {p['tasks']} tasks; "
            f"{p['calls_needed']} calls needed"
        )
        if args.dry_run:
            return 0

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("OPENROUTER_API_KEY not set", file=sys.stderr)
        return 2

    import httpx

    prefix = args.sandbox_prefix or None
    # Prove the sandbox runs Blender before spending a single LLM call: a wrapper that cannot
    # start would otherwise be recorded as every model failing the task (and feed pass@1).
    commission.preflight_sandbox(sandbox_prefix=prefix, blender_bin=args.blender_bin)

    def complete_fn(model_id, prompt):
        return commission.openrouter_complete(
            httpx.post, model_id, prompt, api_key=api_key, temperature=args.temperature
        )

    def run_fn(script, out_glb):
        return commission.run_bpy(
            script,
            out_glb=out_glb,
            timeout_s=args.timeout,
            blender_bin=args.blender_bin,
            sandbox_prefix=prefix,
        )

    def on_progress(done, total, model_id, task_id, status):
        # Flushed per-cell so a jobd worker's stdout-idle watchdog sees a productive job as alive
        # (the first run was SIGTERM'd at its idle timeout for going silent mid-sweep), and so the
        # log tracks real progress instead of jumping from the plan line to the final summary.
        print(f"[{done}/{total}] {model_id} task={task_id} -> {status}", flush=True)

    config.ensure_dirs()
    with SessionLocal() as db:
        tt = taxon_tasks_for(db, args.crop)
        res = commission.run_batch(
            db,
            complete_fn=complete_fn,
            run_fn=run_fn,
            roster=roster,
            taxon_tasks=tt,
            asset_dir=config.ASSET_DIR,
            max_calls=args.max,
            max_repairs=args.max_repairs,
            protocol=args.protocol,
            on_progress=on_progress,
            pairs=pairs,
        )
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
