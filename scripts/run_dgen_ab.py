# scripts/run_dgen_ab.py
"""Independent cross-judge A/B for D-Gen firming. For each DGenRun, blind-compare round-0 baseline
vs refined-best per taxon with a DIFFERENT-lab VLM (default openai/gpt-5.1) via OpenRouter vision,
both orders, and write a results doc. Build the judge from OPENROUTER_API_KEY. Renders via Playwright.
NEVER set BIO3D_DATABASE_URL=study — point at a COPY of the study DB.

Prereq: the D-Gen runs exist in the target DB (run scripts/run_dgen.py for the tested models first),
and round-0 baseline GLBs exist under {ASSET_DIR}/dgen_baseline/. For the pre-existing gemini run whose
baselines predate the baseline-persist, pass --backfill-from-tmp to copy its dgen_tmp/<run>_<taxon>_r0.glb
into dgen_baseline/ first."""

from __future__ import annotations

import argparse
import functools
import os
import sys

# bootstrap: allow `python scripts/<name>.py` without PYTHONPATH (repo root on sys.path)
import sys as _sys
import pathlib as _pl

_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent))

from app.database import SessionLocal, init_db
from app.dbguard import add_write_target_args, confirm_write_target

RESULTS = "docs/results/2026-07-02-dgen-firming-results.md"


def _backfill_from_tmp(asset_dir: str) -> int:
    """Copy dgen_tmp/<run>_<taxon>_r0.glb -> dgen_baseline/<run>_<taxon>.glb (for pre-persist runs).

    Never overwrites a persisted baseline. Each copy is written under a `.part` name and renamed
    into place, so a copy that dies part-way (disk full) leaves no truncated baseline for a later
    backfill to skip as done and for ab_work to A/B as the real one; the error still propagates."""
    import glob
    import os.path
    import shutil

    tmp = os.path.join(asset_dir, "dgen_tmp")
    base = os.path.join(asset_dir, "dgen_baseline")
    os.makedirs(base, exist_ok=True)
    n = 0
    # escape: an asset dir such as `assets[1]` is a path, not a pattern
    suffix = "_r0.glb"
    for p in glob.glob(os.path.join(glob.escape(tmp), "*" + suffix)):
        # slice, not a `(.+)_r0\.glb$` regex: `.` stops at a newline, so such a stem was skipped
        stem = os.path.basename(p)[: -len(suffix)]
        if not stem:
            continue  # a bare `_r0.glb` names no run or taxon
        dst = os.path.join(base, stem + ".glb")
        if os.path.exists(dst):
            continue
        part = dst + ".part"
        try:
            shutil.copyfile(p, part)
            os.replace(part, dst)
        except BaseException:
            if os.path.exists(part):
                os.remove(part)
            raise
        n += 1
    return n


def _judge_reply(vision_fn):
    """Wrap vision_fn(prompt, image_png) -> str so an empty reply raises. A judge that returned no
    content did not judge; parsed, it would be "no pick" and verdict_both_orders would count the
    pair as `inconsistent` inside the A/B denominator. Raising makes it an error row instead."""

    def call(prompt, image_png):
        reply = vision_fn(prompt, image_png)
        if reply is None or (isinstance(reply, str) and not reply.strip()):
            raise RuntimeError(f"judge returned an empty reply: {reply!r}")
        return reply

    return call


def _judge_ab(w: dict, capture_multi, vision_fn) -> dict:
    """Blind-judge one `ab` work item in both orders. Returns the row fields to set: `verdict` and
    `picks`, or `bucket="error"` and `error` when a render or judge call failed (per-pair
    fail-loud: recorded, excluded from the A/B denominator, counted separately)."""
    from app.dgen_ab import composite_ab, judge_pair, render_sheet, verdict_both_orders

    try:
        sheet_base = render_sheet(w["baseline_glb"], capture_multi)
        sheet_best = render_sheet(w["best_glb"], capture_multi)
        comp_ab = composite_ab(sheet_base, sheet_best)  # baseline=A
        comp_ba = composite_ab(sheet_best, sheet_base)  # baseline=B
        pick1 = judge_pair(vision_fn, comp_ab, w["taxon"], w["common"])
        pick2 = judge_pair(vision_fn, comp_ba, w["taxon"], w["common"])
    except Exception as e:  # noqa: BLE001 — per-pair fail-loud: record + continue
        return {"bucket": "error", "error": repr(e)}
    return {"verdict": verdict_both_orders(pick1, pick2), "picks": [pick1, pick2]}


def _report_lines(judge_model: str, all_rows: list[dict], traj: list[dict]) -> list[str]:
    from app.dgen_ab import aggregate

    agg = aggregate(all_rows)
    lines = [
        "# D-Gen firming — independent cross-judge A/B + multi-model results",
        "",
        f"Independent judge: `{judge_model}` (different lab from the claude-sonnet-4-6 generation judge).",
        "",
        "## Independent cross-judge A/B (blind, both orders)",
        f"- A/B pairs (best_round>0, valid baseline): **{agg['n_ab']}**",
        f"- **refined preferred: {agg['refined']}/{agg['n_ab']}** (rate {agg['refined_rate']})",
        f"- baseline preferred: {agg['baseline']}/{agg['n_ab']}",
        f"- inconsistent (position-flip/tie): {agg['inconsistent']}/{agg['n_ab']}",
        f"- repairs (invalid baseline -> valid best, not A/B'd): {agg['repairs']}",
        f"- no-refinement (best == round 0): {agg['no_refinement']}",
        f"- errors (render/judge failed, excluded): {sum(1 for r in all_rows if r.get('bucket') == 'error')}",
        "",
        "### Per (model, taxon)",
    ]
    for r in all_rows:
        lines.append(
            f"- {r['model_id']} / {r['taxon']}: {r['bucket']} {r.get('verdict', '')} {r.get('picks', '')}"
        )
    lines += ["", "## Multi-model same-judge fidelity lift (sonnet judge, from D-Gen runs)"]
    for t in traj:
        lines.append(
            f"- {t['model_id']} / {t['taxon']}: r0={t['fidelity_0']} best={t['fidelity_best']} lift={t['lift']}"
        )
    lines += [
        "",
        "## Caveats",
        "- The A/B tests only where refinement CHANGED the output (best_round>0); repairs + no-refinement are",
        "  reported separately so the denominator is honest.",
        "- Per-taxon n is small. Chamfer is intentionally NOT the primary axis (geometry != morphology).",
    ]
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent cross-judge A/B for D-Gen firming.")
    ap.add_argument(
        "--judge-model", default="openai/gpt-5.1", help="independent A/B judge (OpenRouter id)"
    )
    ap.add_argument("--run-id", type=int, default=None, help="limit to one DGenRun (default: all)")
    ap.add_argument(
        "--backfill-from-tmp",
        action="store_true",
        help="seed dgen_baseline/ from dgen_tmp round-0 GLBs first",
    )
    add_write_target_args(ap)
    args = ap.parse_args()
    confirm_write_target(args, purpose="cross-judge A/B over DGenRuns; persists verdict rows")

    or_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not or_key.strip():
        ap.error("OPENROUTER_API_KEY is not set: the A/B judge calls OpenRouter with it")

    import httpx

    from app.agentic import vision_complete
    from app.config import ASSET_DIR
    from app.dgen_ab import ab_work, aggregate
    from app.models import DGenRun
    from app import service
    from scripts.judge_capture import browser_capture_multi_factory

    asset_dir = str(ASSET_DIR)
    if args.backfill_from_tmp:
        print(f"backfilled {_backfill_from_tmp(asset_dir)} baseline GLBs from dgen_tmp", flush=True)

    init_db()
    all_rows = []
    with SessionLocal() as db:
        if args.run_id is not None:  # `is not None`: 0 is an id, not "all runs"
            run = db.get(DGenRun, args.run_id)
            if run is None:
                ap.error(f"--run-id {args.run_id}: no such DGenRun; nothing judged or written")
            runs = [run]
        else:
            runs = db.query(DGenRun).all()

        capture_multi = browser_capture_multi_factory()
        # vision_complete(post, model_id, prompt, image_png, *, api_key): partial leaves (prompt, image_png).
        vision_fn = _judge_reply(
            functools.partial(vision_complete, httpx.post, args.judge_model, api_key=or_key)
        )
        for run in runs:
            for w in ab_work(db, run.id, asset_dir):
                row = {"run_id": run.id, "model_id": run.model_id, **w}
                if w["bucket"] == "ab":
                    row.update(_judge_ab(w, capture_multi, vision_fn))
                all_rows.append(row)
                print(
                    f"{run.model_id} {w['taxon']}: {row.get('bucket')} {row.get('verdict', '')}",
                    flush=True,
                )
        traj = service.dgen_trajectory(db)

    lines = _report_lines(args.judge_model, all_rows, traj)
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    # utf-8: the header carries an em dash and taxa can be non-ASCII ("Mentha × piperita"); the
    # locale default (ASCII under LC_ALL=C) raised here, after every paid judge call.
    with open(RESULTS, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {RESULTS}: {aggregate(all_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
