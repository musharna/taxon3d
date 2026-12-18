# scripts/run_dgen.py
"""Run the D-Gen rubric-in-the-loop refinement for one model over every taxon in SPECIES_COMMON
that has a TraitRubric. Reuses the commission harness (LLM + Blender), the trait judge, and the
completeness metric. Build the Anthropic judges from ANTHROPIC_API_KEY and the LLM from
OPENROUTER_API_KEY. Renders GLBs directly via Playwright. NEVER set BIO3D_DATABASE_URL=study —
point at a throwaway/copy DB.

A taxon whose rubric cannot be used (unparseable or mis-shaped traits_json, or a task_id naming
no Task) is named on stderr and not run; the other taxa still run, and the exit status is 1."""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys

# bootstrap: allow `python scripts/<name>.py` without PYTHONPATH (repo root on sys.path)
import sys as _sys
import pathlib as _pl

_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent))

from app.database import SessionLocal, init_db
from app.dbguard import add_write_target_args, confirm_write_target
from app.llm import anthropic_client
from app.commission import SPECIES_COMMON, openrouter_complete, run_bpy
from app.dgen import refine_loop, score_glb


def _complete_fn(post, api_key):
    def complete(model_id, prompt):
        return openrouter_complete(post, model_id, prompt, api_key=api_key)

    return complete


def _run_fn(script, out_glb):
    return run_bpy(script, out_glb=out_glb)


def _positive_int(raw: str) -> int:
    """argparse type for --max-rounds: 0 or a negative count ran no round at all, yet still
    created a DGenRun row and printed "done" for every taxon."""
    try:
        n = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{raw!r} is not an integer") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


_TRAIT_FIELDS = ("key", "trait_class", "expected")


def _load_traits(rubric) -> list[dict]:
    """The rubric's traits, or ValueError naming the rubric. Checked BEFORE any paid call: the
    trait judge reads key/trait_class/expected off every trait, so a mis-shaped rubric used to
    fail inside every round's scoring — recorded as render_error after the LLM and Blender had
    run — and the taxon then counted as done on resume. Duplicate keys are refused because the
    judge's verdicts are matched back to traits by key."""
    where = f"trait rubric {rubric.id} ({rubric.taxon!r})"
    try:
        traits = json.loads(rubric.traits_json or "[]")
    except json.JSONDecodeError as e:
        raise ValueError(f"{where}: traits_json is not valid JSON ({e})") from e
    if not isinstance(traits, list):
        raise ValueError(f"{where}: traits_json is a {type(traits).__name__}, not a list")
    seen: set[str] = set()
    for i, t in enumerate(traits):
        if not isinstance(t, dict):
            raise ValueError(f"{where}: trait {i} is a {type(t).__name__}, not an object")
        bad = [f for f in _TRAIT_FIELDS if not isinstance(t.get(f), str)]
        if bad:
            raise ValueError(f"{where}: trait {i} has no string {', '.join(bad)}")
        if t["key"] in seen:
            raise ValueError(f"{where}: trait key {t['key']!r} appears more than once")
        seen.add(t["key"])
    return traits


def main() -> int:
    ap = argparse.ArgumentParser(description="Run D-Gen refinement for one model over the taxa.")
    ap.add_argument(
        "--model", required=True, help="OpenRouter model id (e.g. google/gemini-2.5-pro)"
    )
    ap.add_argument("--max-rounds", type=_positive_int, default=3)
    ap.add_argument(
        "--run-id",
        type=int,
        default=None,
        help="resume an existing DGenRun id; taxa that already have iterations are skipped",
    )
    add_write_target_args(ap)
    args = ap.parse_args()
    confirm_write_target(
        args, purpose=f"run D-Gen refinement for {args.model}: DGenRun/DGenIteration rows + GLBs"
    )

    import httpx

    from scripts.judge_capture import browser_capture_multi_factory

    or_key = os.environ["OPENROUTER_API_KEY"]
    judge_client = anthropic_client()
    capture_multi = browser_capture_multi_factory()
    complete_fn = _complete_fn(httpx.post, or_key)

    init_db()
    from app.config import ASSET_DIR
    from app.models import DGenIteration, DGenRun, Task, TraitRubric

    with SessionLocal() as db:
        if args.run_id is not None:
            run = db.get(DGenRun, args.run_id)
            if run is None:
                print(f"run-id {args.run_id} not found", file=sys.stderr)
                return 2
            if run.model_id != args.model:
                # The run's rows are attributed to run.model_id (run_dgen_ab reports by it) while
                # the rounds would be generated, and promoted, under --model.
                print(
                    f"run-id {args.run_id} is a run of {run.model_id!r}, not {args.model!r}; "
                    f"resume it with --model {run.model_id}",
                    file=sys.stderr,
                )
                return 2
            run_id = run.id
        else:
            run = DGenRun(model_id=args.model)
            db.add(run)
            db.commit()  # persist the run row immediately so a resume can find it
            run_id = run.id
        print(f"dgen run_id={run_id} model={args.model} max_rounds={args.max_rounds}", flush=True)

        not_run: list[str] = []
        for taxon, common in SPECIES_COMMON.items():
            # Resume: a taxon with any committed iteration for this run is already done — skip it.
            if db.query(DGenIteration).filter_by(run_id=run_id, taxon=taxon).first() is not None:
                print(f"skip {taxon}: already has iterations for run {run_id}", flush=True)
                continue
            rubric = db.query(TraitRubric).filter_by(taxon=taxon).first()
            if rubric is None or not rubric.task_id:
                print(f"skip {taxon}: no TraitRubric/task_id", file=sys.stderr, flush=True)
                continue
            # A rubric this run cannot use is that taxon's failure alone: name it, run the rest.
            try:
                traits = _load_traits(rubric)
                task = db.get(Task, rubric.task_id)
                if task is None:
                    raise ValueError(
                        f"trait rubric {rubric.id} ({taxon!r}): task {rubric.task_id} does not exist"
                    )
            except ValueError as e:
                print(f"ERROR {taxon}: {e}", file=sys.stderr, flush=True)
                not_run.append(taxon)
                continue
            prompt = task.prompt
            score_fn = functools.partial(
                score_glb,
                taxon=taxon,
                prompt=prompt,
                traits=traits,
                capture_multi=capture_multi,
                trait_client=judge_client,
                completeness_client=judge_client,
            )
            summary = refine_loop(
                db,
                run_id=run_id,
                taxon=taxon,
                task_id=rubric.task_id,
                prompt=prompt,
                common=common,
                model_id=args.model,
                traits=traits,
                complete_fn=complete_fn,
                run_fn=_run_fn,
                score_fn=lambda glb, _f=score_fn: _f(glb),
                asset_dir=str(ASSET_DIR),
                max_rounds=args.max_rounds,
            )
            db.commit()  # PER-TAXON commit: a kill only loses the in-progress taxon
            print(f"done {taxon}: {summary}", flush=True)

    if not_run:
        noun = "taxon" if len(not_run) == 1 else "taxa"
        print(f"{len(not_run)} {noun} not run: {', '.join(not_run)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
