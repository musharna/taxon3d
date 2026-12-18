"""Mode-C trait-judge batch driver: enumerate rubric'd outputs, render a multi-view
contact sheet per output, VLM-check it against the taxon rubric, persist TraitVerdicts.

Resumable (skips (output_id, trait_key, judge_model) rows already in TraitVerdict) and
capped (--max outputs). enumerate_work/run_batch are import-testable with an injected
check_fn + sheet_b64; main() wires the real Playwright renderer + Anthropic client.
Mirrors scripts/judge_vlm.py."""

from __future__ import annotations

import base64
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from app import judge, judge_render  # noqa: E402
from app.models import (  # noqa: E402
    Task,
    TraitRubric,
    TraitVerdict,
)
from app.sourcing import is_reference_scan, untextured_flag  # noqa: E402

logger = logging.getLogger(__name__)

GRID_CONDITION = "multi4"
JUDGE_MODEL = judge.JUDGE_MODEL


def _malformed_traits(traits) -> str | None:
    """Why a parsed, non-empty traits_json cannot be judged, or None when it can. A verdict
    row needs each trait's `key` and `trait_class` as strings (TraitVerdict.trait_key and
    .trait_class); run_batch and the dry-run read `key` from every trait."""
    if not isinstance(traits, list):
        return f"traits_json is a {type(traits).__name__}, not a list of traits"
    for i, t in enumerate(traits):
        if not isinstance(t, dict):
            return f"trait {i} is a {type(t).__name__}, not an object"
        for field in ("key", "trait_class"):
            if not isinstance(t.get(field), str):
                return f"trait {i} has no string {field!r}"
    return None


def _rubric_traits(rubric) -> list[dict]:
    """The rubric's traits, or [] for a rubric with none or one that cannot be read.

    An unreadable rubric is that one task's failure, so it is logged at ERROR naming the rubric
    and its task is left out of this run; raising here (or in run_batch, which used to hit the
    bad trait outside its per-output try) ended the whole batch over one row."""
    try:
        traits = json.loads(rubric.traits_json or "[]")
    except ValueError as e:
        why = f"traits_json is not valid JSON ({e})"
    else:
        if not traits:  # [] and the factories' {}: nothing to judge, not a corrupt row
            return []
        why = _malformed_traits(traits)
        if why is None:
            return traits
    logger.error(
        "trait rubric %s (%r, task %s): %s; its outputs are not judged until it is repaired",
        rubric.id,
        rubric.taxon,
        rubric.task_id,
        why,
    )
    return []


def enumerate_work(db, task_ids) -> list[dict]:
    """One work row per (output, rubric) for non-gold, non-reference-scan, non-untextured
    outputs of tasks that HAVE a TraitRubric. Each row carries everything check_fn needs:
    output_id, task_id, rubric_id, species (taxon), prompt, traits (parsed rubric list).
    A task named more than once is queued once; a rubric that cannot be read is logged and
    its task left out (see _rubric_traits)."""
    items: list[dict] = []
    for tid in dict.fromkeys(task_ids):
        rubric = db.execute(select(TraitRubric).where(TraitRubric.task_id == tid)).scalars().first()
        if rubric is None:
            continue
        task = db.get(Task, tid)
        if task is None:
            continue
        traits = _rubric_traits(rubric)
        if not traits:
            continue
        for out in task.outputs:
            if out.is_gold:
                continue
            # untextured_flag is None for an unreadable meta_json: logged, not queued
            if is_reference_scan(out.source) or untextured_flag(out) is not False:
                continue
            items.append(
                {
                    "output_id": out.id,
                    "task_id": tid,
                    "rubric_id": rubric.id,
                    "species": rubric.taxon,
                    "prompt": task.prompt,
                    "traits": traits,
                }
            )
    return items


def existing_keys(db) -> set:
    """(output_id, trait_key, judge_model) tuples already persisted."""
    return {
        (v.output_id, v.trait_key, v.judge_model)
        for v in db.execute(select(TraitVerdict)).scalars()
    }


def run_batch(
    db,
    *,
    check_fn,
    sheet_b64,
    work=None,
    task_ids=None,
    judge_model: str = JUDGE_MODEL,
    max_outputs: int | None = None,
) -> dict:
    """For each work output, call check_fn(species, prompt, sheet_b64(output_id), traits) and
    persist one TraitVerdict per returned trait (skipping (output_id, trait_key, judge_model)
    already stored). Per-output commit; counts written/skipped/errors. Outputs whose sheet
    fails to render (sheet_b64 raises) are counted as errors and skipped, not crashed on.

    max_outputs caps the outputs sent to check_fn (the paid call), whatever the call returned:
    an output whose answer recorded nothing new, or failed to parse, was still paid for. An
    output whose sheet failed to render made no call and does not count. `written` counts only
    rows that were committed."""
    if work is None:
        work = enumerate_work(db, task_ids or [])
    seen = existing_keys(db)
    written = skipped = errors = 0
    outputs_done = 0
    for item in work:
        if max_outputs is not None and outputs_done >= max_outputs:
            break
        oid = item["output_id"]
        # Skip BEFORE the paid call: one check_fn covers ALL traits of an output, so if every
        # (output_id, trait_key, judge_model) is already stored there is nothing to gain from
        # rendering the sheet + calling the VLM. Avoids re-spend on full re-runs.
        trait_keys = [t["key"] for t in item["traits"]]
        if trait_keys and all((oid, tk, judge_model) in seen for tk in trait_keys):
            skipped += len(trait_keys)
            continue
        try:
            b64 = sheet_b64(oid)
            outputs_done += 1  # counted before the call: a call that then raises was still made
            results = check_fn(item["species"], item["prompt"], b64, item["traits"])
            # Staged, and folded into `seen`/`written` only once the commit lands: a bad row
            # part-way through, or a commit that loses a race on uq_trait_verdict, rolls the
            # whole output back, and none of its rows were stored.
            staged: set = set()
            skipped_here = 0
            for r in results:
                key = (oid, r["trait_key"], judge_model)
                if key in seen or key in staged:
                    skipped_here += 1
                    continue
                db.add(
                    TraitVerdict(
                        output_id=oid,
                        rubric_id=item["rubric_id"],
                        trait_key=r["trait_key"],
                        trait_class=r["trait_class"],
                        verdict=r["verdict"],
                        rationale=r.get("rationale", ""),
                        judge_model=judge_model,
                    )
                )
                staged.add(key)
            db.commit()
            seen |= staged
            written += len(staged)
            skipped += skipped_here
        except Exception as e:  # noqa: BLE001 — best-effort batch: count + continue
            db.rollback()
            errors += 1
            print(f"trait-judge error on output {oid}: {e}", file=sys.stderr)
    return {"written": written, "skipped": skipped, "errors": errors}


def _real_sheet_b64_factory(db, capture_multi):
    """Render-on-demand multi4 contact-sheet provider for production runs."""

    def sheet_b64(output_id: int) -> str:
        res = judge_render.render_contact_sheets(
            db, [output_id], GRID_CONDITION, capture_multi=capture_multi
        )
        from app import config

        # A failed re-render leaves the previous sheet on disk, a picture of the mesh before
        # its last rewrite, so this output's failure is checked first, not the file.
        detail = next((f["error"] for f in res["failures"] if f["oid"] == output_id), None)
        path = Path(config.ASSET_DIR) / judge_render.contact_sheet_path(output_id, GRID_CONDITION)
        if detail is None and not (path.exists() and path.stat().st_size > 0):
            detail = "no sheet written"
        if detail is not None:
            raise RuntimeError(f"render failed for output {output_id}: {detail}")
        return base64.b64encode(path.read_bytes()).decode()

    return sheet_b64


def main() -> int:
    import argparse

    from app.database import SessionLocal

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tasks", default="", help="comma task ids to judge (default: all with rubric)"
    )
    ap.add_argument("--max", type=int, default=None, help="cap outputs judged this run")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print the uncovered (output, trait) call count and exit (no API/browser)",
    )
    args = ap.parse_args()

    with SessionLocal() as db:
        if args.tasks.strip():
            task_ids = [int(x) for x in args.tasks.split(",") if x.strip()]
        else:
            task_ids = [r.task_id for r in db.execute(select(TraitRubric)).scalars() if r.task_id]
        work = enumerate_work(db, task_ids)
        seen = existing_keys(db)
        uncovered_traits = sum(
            1
            for w in work
            for t in w["traits"]
            if (w["output_id"], t["key"], JUDGE_MODEL) not in seen
        )
        # One check_fn call covers every trait of an output, and fully-covered outputs are
        # skipped before that call — so real API spend == outputs with >=1 uncovered trait.
        outputs_needing_call = sum(
            1
            for w in work
            if any((w["output_id"], t["key"], JUDGE_MODEL) not in seen for t in w["traits"])
        )
        print(
            f"trait-judge scope: tasks={task_ids} → {len(work)} outputs; "
            f"{outputs_needing_call} outputs need a call (≈ API calls); "
            f"{uncovered_traits} uncovered (output,trait) verdict rows"
        )
        if args.dry_run:
            return 0

    from app import traits as traits_mod
    from app.llm import anthropic_client
    from scripts.judge_capture import browser_capture_multi_factory

    client = anthropic_client()

    def check_fn(species, prompt, sheet_b64, rubric_traits):
        return traits_mod.check_traits(
            client, species=species, prompt=prompt, sheet_b64=sheet_b64, traits=rubric_traits
        )

    with SessionLocal() as db:
        capture_multi = browser_capture_multi_factory()
        sheet_b64 = _real_sheet_b64_factory(db, capture_multi)
        res = run_batch(
            db,
            check_fn=check_fn,
            sheet_b64=sheet_b64,
            work=work,
            max_outputs=args.max,
        )
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
