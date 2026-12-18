"""Robust operational runner for the VLM calibration study (calibration-only scope).

Two phases, run as SEPARATE invocations so the browser is gone during the long
API phase (the render-heavy chromium is the memory/availability-sensitive part;
the judge phase is pure network):

    python scripts/archive/run_calibration_study.py render           # pre-render all ladder sheets
    python scripts/archive/run_calibration_study.py judge [--max N]  # judge from cache, NO browser

Both phases are idempotent/resumable: renders skip cached sheets that are still current
with their mesh (`judge_render.sheet_is_current`: non-empty and no older than the GLB);
judge reads only such sheets and skips swap-group/order rows already in JudgeVote.
A missing, empty or stale sheet fails that pair only; re-run the render phase. Run the
judge phase in bounded chunks (--max ~120) if the host reaps long-lived background jobs —
each vote is committed immediately, so re-running resumes cleanly.

Scope is the calibration ladder only (each CalibrationPair × all view conditions),
via judge_vlm's calibration_only path — NOT the full pairwise grid.

Env: BIO3D_DATA_DIR (assets), BIO3D_DB_PATH (DB), ANTHROPIC_API_KEY (judge phase).
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

# scripts/archive/<this file> -> the repo root, so `app` and `scripts` import on a direct run.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sqlalchemy import select  # noqa: E402

from app import config, judge, judge_render  # noqa: E402
from app.models import CalibrationPair, ModelOutput  # noqa: E402
from scripts import judge_vlm  # noqa: E402


def _ladder_sheets(db) -> list[tuple[int, str]]:
    """Every (output_id, condition) the calibration ladder will need."""
    need: set[tuple[int, str]] = set()
    for cp in db.execute(select(CalibrationPair)).scalars():
        for oid in (cp.output_a_id, cp.output_b_id):
            for cond in judge_render.CONDITIONS:
                need.add((oid, cond))
    return sorted(need)


def _sheet_problem(db, output_id: int, condition: str) -> str | None:
    """None when the cached sheet can be used as is; otherwise why it cannot.

    Uses the same currency rule as `judge_render.render_contact_sheets`, so the render
    phase's to-do list and the judge phase's reads agree with what the renderer would skip.
    """
    path = Path(config.ASSET_DIR) / judge_render.contact_sheet_path(output_id, condition)
    if not path.exists():
        return f"sheet not pre-rendered (run render phase first): {path}"
    out = db.get(ModelOutput, output_id)
    if out is None:
        return f"ModelOutput {output_id} not found for sheet {path}"
    if not judge_render.sheet_is_current(path, Path(config.ASSET_DIR) / out.asset_path):
        return f"sheet empty or stale against its mesh (run render phase first): {path}"
    return None


def phase_render() -> int:
    from app.database import SessionLocal
    from scripts.judge_capture import browser_capture_multi_factory

    with SessionLocal() as db:
        need = _ladder_sheets(db)
        todo = [(oid, cond) for oid, cond in need if _sheet_problem(db, oid, cond) is not None]
        print(f"ladder sheets: {len(need)} needed, {len(todo)} to render", flush=True)
        if not todo:
            print("all sheets cached", flush=True)
            return 0
        capture_multi = browser_capture_multi_factory()
        done = errors = 0
        for oid, cond in todo:
            try:
                res = judge_render.render_contact_sheets(
                    db, [oid], cond, capture_multi=capture_multi
                )
            except Exception as e:  # noqa: BLE001 — best-effort; resume re-renders the gap
                res = {"failures": [{"oid": oid, "error": f"{type(e).__name__}: {e}"}]}
            # render_contact_sheets records a failed capture and returns; it does not raise.
            if res["failures"]:
                errors += 1
                for f in res["failures"]:
                    print(
                        f"render error oid={oid} cond={cond}: {f['error']}",
                        file=sys.stderr,
                        flush=True,
                    )
            else:
                done += 1
        print(f"RENDER DONE rendered={done} errors={errors}", flush=True)
    return 0


def phase_judge(max_votes: int | None) -> int:
    import anthropic

    from app.database import SessionLocal

    client = anthropic.Anthropic()

    def judge_fn(species, prompt, cname, cdesc, a_b64, b_b64):
        return judge.judge_pair(
            client,
            species=species,
            prompt=prompt,
            criterion_name=cname,
            criterion_desc=cdesc,
            sheet_a_b64=a_b64,
            sheet_b_b64=b_b64,
        )

    with SessionLocal() as db:

        def cache_only_sheet_b64(output_id: int, condition: str) -> str:
            # Raising here fails this pair only: run_batch counts it and moves on.
            problem = _sheet_problem(db, output_id, condition)
            if problem is not None:
                raise FileNotFoundError(problem)
            path = Path(config.ASSET_DIR) / judge_render.contact_sheet_path(output_id, condition)
            return base64.b64encode(path.read_bytes()).decode()

        res = judge_vlm.run_batch(
            db,
            judge_fn=judge_fn,
            sheet_b64=cache_only_sheet_b64,
            calibration_only=True,
            max_votes=max_votes,
        )
    print("JUDGE RESULT:", res, flush=True)
    return 0


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("render", "judge"))
    ap.add_argument("--max", type=int, default=None, help="judge: cap votes written this run")
    args = ap.parse_args()
    return phase_render() if args.phase == "render" else phase_judge(args.max)


if __name__ == "__main__":
    raise SystemExit(main())
