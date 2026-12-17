"""Batch organ-structure scorer: populate OrganMetric for every structure-known output.

Iterates ModelOutputs through `structure_service.score_and_store`, which self-gates:
non-procedural / no-declared-record outputs are skipped (N/A, no row), procedural
outputs with a record get an OrganMetric (status scored|no_reference|error). This is
the batch counterpart to the per-output service + the 5-record live smoke
(scripts/smoke_score_structure.py). Pure consumer of the existing tested service —
no AgriGen code here; the scorer is reached via config.RECON_SCORER_URL at run time.

Each output's row is committed as soon as it is written, so an interrupted run keeps
what it scored (re-run with --only-missing to resume) and the SQLite write lock is never
held across a scorer round-trip. An output whose row cannot be stored is counted under
`errors`, logged, and the run moves on to the next output.

Run (needs a live /score_structure — no GT bundle required for this axis):
    BIO3D_RECON_SCORER_URL=http://127.0.0.1:8077 \
      .venv/bin/python scripts/score_structure_batch.py [--only-missing] [--max N]
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from app import config, structure_service  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.dbguard import add_write_target_args, confirm_write_target  # noqa: E402
from app.models import ModelOutput, OrganMetric  # noqa: E402

logger = logging.getLogger(__name__)


def run_batch(db, *, scorer=None, only_missing: bool = False, max_calls: int | None = None) -> dict:
    """Score every structure-known output → upsert OrganMetric. Returns a tally.

    scorer: injectable /score_structure callable (defaults to the live one, which raises
        ScoringDisabled here, before any row is written, when scoring is disabled).
    only_missing: skip outputs that already have an OrganMetric row (resumable).
    max_calls: cap scorer calls this run (chunking); None = no cap.
    """
    if scorer is None:
        if not config.SCORING_ENABLED:
            # The live scorer would raise this for every output, and score_and_store stores
            # each as an 'error' row — over the output's existing score.
            raise structure_service.ScoringDisabled(
                "scoring disabled on this instance (empty BIO3D_RECON_SCORER_URL)"
            )
        scorer = structure_service._default_scorer

    calls = 0

    def counted(record):
        nonlocal calls
        calls += 1
        return scorer(record)

    have_metric = {oid for (oid,) in db.execute(select(OrganMetric.output_id)).all()}
    output_ids = list(db.execute(select(ModelOutput.id).order_by(ModelOutput.id)).scalars())
    tally = {"scored": 0, "no_reference": 0, "errors": 0, "skipped": 0, "skipped_existing": 0}
    for oid in output_ids:
        if only_missing and oid in have_metric:
            tally["skipped_existing"] += 1
            continue
        if max_calls is not None and calls >= max_calls:
            break
        try:
            out = db.get(ModelOutput, oid)
            if out is None:  # deleted since the id list was read
                tally["skipped"] += 1
                continue
            m = structure_service.score_and_store(db, out, scorer=counted)
            status = None if m is None else m.status
            db.commit()
        except Exception:  # noqa: BLE001 — this output's failure; logged, counted, run goes on
            db.rollback()
            logger.exception("output %s: OrganMetric not stored", oid)
            tally["errors"] += 1
            continue
        if status is None:
            tally["skipped"] += 1  # N/A on this axis (non-procedural / no record)
        elif status == "scored":
            tally["scored"] += 1
        elif status == "no_reference":
            tally["no_reference"] += 1
        else:
            tally["errors"] += 1
    return tally


def _non_negative_int(raw: str) -> int:
    import argparse

    try:
        n = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {raw!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {n}")
    return n


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--only-missing", action="store_true", help="skip outputs that already have an OrganMetric"
    )
    ap.add_argument(
        "--max", type=_non_negative_int, default=None, help="cap scorer calls this run (chunking)"
    )
    add_write_target_args(ap)
    args = ap.parse_args()
    confirm_write_target(args, purpose="score structure and store OrganMetric rows")
    if not config.SCORING_ENABLED:
        print(
            "REFUSED: scoring is disabled (BIO3D_RECON_SCORER_URL is empty); every output would "
            "be stored as an error over its existing score. Set it to a live /score_structure.",
            file=sys.stderr,
        )
        return 2
    with SessionLocal() as db:
        res = run_batch(db, only_missing=args.only_missing, max_calls=args.max)
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
