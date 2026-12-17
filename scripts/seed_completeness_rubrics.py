# scripts/seed_completeness_rubrics.py
"""Ensure a minimal TraitRubric exists for every task whose taxon has an authored organ
inventory, so the organism-level completeness scorer (which gates on TraitRubric existence,
enumerate_completeness_work) can reach it. This is the completeness SCOPE gate, not the Mode-C
morphology rubric: the row carries only (task_id, taxon) — traits_json stays '[]' (completeness
never reads it). Idempotent: an existing rubric for a task is left untouched. init_db() first so
a study DB predating any new column self-heals. Run on a study COPY, then promote.

Taxon = the binomial before the em dash in the task title (matches ORGAN_INVENTORY keys). A task
whose taxon has no inventory is skipped and reported — completeness does not apply to it. A task
whose existing rubric names another taxon is left untouched and reported apart from "existing":
completeness reads the rubric's taxon, so that task is out of scope or scored against another
organism's inventory until someone fixes the row."""

from __future__ import annotations

import argparse
import sys

# bootstrap: allow `python scripts/<name>.py` without PYTHONPATH (repo root on sys.path)
import sys as _sys
import pathlib as _pl

_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent))

from app.database import SessionLocal, init_db
from app.dbguard import add_write_target_args, confirm_write_target
from app.organ_inventory import inventory_for


def taxon_for_task_title(title: str) -> str:
    """'Lycoperdon perlatum — single-image → 3D reconstruction' -> 'Lycoperdon perlatum'."""
    return title.split("—")[0].strip()


# The widest integer key any engine here stores (SQLite INTEGER, Postgres BIGINT). An id outside
# it names no row, and SQLite raises OverflowError on it instead of finding nothing.
_ID_MIN, _ID_MAX = -(2**63), 2**63 - 1


def parse_task_ids(value: str) -> list[int]:
    """'3, 1,3' -> [1, 3]: the distinct ids, sorted; blanks between commas are ignored.
    Raises ValueError naming the first piece that is not an integer."""
    ids = set()
    for piece in value.split(","):
        piece = piece.strip()
        if not piece:
            continue
        try:
            ids.add(int(piece))
        except ValueError:
            raise ValueError(
                f"--tasks takes comma-separated integer task ids; {piece!r} is not one"
            ) from None
    return sorted(ids)


def seed_scope_rubrics(db, task_ids: list[int]) -> dict:
    """For each distinct task id, in first-seen order: resolve its taxon, and if that taxon has an
    organ inventory but the task has no TraitRubric yet, create a minimal one. Returns a
    skip-and-report summary; an id that names no task (including one no integer key can hold) is
    reported under "missing_task", and an existing rubric of another taxon under
    "existing_other_taxon" as (task_id, title taxon, rubric taxon). Caller commits."""
    from app.models import Task, TraitRubric

    seeded, existing, other_taxon, skipped_no_inventory, missing = [], [], [], [], []
    for tid in dict.fromkeys(task_ids):
        if not _ID_MIN <= tid <= _ID_MAX:
            missing.append(tid)
            continue
        task = db.get(Task, tid)
        if task is None:
            missing.append(tid)
            continue
        taxon = taxon_for_task_title(task.title)
        if inventory_for(taxon) is None:
            skipped_no_inventory.append((tid, taxon))
            continue
        # the same lookup completeness.enumerate_completeness_work makes, so "existing" means
        # completeness will read this task under this taxon
        rubric = db.query(TraitRubric).filter_by(task_id=tid).first()
        if rubric is not None:
            if rubric.taxon == taxon:
                existing.append((tid, taxon))
            else:
                other_taxon.append((tid, taxon, rubric.taxon))
            continue
        db.add(TraitRubric(task_id=tid, taxon=taxon))  # traits_json defaults to '[]'
        # SessionLocal does not autoflush: without this, a later lookup for the same task in this
        # session (a second call before the caller commits) cannot see the row and adds another
        db.flush()
        seeded.append((tid, taxon))
    return {
        "seeded": seeded,
        "existing": existing,
        "existing_other_taxon": other_taxon,
        "skipped_no_inventory": skipped_no_inventory,
        "missing_task": missing,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Seed minimal completeness-scope TraitRubrics.")
    ap.add_argument(
        "--tasks",
        default="",
        help="comma task ids (default: all tasks whose taxon has an organ inventory)",
    )
    add_write_target_args(ap)
    args = ap.parse_args()
    task_ids = None
    if args.tasks:
        # validated before confirm_write_target and init_db, so a typo touches no database
        try:
            task_ids = parse_task_ids(args.tasks)
        except ValueError as e:
            ap.error(str(e))
    confirm_write_target(args, purpose="seed completeness-scope TraitRubric rows")
    init_db()
    with SessionLocal() as db:
        from app.models import Task

        if task_ids is None:
            # default: every task whose title-binomial resolves to an authored inventory
            task_ids = [
                t.id
                for t in db.query(Task).all()
                if inventory_for(taxon_for_task_title(t.title)) is not None
            ]
        summary = seed_scope_rubrics(db, task_ids)
        db.commit()
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
