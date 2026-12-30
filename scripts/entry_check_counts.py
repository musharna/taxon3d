"""Count the outputs the entry check removed before the public database was built.

The export drops them, so the public site cannot count them itself. Reads the study database
(BIO3D_DB_PATH) and an exported public one, and writes app/data/entry_check.json, which
/coverage shows. Run after each export:

    BIO3D_DB_PATH=<study.db> python -m scripts.entry_check_counts --public-db <public.db>
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import admissibility
from app.input_verify import _input_image
from app.models import Admissibility, Completeness, Generator, ModelOutput, Task

OUT = Path(__file__).resolve().parent.parent / "app" / "data" / "entry_check.json"

# Input photos that show more than one specimen (looked at 2026-12-30: three fly agarics, two
# boletes, a cluster of puffballs). A faithful reconstruction of one fails the check as
# `multiple`, so its failures say more about the photo than about the model.
GROUP_PHOTOS = frozenset(
    {"reference/amanita_ref.jpg", "reference/bolete_ref.jpg", "reference/puffball_ref.jpg"}
)


def entry_check_counts(db: Session, generator_slugs: set[str], task_titles: set[str]) -> dict:
    """Per method: outputs that reached the check and how many failed it. Calibration rows and
    outputs an administrator hid are left out: neither was up for publication."""
    failed_ids = admissibility.non_admitted_output_ids(db)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    counted_ids: set[int] = set()
    rows = db.execute(
        select(ModelOutput, Generator.paradigm)
        .join(Generator, Generator.id == ModelOutput.generator_id)
        .join(Task, Task.id == ModelOutput.task_id)
        .where(
            ModelOutput.is_gold.is_(False),
            ModelOutput.hidden_at.is_(None),
            Generator.slug.in_(generator_slugs),
            Task.title.in_(task_titles),
        )
    )
    for output, paradigm in rows:
        failed = output.id in failed_ids
        counted_ids.add(output.id)
        counts[paradigm]["entered"] += 1
        counts[paradigm]["failed"] += failed
        if _input_image(output) in GROUP_PHOTOS:
            counts[paradigm]["group_photo_entered"] += 1
            counts[paradigm]["group_photo_failed"] += failed
    keys = ("entered", "failed", "group_photo_entered", "group_photo_failed")
    # The newest verdict on a counted output, from both tables the check reads. A re-score of
    # anything else in the study database must not make these numbers look fresher.
    newest = [
        db.scalar(select(func.max(t.computed)).where(t.output_id.in_(counted_ids)))
        for t in (Admissibility, Completeness)
    ]
    checked = max((d for d in newest if d), default=None)
    return {
        "as_of": checked.date().isoformat() if checked else None,
        "methods": {p: {k: counts[p][k] for k in keys} for p in sorted(counts)},
    }


def main() -> None:
    from app.database import SessionLocal

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public-db", required=True, type=Path)
    args = ap.parse_args()
    with sqlite3.connect(f"file:{args.public_db.resolve()}?mode=ro", uri=True) as public:
        slugs = {r[0] for r in public.execute("SELECT slug FROM generator")}
        titles = {r[0] for r in public.execute("SELECT title FROM task")}
    with SessionLocal() as db:
        result = entry_check_counts(db, slugs, titles)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
