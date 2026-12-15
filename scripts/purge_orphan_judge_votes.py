#!/usr/bin/env python3
"""Delete JudgeVote rows whose referenced ModelOutput no longer exists.

Why these exist
---------------
SQLite does not enforce foreign keys unless ``PRAGMA foreign_keys=ON`` is set per
connection. When these rows were made, this app's connect listener did not set it, so the
FKs were DECLARED BUT NOT ENFORCED and removing the 12 cube-only agentic outputs (task #90)
silently orphaned the judge votes that referenced them — 47 rows, found by the 2026-07-26
pre-launch audit via ``PRAGMA foreign_key_check``.

Scope of this script — remediation, NOT the cause
-------------------------------------------------
This deletes the orphans. The cause is fixed separately: the connect listener in
``app/database.py`` now sets ``foreign_keys=ON``. Enforcement is per connection and
checked only at write time, so a database written by the sqlite3 CLI, another tool or an
older build can still arrive with orphans; this script is for those.

Impact of leaving them
----------------------
Latent, not live: every ``/models/<slug>`` page and every board renders 200 with the
orphans present. But they are the same class as the dangling ``calibration_pair`` rows
that WERE a latent 500 in the 2026-06-29 audit, and they silently drop 47 judge votes
from the Bradley-Terry fit.

Usage
-----
    python scripts/purge_orphan_judge_votes.py             # dry run
    python scripts/purge_orphan_judge_votes.py --apply     # delete

Snapshot the DB first when pointing this at study.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import ColumnElement, delete, exists, or_, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.database import SessionLocal, init_db  # noqa: E402
from app.models import JudgeVote, ModelOutput  # noqa: E402


def _orphaned() -> ColumnElement[bool]:
    """True for a judge_vote whose A or B output id has no model_output row.

    NOT EXISTS rather than NOT IN so a NULL on either side (only possible in a DB written
    outside this schema) counts as missing instead of silently matching nothing.
    """

    def missing(col) -> ColumnElement[bool]:  # noqa: ANN001
        return ~exists().where(ModelOutput.id == col)

    return or_(missing(JudgeVote.output_a_id), missing(JudgeVote.output_b_id))


def orphan_judge_vote_ids(db: Session) -> list[int]:
    """Ids of JudgeVote rows referencing an output id that is absent from model_output,
    in id order.

    Checks BOTH sides of the comparison — a vote is orphaned if either side is gone.
    """
    return list(db.scalars(select(JudgeVote.id).where(_orphaned()).order_by(JudgeVote.id)))


def purge(db: Session, *, apply: bool) -> dict:
    """Count orphaned judge votes and, with ``apply``, delete them and commit.

    ``orphans`` is how many were found; ``deleted`` is how many rows the DELETE removed.
    The delete is one statement on the same predicate rather than ``id IN (<every orphan
    id>)``, so it binds no per-row parameters: an id list longer than the driver's
    bind-parameter limit (SQLite 32,766; psycopg 65,535) made --apply fail outright.
    """
    ids = orphan_judge_vote_ids(db)
    deleted = 0
    if apply and ids:
        res = db.execute(
            delete(JudgeVote).where(_orphaned()),
            execution_options={"synchronize_session": "fetch"},
        )
        deleted = res.rowcount
        db.commit()
    return {"orphans": len(ids), "deleted": deleted}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true", help="delete (default: dry run)")
    args = ap.parse_args(argv)

    init_db()
    with SessionLocal() as db:
        before = len(list(db.execute(select(JudgeVote.id))))
        res = purge(db, apply=args.apply)
        after = len(list(db.execute(select(JudgeVote.id))))

    print(f"judge_vote rows: {before} -> {after}")
    print(f"  orphaned : {res['orphans']}")
    print(f"  deleted  : {res['deleted']}")
    print("APPLIED" if args.apply else "DRY RUN (pass --apply to delete)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
