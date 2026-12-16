"""Prune the data/study snapshot pile, without ever dropping the only copy of a vote.

A `PRE-<operation>` snapshot is taken before every destructive step on the study DB, which is
the right habit and the reason more than one incident here was recoverable. Nothing ever removed
them, so the directory reached 60 files and 419 MB.

Age alone must not authorise a deletion. The danger is specific and has happened: on 2026-07-26,
300 votes were found living only in a throwaway audit DB, and 80 more were lost because the copy
was taken with `cp` while a WAL was open. So age only nominates a candidate; what PERMITS
removal is proving the snapshot's votes are already in the live study DB. A snapshot that fails
that check is kept regardless of age, and so is one whose WAL is non-empty — a populated WAL can
hold committed rows the .db file alone does not show, which is exactly how those 80 went missing.
A non-empty rollback journal protects it the same way: a `cp` taken mid-transaction leaves a .db
holding the uncommitted change and a -journal holding the committed pages SQLite rolls back to.

The live DB is read as any reader would read it (WAL included), so a vote a destructive step has
just deleted, and that so far lives only in the live WAL, no longer counts as held by the live DB.

Dry run by default. Nothing is deleted without --apply.

Usage:
    .venv/bin/python scripts/prune_study_snapshots.py                 # report only
    .venv/bin/python scripts/prune_study_snapshots.py --older-than 30 --apply
"""

from __future__ import annotations

import argparse
import datetime as dt
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LIVE_NAME = "arena-study.db"
SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
# The sidecars that, when non-empty, can hold committed state the .db file alone does not show.
UNSETTLED_SUFFIXES = ("-wal", "-journal")


def _uri(path: Path, *, immutable: bool) -> str:
    """A read-only SQLite URI for exactly `path`.

    SQLite percent-decodes a URI and stops the path at `?` or `#`, so the path is encoded by
    `as_uri()`: a raw `snap%41.db` would be read as `snapA.db`. `mode=ro` because a URI's default
    is read-write-create, which would make an empty file of a path that does not exist.
    """
    return f"{path.absolute().as_uri()}?mode=ro" + ("&immutable=1" if immutable else "")


def _votes(path: Path, *, immutable: bool = True) -> set[tuple] | None:
    """Every (session_id, comparison_id) in `path`, or None if it is not a readable study DB.

    Opened read-only, and a snapshot also `immutable=1`: this must not be able to write, and must
    not leave a -wal beside a snapshot it was only supposed to inspect (its WAL and journal are
    judged separately, see UNSETTLED_SUFFIXES). The live DB is opened with immutable=False, so its
    WAL is read: it is being written, and its un-checkpointed commits are part of what it holds.
    The pair is the right key because comparison_id is unique per vote and both values are
    append-only, so it survives the id reassignment a refit performs on derived tables.
    """
    try:
        con = sqlite3.connect(_uri(path, immutable=immutable), uri=True)
    except sqlite3.Error:
        return None
    try:
        return set(con.execute("SELECT session_id, comparison_id FROM vote").fetchall())
    except sqlite3.Error:
        return None  # not a study DB (a CSV, a sidecar, a corrupt file) — never a candidate
    finally:
        con.close()


def _sidecars(snapshot: Path) -> list[Path]:
    return [p for s in SIDECAR_SUFFIXES if (p := snapshot.with_name(snapshot.name + s)).exists()]


def _unsettled(snapshot: Path) -> bool:
    """True if a non-empty WAL or rollback journal sits beside `snapshot`."""
    return any(
        (p := snapshot.with_name(snapshot.name + s)).exists() and p.stat().st_size > 0
        for s in UNSETTLED_SUFFIXES
    )


def prune(study_dir: Path, older_than_days: int = 30, apply: bool = False) -> dict:
    """Report (and with apply=True, delete) snapshots that are safely redundant.

    Returns `removed` / `kept_recent` / `protected` / `unreadable`, so a caller can show what
    was spared and why — a pruner that only reports what it deleted hides its own mistakes —
    and `failed`, (path, reason) pairs for files an OS error stopped it judging or deleting. Such
    an error is scoped to its file: the rest of the directory is still pruned and reported.
    """
    study_dir = Path(study_dir)
    live = study_dir / LIVE_NAME
    live_votes = _votes(live, immutable=False)
    if live_votes is None:
        raise SystemExit(f"refusing to prune: cannot read the live study DB at {live}")
    # By identity, not name: when arena-study.db is a symlink, the file it points at is the live DB.
    live_stat = live.stat()
    live_key = (live_stat.st_dev, live_stat.st_ino)

    cutoff = time.time() - older_than_days * 86400
    out: dict = {
        "removed": [],
        "kept_recent": [],
        "protected": [],
        "unreadable": [],
        "failed": [],
        "freed_bytes": 0,
    }

    for path in sorted(study_dir.iterdir()):
        if not path.is_file() or path.name == LIVE_NAME:
            continue
        if path.name.endswith(SIDECAR_SUFFIXES):
            continue  # handled with the snapshot they belong to, never on their own
        try:
            _judge(path, live_key, live_votes, cutoff, apply, out)
        except OSError as exc:
            out["failed"].append((path, f"{type(exc).__name__}: {exc}"))

    return out


def _judge(path: Path, live_key: tuple, live_votes: set, cutoff: float, apply: bool, out: dict):
    """File `path` under one of `out`'s lists, deleting it if it is redundant and `apply`."""
    st = path.stat()
    if (st.st_dev, st.st_ino) == live_key:
        return
    votes = _votes(path)
    if votes is None:
        out["unreadable"].append(path)
        return
    if st.st_mtime >= cutoff:
        out["kept_recent"].append(path)
        return
    if votes - live_votes or _unsettled(path):
        out["protected"].append(path)
        return

    # Sized BEFORE the unlink: measuring afterwards reports 0, because the files whose bytes are
    # being counted no longer exist. Counted and listed only AFTER it, so a failed unlink is
    # reported as a failure and not as space freed.
    sidecars = _sidecars(path)
    size = st.st_size + sum(s.stat().st_size for s in sidecars)
    if apply:
        for side in sidecars:
            side.unlink()
        path.unlink()
    out["freed_bytes"] += size
    out["removed"].append(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prune redundant data/study snapshots, keeping any that hold a unique vote."
    )
    parser.add_argument(
        "--study-dir", default="data/study", help="directory holding arena-study.db"
    )
    parser.add_argument(
        "--older-than", type=int, default=30, help="only consider snapshots older than N days"
    )
    parser.add_argument("--apply", action="store_true", help="actually delete (default: report)")
    args = parser.parse_args(argv)

    result = prune(Path(args.study_dir), older_than_days=args.older_than, apply=args.apply)

    freed = result["freed_bytes"] / 1e6
    verb = "removed" if args.apply else "would remove"
    for path in result["removed"]:
        stamp = dt.datetime.fromtimestamp(path.stat().st_mtime) if path.exists() else None
        print(f"  {verb}: {path.name}" + (f"  ({stamp:%Y-%m-%d})" if stamp else ""))
    for path in result["protected"]:
        print(f"  KEPT (holds votes the live DB lacks, or a non-empty WAL/journal): {path.name}")
    for path, reason in result["failed"]:
        print(f"  FAILED: {path.name}: {reason}")

    print(
        f"\n{verb} {len(result['removed'])} snapshot(s), {freed:.0f} MB; "
        f"kept {len(result['kept_recent'])} recent, "
        f"{len(result['protected'])} protected, "
        f"{len(result['unreadable'])} not a database"
        + (f", {len(result['failed'])} failed" if result["failed"] else "")
    )
    if not args.apply and result["removed"]:
        print("dry run — nothing deleted. Re-run with --apply.")
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
