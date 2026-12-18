"""Correct/assign model_output.license on a DB COPY before public export (idempotent, fail-loud).
NEVER run against the real study DB. Own/LLM/procedural -> CC0; Objaverse -> resolved per-uid
license; space-form CC -> normalized SPDX. The three hard-excludes (xfrog/demeter/agrigen) are
left untouched (stay non-redistributable). crops3d is NOT force-cleared: no source supports the
CC0 the tool once assumed (the Figshare dataset card reads CC-BY-4.0, the Sci Data article
boilerplate reads CC-BY-NC-ND), so it normalizes only and stays gate-excluded pending counsel."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.licensing import normalize_license  # noqa: E402
from app.models import ModelOutput  # noqa: E402
from sqlalchemy import select  # noqa: E402

CC0 = "CC0-1.0"

logger = logging.getLogger(__name__)


def _objaverse_uid(o) -> str | None:
    """The row's Objaverse uid, or None when its meta bag has none. A bag that does not parse, is
    not a JSON object, or holds a uid that is not a string raises ValueError naming the row: that
    uid cannot be looked up, and passing it on crashed the lookup (a list is unhashable)."""
    try:
        meta = json.loads(o.meta_json or "{}")
    except ValueError as e:
        raise ValueError(f"output {o.id}: meta_json is not valid JSON ({e})") from e
    if not isinstance(meta, dict):
        raise ValueError(f"output {o.id}: meta_json is a {type(meta).__name__}, not an object")
    uid = meta.get("objaverse_uid")
    if uid is not None and not isinstance(uid, str):
        raise ValueError(f"output {o.id}: objaverse_uid {uid!r} is not a string")
    return uid or None


def _is_own_cc0(source: str | None) -> bool:
    from app.public_export import HARD_EXCLUDE_SOURCES

    s = source or ""
    if s in HARD_EXCLUDE_SOURCES:
        return False
    return (
        s == "bio3d-arena"
        or s == "commissioned"
        or s == "infinigen"
        or s.startswith(("agentic:", "procedural:"))
    )


def backfill_licenses(db, *, objaverse_license_for: Callable[[str], str | None]) -> dict:
    from app.public_export import HARD_EXCLUDE_SOURCES

    disp: Counter = Counter()
    outs = db.execute(select(ModelOutput).where(ModelOutput.is_gold.is_(False))).scalars().all()
    for o in outs:
        src = o.source or ""
        if src in HARD_EXCLUDE_SOURCES:
            disp["hard_exclude_untouched"] += 1
            continue
        if src == "objaverse":
            # One unreadable bag raised out of this pass over every output, so no row was
            # relabelled. It is that row's failure: logged, counted, its license left as an
            # unresolved uid's is, and the pass goes on.
            try:
                uid = _objaverse_uid(o)
            except ValueError as e:
                logger.error("%s; license left as %r", e, o.license)
                disp["objaverse_unreadable_meta"] += 1
                continue
            code = objaverse_license_for(uid) if uid else None
            norm = normalize_license(code) if code else None
            if norm:
                o.license = norm
                disp[f"objaverse:{norm}"] += 1
            else:
                disp["objaverse_unresolved"] += 1  # stays as-is -> non-allowlisted -> gate excludes
            continue
        if _is_own_cc0(src):
            o.license = CC0
            disp["own_or_llm_or_procedural->CC0"] += 1
            continue
        # everything else (external CC datasets, sketchfab, api:* commercial-model): normalize only
        norm = normalize_license(o.license)
        if norm and norm != o.license:
            o.license = norm
            disp[f"normalized:{norm}"] += 1
    return dict(disp)


def _objaverse_lookup(uids: set[str]) -> Callable[[str], str | None]:
    try:
        import objaverse  # type: ignore
    except ModuleNotFoundError as e:
        # Only objaverse itself missing is "not installed"; an installed package that fails to
        # import (its own dependency missing) propagates as itself instead of a wrong hint.
        if e.name != "objaverse":
            raise
        raise SystemExit(
            "objaverse package not installed; `pip install objaverse` to resolve per-uid licenses"
        ) from e
    anns = objaverse.load_annotations(list(uids))
    return lambda uid: (anns.get(uid) or {}).get("license")


def main() -> int:
    ap = argparse.ArgumentParser(description="Backfill model_output.license on a DB COPY.")
    ap.add_argument("--commit", action="store_true", help="persist changes (default: dry-run)")
    args = ap.parse_args()
    if not config.is_safe_test_db_target(config.DATABASE_URL):
        raise SystemExit(
            "refusing to run against a non-copy DB — is_safe_test_db_target False; use a copy"
        )
    with SessionLocal() as db:
        uids: set[str] = set()
        for o in db.execute(select(ModelOutput).where(ModelOutput.source == "objaverse")).scalars():
            try:
                uid = _objaverse_uid(o)
            except ValueError:
                continue  # the pass below logs and counts this row
            if uid:
                uids.add(uid)
        lookup = _objaverse_lookup(uids) if uids else (lambda uid: None)
        disp = backfill_licenses(db, objaverse_license_for=lookup)
        if args.commit:
            db.commit()
        print(json.dumps({"committed": args.commit, "disposition": disp}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
