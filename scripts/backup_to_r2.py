# scripts/backup_to_r2.py
"""Upload one prod-DB pull to an S3-compatible bucket (Cloudflare R2) and prune old copies.

Prod is one SQLite file on one Fly volume; Fly keeps daily snapshots for 5 days and nothing else
exists off the machine between manual pulls (repo audit 2026-09-06). This is the scheduled copy.
`scripts/pull_prod_db.sh` makes the consistent file (VACUUM INTO); this script only moves it.

Env (all required, no fallbacks — a missing secret must fail loud, not upload nowhere):
  BACKUP_S3_ENDPOINT, BACKUP_S3_BUCKET, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
Usage:
  python scripts/backup_to_r2.py data/prod-pulls/arena.<stamp>.db [--keep-days 30] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

PREFIX = "prod-db/"


def _env(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        sys.exit(f"{name} is not set")
    return v


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_prune(
    keys_with_dates: list[tuple[str, datetime]], *, keep_days: int, now: datetime, min_keep: int = 7
) -> list[str]:
    """Keys older than `keep_days`, but never so many that fewer than `min_keep` copies remain.
    A retention rule that could delete everything is a deletion rule with a delay.

    Raises ValueError on a negative `keep_days` (a cutoff in the future: every copy past the
    floor is "stale") or a negative `min_keep` (a slice from the wrong end, not a floor)."""
    if keep_days < 0:
        raise ValueError(f"keep_days must be >= 0, got {keep_days}")
    if min_keep < 0:
        raise ValueError(f"min_keep must be >= 0, got {min_keep}")
    ordered = sorted(keys_with_dates, key=lambda kd: kd[1], reverse=True)
    cutoff = now - timedelta(days=keep_days)
    return [k for k, d in ordered[min_keep:] if d < cutoff]


def list_backups(s3, bucket: str, prefix: str = PREFIX) -> dict[str, datetime]:
    """Every object under `prefix`, key -> LastModified, across ALL ListObjectsV2 pages.

    One call returns at most 1000 keys, in key order (oldest stamp first), so the first page
    alone would hide the newest copies from the floor and the stale ones past it from pruning."""
    found: dict[str, datetime] = {}
    kwargs = {"Bucket": bucket, "Prefix": prefix}
    while True:
        page = s3.list_objects_v2(**kwargs)
        for o in page.get("Contents", []):
            found[o["Key"]] = o["LastModified"]
        if not page.get("IsTruncated"):
            return found
        token = page.get("NextContinuationToken")
        if not token or token == kwargs.get("ContinuationToken"):
            raise RuntimeError(f"s3://{bucket}/{prefix} listing is truncated with no way forward")
        kwargs["ContinuationToken"] = token


def _days(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number of days: {text!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0 days, got {n}")
    return n


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("db", type=Path)
    ap.add_argument("--keep-days", type=_days, default=30)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.db.is_file() or args.db.stat().st_size == 0:
        sys.exit(f"{args.db} is missing or empty")

    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=_env("BACKUP_S3_ENDPOINT"),
        aws_access_key_id=_env("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=_env("AWS_SECRET_ACCESS_KEY"),
        region_name="auto",
    )
    bucket = _env("BACKUP_S3_BUCKET")
    key = PREFIX + args.db.name
    digest = sha256(args.db)
    print(
        f"upload {args.db} -> s3://{bucket}/{key} ({args.db.stat().st_size} bytes, sha256 {digest[:16]}…)"
    )
    if not args.dry_run:
        s3.upload_file(str(args.db), bucket, key, ExtraArgs={"Metadata": {"sha256": digest}})
        remote_size = s3.head_object(Bucket=bucket, Key=key)["ContentLength"]
        local_size = args.db.stat().st_size
        if remote_size != local_size:
            sys.exit(
                f"uploaded size differs from local size: s3://{bucket}/{key} is "
                f"{remote_size} bytes, {args.db} is {local_size} bytes"
            )

    now = datetime.now(UTC)
    listed = list_backups(s3, bucket)
    if args.dry_run:
        # Plan against the bucket the real run would see: one that already holds this upload.
        listed[key] = now
    doomed = to_prune(list(listed.items()), keep_days=args.keep_days, now=now)
    for k in doomed:
        print(f"prune {k}")
        if not args.dry_run:
            s3.delete_object(Bucket=bucket, Key=k)
    print(f"kept {len(listed) - len(doomed)} copies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
