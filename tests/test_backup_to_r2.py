"""Retention for the scheduled prod-DB backup: prune by age, never below a floor."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from scripts.backup_to_r2 import to_prune

NOW = datetime(2026, 9, 6, tzinfo=UTC)


def _keys(n_days: list[int]) -> list[tuple[str, datetime]]:
    return [(f"prod-db/arena.{d}.db", NOW - timedelta(days=d)) for d in n_days]


def test_prunes_only_past_the_window():
    got = to_prune(_keys([1, 2, 3, 4, 5, 6, 7, 8, 31, 40]), keep_days=30, now=NOW)
    assert got == ["prod-db/arena.31.db", "prod-db/arena.40.db"]


def test_never_leaves_fewer_than_the_floor():
    """Everything is stale after a month of failed runs; the last seven copies still stay."""
    got = to_prune(_keys([35, 36, 37, 38, 39, 40, 41, 42, 43]), keep_days=30, now=NOW)
    assert got == ["prod-db/arena.42.db", "prod-db/arena.43.db"]


def test_empty_bucket_prunes_nothing():
    assert to_prune([], keep_days=30, now=NOW) == []


# --- main() against an in-memory bucket (tests/_fake_s3.py; no network, no boto3) -------------

import sys  # noqa: E402

import pytest  # noqa: E402

from scripts import backup_to_r2  # noqa: E402
from tests._fake_s3 import FakeS3, install  # noqa: E402


def _stamp(dt: datetime) -> str:
    return f"prod-db/arena.{dt:%Y%m%dT%H%M%SZ}.db"


def _bucket(ages_days: list[float]) -> dict[str, datetime]:
    """Objects named the way the workflow names them, aged `ages_days` before now."""
    now = datetime.now(UTC)
    return {_stamp(now - timedelta(days=a)): now - timedelta(days=a) for a in ages_days}


def _run(monkeypatch, tmp_path, fake: FakeS3, *args: str) -> int:
    db = tmp_path / f"arena.{datetime.now(UTC):%Y%m%dT%H%M%SZ}.db"
    db.write_bytes(b"SQLite format 3\x00" + b"\x00" * 100)
    install(monkeypatch, fake)
    monkeypatch.setattr(sys, "argv", ["backup_to_r2.py", str(db), *args])
    return backup_to_r2.main()


def test_prune_sees_every_page_of_a_truncated_listing(monkeypatch, tmp_path, capsys):
    """S3 returns at most 1000 keys per ListObjectsV2 call, oldest stamps first. Reading only
    the first page counted the floor against the OLDEST copies, so stale copies past the first
    page were never pruned and `kept N copies` reported a fraction of the bucket."""
    old = _bucket([40.5 + i for i in range(10)])
    recent = _bucket([0.5 + i for i in range(7)])
    fake = FakeS3({**old, **recent}, page_size=5)

    assert _run(monkeypatch, tmp_path, fake, "--keep-days", "30") == 0

    assert sorted(fake.deleted) == sorted(old)
    assert fake.list_calls > 1
    assert "kept 8 copies" in capsys.readouterr().out


def test_single_page_listing_still_prunes(monkeypatch, tmp_path, capsys):
    """Positive control: a bucket that fits one page behaves as before."""
    old = _bucket([40.5, 41.5])
    recent = _bucket([0.5 + i for i in range(7)])
    fake = FakeS3({**old, **recent})

    assert _run(monkeypatch, tmp_path, fake) == 0

    assert sorted(fake.deleted) == sorted(old)
    assert fake.list_calls == 1
    assert "kept 8 copies" in capsys.readouterr().out


def test_dry_run_plans_the_prune_the_real_run_makes(monkeypatch, tmp_path, capsys):
    """--dry-run skipped the upload and then planned the prune without it, so at the floor it
    promised to keep a copy the real run deletes (and printed a `kept` count one short)."""
    stale = _bucket([40.5])
    fake = FakeS3({**stale, **_bucket([0.5 + i for i in range(6)])})

    assert _run(monkeypatch, tmp_path, fake, "--dry-run") == 0

    out = capsys.readouterr().out
    assert f"prune {next(iter(stale))}" in out
    assert "kept 7 copies" in out
    assert fake.uploaded == [] and fake.deleted == []


def test_real_run_at_the_floor_prunes_the_stale_copy(monkeypatch, tmp_path, capsys):
    """Positive control for the dry-run test: the same bucket, for real."""
    stale = _bucket([40.5])
    fake = FakeS3({**stale, **_bucket([0.5 + i for i in range(6)])})

    assert _run(monkeypatch, tmp_path, fake) == 0

    assert fake.deleted == list(stale)
    assert len(fake.uploaded) == 1
    assert "kept 7 copies" in capsys.readouterr().out


def test_negative_keep_days_is_refused_before_anything_is_touched(monkeypatch, tmp_path, capsys):
    """`--keep-days -30` put the cutoff 30 days in the FUTURE, so every copy past the floor of
    seven was deleted: a retention window read as a deletion order."""
    fake = FakeS3(_bucket([0.5 + i for i in range(20)]))

    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, fake, "--keep-days", "-30")

    assert exc.value.code == 2  # argparse usage error, not a traceback
    assert "--keep-days" in capsys.readouterr().err
    assert fake.client_kwargs is None and fake.deleted == [] and fake.uploaded == []


def test_zero_keep_days_is_allowed(monkeypatch, tmp_path):
    """Positive control: 0 is a real (aggressive) window: keep only the floor."""
    fake = FakeS3(_bucket([0.5 + i for i in range(10)]))
    assert _run(monkeypatch, tmp_path, fake, "--keep-days", "0") == 0
    assert len(fake.deleted) == 4  # 11 copies with the upload, floor of 7


@pytest.mark.parametrize("kw", [{"keep_days": -1}, {"min_keep": -1}])
def test_to_prune_rejects_negative_windows(kw):
    """A negative `min_keep` sliced from the END (`ordered[-1:]`), so it pruned at most one stale
    key; a negative `keep_days` moved the cutoff into the future."""
    args = {"keep_days": 30, "min_keep": 7, **kw}
    with pytest.raises(ValueError, match=next(iter(kw))):
        to_prune(_keys([35, 36, 37]), now=NOW, **args)


def test_to_prune_min_keep_zero_prunes_every_stale_key():
    """Positive control: no floor at all prunes everything past the window."""
    got = to_prune(_keys([1, 35, 36, 37]), keep_days=30, now=NOW, min_keep=0)
    assert got == ["prod-db/arena.35.db", "prod-db/arena.36.db", "prod-db/arena.37.db"]


class _StuckListing:
    """A listing that says "truncated" but gives no token, or the same token forever."""

    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.calls = 0

    def list_objects_v2(self, **kw):
        self.calls += 1
        page = {
            "IsTruncated": True,
            "Contents": [{"Key": f"prod-db/{self.calls}", "LastModified": NOW}],
        }
        token = self.tokens.pop(0) if self.tokens else "same"
        if token is not None:
            page["NextContinuationToken"] = token
        return page


@pytest.mark.parametrize("tokens", [[None], ["same", "same"]], ids=["no-token", "repeated-token"])
def test_truncated_listing_with_no_way_forward_fails_loud(tokens):
    """Neither a missing token nor a repeated one may loop until the job's 20-minute timeout or
    prune against a partial listing."""
    s3 = _StuckListing(tokens)
    with pytest.raises(RuntimeError, match="truncated"):
        backup_to_r2.list_backups(s3, "bucket")
    assert s3.calls <= 2


def test_non_numeric_keep_days_is_a_usage_error(monkeypatch, tmp_path, capsys):
    fake = FakeS3()
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, fake, "--keep-days", "thirty")
    assert exc.value.code == 2
    assert "whole number of days" in capsys.readouterr().err
    assert fake.client_kwargs is None
