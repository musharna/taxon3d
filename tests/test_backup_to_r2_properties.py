"""Property and edge tests for scripts/backup_to_r2.py: the retention rule, the paged listing,
and main() end to end against an in-memory bucket (tests/_fake_s3.py).

No network, no boto3, no credentials: the fake client is installed as `boto3` in sys.modules.
Every Hypothesis test is derandomized and writes no example database, like
tests/test_property_fuzz.py, so a run is the same run every time.
"""

from __future__ import annotations

import hashlib
import runpy
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scripts import backup_to_r2
from scripts.backup_to_r2 import PREFIX, list_backups, sha256, to_prune
from tests._fake_s3 import ENV, FakeS3, install

SCRIPT = Path(backup_to_r2.__file__)
NOW = datetime(2026, 9, 6, tzinfo=UTC)

PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

# Ages in whole minutes, up to ~90 days: fine enough to put copies on both sides of any cutoff.
ages = st.lists(st.integers(min_value=0, max_value=90 * 24 * 60), max_size=40)


def _dated(minutes: list[int]) -> list[tuple[str, datetime]]:
    return [(f"{PREFIX}k{i}", NOW - timedelta(minutes=m)) for i, m in enumerate(minutes)]


# --- to_prune: the retention rule ---------------------------------------------------------------


@PROPS
@given(ages, st.integers(0, 60), st.integers(0, 12))
def test_to_prune_invariants(minutes, keep_days, min_keep):
    items = _dated(minutes)
    dates = dict(items)
    cutoff = NOW - timedelta(days=keep_days)
    got = to_prune(items, keep_days=keep_days, now=NOW, min_keep=min_keep)
    kept = set(dates) - set(got)

    assert len(got) == len(set(got)) and set(got) <= set(dates)
    # Only stale copies are pruned ...
    assert all(dates[k] < cutoff for k in got)
    # ... the floor holds (or everything is kept when there are fewer than the floor) ...
    assert len(kept) >= min(min_keep, len(items))
    # ... no pruned copy is newer than a kept one ...
    if got and kept:
        assert max(dates[k] for k in got) <= min(dates[k] for k in kept)
    # ... and nothing stale is kept that the floor did not need.
    stale = sum(d < cutoff for d in dates.values())
    assert len(got) == max(0, min(len(items) - min_keep, stale))


@PROPS
@given(st.lists(st.integers(0, 90 * 24 * 60), unique=True, max_size=40), st.randoms())
def test_to_prune_ignores_listing_order(minutes, rnd):
    items = _dated(minutes)
    shuffled = items[:]
    rnd.shuffle(shuffled)
    a = to_prune(items, keep_days=30, now=NOW)
    b = to_prune(shuffled, keep_days=30, now=NOW)
    assert sorted(a) == sorted(b)


@PROPS
@given(ages, st.integers(0, 60))
def test_to_prune_never_drops_below_seven_by_default(minutes, keep_days):
    items = _dated(minutes)
    got = to_prune(items, keep_days=keep_days, now=NOW)
    assert len(items) - len(got) >= min(7, len(items))


def test_copy_exactly_at_the_cutoff_is_kept():
    """`older than keep_days` is strict: a copy exactly keep_days old stays."""
    items = _dated([0] * 7) + [
        ("edge", NOW - timedelta(days=30)),
        ("old", NOW - timedelta(days=30, seconds=1)),
    ]
    assert to_prune(items, keep_days=30, now=NOW) == ["old"]


# --- list_backups: every page, any page size ----------------------------------------------------


@PROPS
@given(st.sets(st.integers(0, 10**6), max_size=60), st.integers(1, 70))
def test_listing_is_the_same_for_any_page_size(stamps, page_size):
    objects = {f"{PREFIX}arena.{s:07d}.db": NOW - timedelta(seconds=s) for s in stamps}
    objects["other/not-a-backup.db"] = NOW  # outside the prefix: never listed, never pruned
    paged = FakeS3(objects, page_size=page_size)
    got = list_backups(paged, "bucket")
    assert got == {k: v for k, v in objects.items() if k.startswith(PREFIX)}
    assert paged.list_calls == max(1, -(-len(stamps) // page_size))


def test_empty_bucket_lists_nothing_in_one_call():
    s3 = FakeS3()
    assert list_backups(s3, "bucket") == {}
    assert s3.list_calls == 1


# --- main(): dry run and real run agree ---------------------------------------------------------


def _db(dirpath: Path) -> Path:
    db = dirpath / f"arena.{datetime.now(UTC):%Y%m%dT%H%M%SZ}.db"
    db.write_bytes(b"SQLite format 3\x00" + b"\x00" * 64)
    return db


def _main(mp, db: Path, fake: FakeS3, *args: str) -> int:
    install(mp, fake)
    mp.setattr(sys, "argv", ["backup_to_r2.py", str(db), *args])
    return backup_to_r2.main()


@PROPS
@given(
    st.lists(st.integers(0, 80), unique=True, max_size=25),
    st.integers(0, 45),
    st.booleans(),
    st.integers(1, 6),
)
def test_dry_run_prints_exactly_the_prune_the_real_run_makes(
    tmp_path_factory, capsys, ages_days, keep_days, rerun, page_size
):
    """Whatever the bucket holds, --dry-run lists the same deletions and the same `kept` count
    as the real run, and changes nothing. Ages sit half a day off any whole-day cutoff, so the
    seconds between the two runs cannot move a copy across it. `rerun` puts this very file in
    the bucket already (a re-run overwrites it, and its LastModified becomes now)."""
    now = datetime.now(UTC)
    objects = {
        f"{PREFIX}arena.{now - timedelta(days=a + 0.5):%Y%m%dT%H%M%SZ}.db": now
        - timedelta(days=a + 0.5)
        for a in ages_days
    }
    db = _db(tmp_path_factory.mktemp("db"))
    if rerun:
        objects[PREFIX + db.name] = now - timedelta(days=90)

    outputs = []
    fakes = []
    for flags in (["--dry-run"], []):
        fake = FakeS3(objects, page_size=page_size)
        with pytest.MonkeyPatch.context() as mp:
            assert _main(mp, db, fake, "--keep-days", str(keep_days), *flags) == 0
        out = capsys.readouterr().out
        outputs.append([ln for ln in out.splitlines() if not ln.startswith("upload ")])
        fakes.append(fake)

    dry, real = fakes
    assert dry.uploaded == [] and dry.deleted == [] and dry.objects == objects
    assert outputs[0] == outputs[1]
    assert [ln.removeprefix("prune ") for ln in outputs[1][:-1]] == real.deleted
    assert outputs[1][-1] == f"kept {len(real.objects)} copies"
    assert PREFIX + db.name in real.objects  # the copy just made is never its own victim


# --- main(): the paths around the listing -------------------------------------------------------


def test_upload_carries_the_digest_and_the_configured_endpoint(monkeypatch, tmp_path, capsys):
    db = _db(tmp_path)
    fake = FakeS3()
    assert _main(monkeypatch, db, fake) == 0

    [(filename, bucket, key, extra)] = fake.uploaded
    digest = hashlib.sha256(db.read_bytes()).hexdigest()
    assert (filename, bucket, key) == (str(db), ENV["BACKUP_S3_BUCKET"], PREFIX + db.name)
    assert extra == {"Metadata": {"sha256": digest}}
    assert fake.client_kwargs == {
        "endpoint_url": ENV["BACKUP_S3_ENDPOINT"],
        "aws_access_key_id": ENV["AWS_ACCESS_KEY_ID"],
        "aws_secret_access_key": ENV["AWS_SECRET_ACCESS_KEY"],
        "region_name": "auto",
    }
    out = capsys.readouterr().out
    assert f"sha256 {digest[:16]}" in out and "kept 1 copies" in out


def test_short_upload_exits_before_pruning(monkeypatch, tmp_path):
    """A size mismatch after upload is fatal and nothing is pruned on the strength of it."""
    fake = FakeS3({f"{PREFIX}arena.old.db": datetime.now(UTC) - timedelta(days=400)})
    fake.size_skew = -1
    with pytest.raises(SystemExit, match="size differs"):
        _main(monkeypatch, _db(tmp_path), fake, "--keep-days", "0")
    assert fake.deleted == [] and fake.list_calls == 0


@pytest.mark.parametrize("content", [None, b""], ids=["missing", "empty"])
def test_missing_or_empty_db_exits_before_boto3(monkeypatch, tmp_path, content):
    db = tmp_path / "arena.x.db"
    if content is not None:
        db.write_bytes(content)
    fake = FakeS3()
    with pytest.raises(SystemExit, match="missing or empty"):
        _main(monkeypatch, db, fake)
    assert fake.client_kwargs is None


def test_directory_is_not_a_db(monkeypatch, tmp_path):
    fake = FakeS3()
    with pytest.raises(SystemExit, match="missing or empty"):
        _main(monkeypatch, tmp_path, fake)


@pytest.mark.parametrize("name", sorted(ENV))
@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_each_secret_unset_or_empty_fails_loud(monkeypatch, tmp_path, name, value):
    """No fallbacks: a missing secret must fail loud, not upload nowhere (module docstring)."""
    fake = FakeS3()
    db = _db(tmp_path)
    install(monkeypatch, fake)
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["backup_to_r2.py", str(db)])
    with pytest.raises(SystemExit, match=f"{name} is not set"):
        backup_to_r2.main()
    assert fake.uploaded == [] and fake.deleted == []


@pytest.mark.parametrize("size", [0, 1, (1 << 20) - 1, 1 << 20, (1 << 20) + 1, 3 * (1 << 20) + 7])
def test_sha256_matches_hashlib_across_chunk_boundaries(tmp_path, size):
    p = tmp_path / "f"
    data = bytes(i % 251 for i in range(size))
    p.write_bytes(data)
    assert sha256(p) == hashlib.sha256(data).hexdigest()


def test_script_entry_point_exits_with_main_status(monkeypatch, tmp_path):
    """`python scripts/backup_to_r2.py ...` (how the workflow runs it) exits 0 on success."""
    install(monkeypatch, FakeS3())
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(_db(tmp_path)), "--dry-run"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code == 0
