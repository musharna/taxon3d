"""Pruning the data/study snapshot pile without ever dropping the only copy of a vote.

`data/study` accumulates a `PRE-<operation>` snapshot before every destructive step, which is
the right habit — but it reached 60 files and 419 MB, and nothing ever removed them. The risk in
automating that removal is specific and has happened here: on 2026-07-26, 300 votes were found
living only in a throwaway audit DB, and 80 more were lost because the copy was taken with `cp`
while a WAL was open.

So the guard is not "is this file old" but "does this file hold a vote the live study DB does
not". Age only selects candidates; the subset check is what permits deletion, and a snapshot
that fails it is kept no matter how old.
"""

from __future__ import annotations

import sqlite3

import pytest

from scripts import prune_study_snapshots as prune


def _db(path, votes):
    """A minimal stand-in for a study DB: just the table the pruner reads."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE vote (session_id TEXT, comparison_id INTEGER)")
    con.executemany("INSERT INTO vote VALUES (?, ?)", votes)
    con.commit()
    con.close()


def _age(path, days):
    """Backdate a file so the age window can be exercised without waiting."""
    import os
    import time

    t = time.time() - days * 86400
    os.utime(path, (t, t))


@pytest.fixture
def study(tmp_path):
    live = tmp_path / "arena-study.db"
    _db(live, [("s1", 1), ("s1", 2), ("s2", 3)])
    return tmp_path


def test_a_subset_snapshot_past_the_window_is_removed(study):
    old = study / "arena-study.PRE-THING-20260101_000000.db"
    _db(old, [("s1", 1)])  # strictly fewer votes than live
    _age(old, 90)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert not old.exists()
    assert [p.name for p in result["removed"]] == [old.name]


def test_the_reclaimed_size_is_measured_before_the_files_are_gone(study):
    """The first version summed the sizes of the removed paths AFTER unlinking them, so a real
    run that cleared 33 snapshots and 170 MB reported '0 MB'."""
    old = study / "arena-study.PRE-THING-20260101_000000.db"
    _db(old, [("s1", 1)])
    _age(old, 90)
    size = old.stat().st_size
    assert size > 0

    result = prune.prune(study, older_than_days=30, apply=True)

    assert not old.exists()
    assert result["freed_bytes"] == size


def test_a_snapshot_holding_a_vote_the_live_db_lacks_is_kept(study):
    """The whole point. This one is older than any window and still must survive."""
    rogue = study / "arena-study.PRE-ROGUE-20260101_000000.db"
    _db(rogue, [("s1", 1), ("s9", 999)])  # 999 exists nowhere else
    _age(rogue, 90)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert rogue.exists(), "deleted the only copy of a vote"
    assert [p.name for p in result["protected"]] == [rogue.name]
    assert result["removed"] == []


def test_the_live_database_is_never_a_candidate(study):
    live = study / "arena-study.db"
    _age(live, 900)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert live.exists()
    assert live not in result["removed"]


def test_a_dry_run_removes_nothing(study):
    old = study / "arena-study.PRE-THING-20260101_000000.db"
    _db(old, [("s1", 1)])
    _age(old, 90)

    result = prune.prune(study, older_than_days=30, apply=False)

    assert old.exists(), "dry run deleted a file"
    assert [p.name for p in result["removed"]] == [old.name], "dry run must still report it"


def test_a_snapshot_inside_the_window_is_kept(study):
    recent = study / "arena-study.PRE-RECENT-20260826_000000.db"
    _db(recent, [("s1", 1)])
    _age(recent, 3)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert recent.exists()
    assert result["removed"] == []


def test_a_file_that_is_not_a_database_is_left_alone(study):
    stray = study / "calibration_labels.csv"
    stray.write_text("a,b\n1,2\n")
    _age(stray, 90)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert stray.exists(), "removed a file it could not read as a DB"
    assert stray in result["unreadable"]


def test_sidecars_go_with_the_snapshot_they_belong_to(study):
    old = study / "arena-study.PRE-THING-20260101_000000.db"
    _db(old, [("s1", 1)])
    wal = study / "arena-study.PRE-THING-20260101_000000.db-wal"
    shm = study / "arena-study.PRE-THING-20260101_000000.db-shm"
    wal.write_bytes(b"")
    shm.write_bytes(b"\0" * 32768)
    for p in (old, wal, shm):
        _age(p, 90)

    prune.prune(study, older_than_days=30, apply=True)

    assert not wal.exists() and not shm.exists(), "orphaned a sidecar"


def test_a_non_empty_wal_protects_its_snapshot(study):
    """A populated WAL may hold committed data the .db file alone does not show — reading the
    snapshot immutable would not see it, so the subset check cannot be trusted here. This is the
    exact shape of the 2026-07-26 loss, so it is refused rather than reasoned about."""
    old = study / "arena-study.PRE-WAL-20260101_000000.db"
    _db(old, [("s1", 1)])
    wal = study / "arena-study.PRE-WAL-20260101_000000.db-wal"
    wal.write_bytes(b"\0" * 4096)
    for p in (old, wal):
        _age(p, 90)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert old.exists() and wal.exists()
    assert old in result["protected"]


# --- 2026-12-15 review: the file read must be the file deleted, and must be read as committed --


def _names(paths):
    return sorted(p.name for p in paths)


def test_a_percent_escape_in_a_name_is_not_decoded_into_another_file(study):
    """The DB was opened as `f"file:{path}?immutable=1"`, and SQLite percent-decodes a URI, so
    `snap%41.db` was read as `snapA.db`. With a redundant `snapA.db` beside it, the pruner proved
    the wrong file redundant and deleted the right one: the only copy of vote 999."""
    decoy = study / "arena-study.PRE-snapA.db"
    _db(decoy, [("s1", 1)])
    unique = study / "arena-study.PRE-snap%41.db"
    _db(unique, [("s9", 999)])
    for p in (decoy, unique):
        _age(p, 90)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert unique.exists(), "deleted the only copy of a vote after reading a different file"
    assert _names(result["protected"]) == [unique.name]
    # positive control: the genuinely redundant neighbour is still pruned
    assert not decoy.exists()
    assert _names(result["removed"]) == [decoy.name]


@pytest.mark.parametrize("mark", ["#", "?"])
def test_a_uri_delimiter_in_a_name_reads_that_file_and_creates_nothing(study, mark):
    """`#` or `?` in a name cut the URI short: `snap#x.db` was opened as `snap`, which the
    default `mode=rwc` then CREATED as an empty file in data/study, and the snapshot itself was
    reported as 'not a database'."""
    unique = study / f"arena-study.PRE-snap{mark}x.db"
    _db(unique, [("s9", 999)])
    redundant = study / f"arena-study.PRE-old{mark}y.db"
    _db(redundant, [("s1", 2)])
    for p in (unique, redundant):
        _age(p, 90)
    before = set(study.iterdir())

    result = prune.prune(study, older_than_days=30, apply=True)

    assert set(study.iterdir()) == before - {redundant}, "created or lost a file"
    assert _names(result["protected"]) == [unique.name]
    assert _names(result["removed"]) == [redundant.name]
    assert result["unreadable"] == []


def test_a_name_that_is_not_utf8_is_judged_like_any_other(study):
    """Linux names are bytes; one that is not UTF-8 reaches Python as a lone surrogate, which the
    `str` URI could not encode for SQLite at all."""
    import os

    unique = study / os.fsdecode(b"arena-study.PRE-\xff.db")
    _db(unique, [("s9", 999)])
    _age(unique, 90)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert unique.exists()
    assert result["protected"] == [unique]


def test_a_missing_live_db_is_refused_without_creating_one(tmp_path):
    """`immutable=1` without `mode=ro` still opens read-write-create, so pointing the pruner at a
    directory with no live DB left a 0-byte `arena-study.db` there for the app to adopt."""
    with pytest.raises(SystemExit, match="cannot read the live study DB"):
        prune.prune(tmp_path, older_than_days=30, apply=True)

    assert not (tmp_path / "arena-study.db").exists(), "created an empty live DB"
    assert list(tmp_path.iterdir()) == []


def test_a_snapshot_is_inspected_without_writing_beside_it(study):
    old = study / "arena-study.PRE-THING-20260101_000000.db"
    _db(old, [("s1", 1)])
    _age(old, 90)
    before = {p.name: p.stat().st_mtime for p in study.iterdir()}

    prune.prune(study, older_than_days=30, apply=False)

    assert {p.name: p.stat().st_mtime for p in study.iterdir()} == before


def test_a_vote_deleted_in_the_live_wal_keeps_the_snapshot_that_holds_it(study):
    """The live DB was read `immutable=1`, which ignores its WAL. A destructive step's deletion
    sits in the WAL until a checkpoint, so the live .db file still showed the vote, the PRE-
    snapshot taken before that step looked redundant, and it was deleted: the only copy left."""
    live = study / "arena-study.db"
    wal_mode = sqlite3.connect(live)
    wal_mode.execute("INSERT INTO vote VALUES ('s9', 999)")  # checkpointed into the .db file
    wal_mode.commit()
    wal_mode.execute("PRAGMA journal_mode=WAL")
    wal_mode.close()
    pre = study / "arena-study.PRE-DELETE-20260101_000000.db"
    _db(pre, [("s1", 1), ("s9", 999)])
    _age(pre, 90)

    writer = sqlite3.connect(live)
    try:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("DELETE FROM vote WHERE comparison_id = 999")
        writer.commit()  # committed, but only in arena-study.db-wal
        result = prune.prune(study, older_than_days=30, apply=True)
    finally:
        writer.close()

    assert pre.exists(), "deleted the only copy of a vote the live DB had just dropped"
    assert result["protected"] == [pre]


def test_a_vote_added_in_the_live_wal_counts_as_held_by_the_live_db(study):
    """Positive control for the WAL read: a snapshot whose only 'extra' vote is committed to the
    live WAL is redundant, and is pruned."""
    live = study / "arena-study.db"
    wal_mode = sqlite3.connect(live)
    wal_mode.execute("PRAGMA journal_mode=WAL")
    wal_mode.close()
    snap = study / "arena-study.PRE-THING-20260101_000000.db"
    _db(snap, [("s1", 1), ("s7", 77)])
    _age(snap, 90)

    writer = sqlite3.connect(live)
    try:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("INSERT INTO vote VALUES ('s7', 77)")
        writer.commit()
        result = prune.prune(study, older_than_days=30, apply=True)
    finally:
        writer.close()

    assert result["removed"] == [snap]
    assert not snap.exists()


def _hot_journal_copy(src_dir, dest, votes, drop):
    """Copy a DB and its rollback journal mid-transaction, as `cp` would: the copied .db holds
    the uncommitted change, the copied -journal the committed pages SQLite would roll back to."""
    import shutil

    src = src_dir / "src.db"
    _db(src, votes)
    con = sqlite3.connect(src, isolation_level=None)
    try:
        con.execute("PRAGMA cache_size=1")  # spill the change into the .db before commit
        con.execute("BEGIN")
        con.execute("DELETE FROM vote WHERE comparison_id = ?", (drop,))
        con.execute("CREATE TABLE pad (x BLOB)")
        con.executemany("INSERT INTO pad VALUES (randomblob(500))", [()] * 200)
        shutil.copy(src, dest)
        shutil.copy(src.with_name("src.db-journal"), dest.with_name(dest.name + "-journal"))
        con.execute("ROLLBACK")
    finally:
        con.close()


def test_a_hot_rollback_journal_protects_its_snapshot(study, tmp_path_factory):
    """The rollback-journal twin of the WAL case. The immutable read of the .db alone saw only
    vote 1, so the snapshot looked redundant and was deleted, though the committed state (what
    any normal open of it returns) still holds vote 999."""
    snap = study / "arena-study.PRE-CP-20260101_000000.db"
    _hot_journal_copy(tmp_path_factory.mktemp("src"), snap, [("s1", 1), ("s9", 999)], drop=999)
    journal = snap.with_name(snap.name + "-journal")
    for p in (snap, journal):
        _age(p, 90)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert snap.exists() and journal.exists(), "deleted a snapshot whose journal holds a vote"
    assert result["protected"] == [snap]
    assert result["unreadable"] == [], "reported its own journal as a stray file"


def test_an_empty_journal_goes_with_its_snapshot(study):
    """journal_mode=TRUNCATE leaves a 0-byte -journal beside a DB at rest: it belongs to the
    snapshot, so it is removed with it, not orphaned and listed as 'not a database'."""
    old = study / "arena-study.PRE-THING-20260101_000000.db"
    _db(old, [("s1", 1)])
    journal = old.with_name(old.name + "-journal")
    journal.write_bytes(b"")
    for p in (old, journal):
        _age(p, 90)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert not old.exists() and not journal.exists(), "orphaned a journal"
    assert result["removed"] == [old]
    assert result["unreadable"] == []


def test_the_file_behind_a_symlinked_live_db_is_never_a_candidate(study):
    """The live DB was recognised by name alone. With `arena-study.db` a symlink to the real
    file in the same directory, the real file was a 'snapshot' whose votes equal the live DB's,
    and once the study had been idle past the window it was deleted: the live DB itself."""
    import os

    live_link = study / "arena-study.db"
    real = study / "arena-study.v2.db"
    os.replace(live_link, real)
    live_link.symlink_to(real.name)
    _age(real, 90)
    redundant = study / "arena-study.PRE-THING-20260101_000000.db"
    _db(redundant, [("s1", 1)])
    _age(redundant, 90)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert real.exists(), "deleted the live database through its symlink"
    assert real not in result["removed"]
    assert result["removed"] == [redundant]  # positive control


def test_one_snapshot_that_cannot_be_deleted_does_not_stop_the_rest(study, monkeypatch):
    """An unlink error (permissions, a concurrent run) propagated out of the loop: the snapshots
    after it were never considered, and the ones already deleted were never reported."""
    a = study / "arena-study.PRE-A-20260101_000000.db"
    b = study / "arena-study.PRE-B-20260101_000000.db"
    c = study / "arena-study.PRE-C-20260101_000000.db"
    for p in (a, b, c):
        _db(p, [("s1", 1)])
        _age(p, 90)
    sizes = {p: p.stat().st_size for p in (a, b, c)}
    real_unlink = type(b).unlink

    def unlink(self, *args, **kwargs):
        if self == b:
            raise PermissionError(13, "Permission denied", str(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(type(b), "unlink", unlink)

    result = prune.prune(study, older_than_days=30, apply=True)

    assert not a.exists() and not c.exists()
    assert b.exists()
    assert result["removed"] == [a, c]
    assert [p for p, _ in result["failed"]] == [b]
    assert "Permission denied" in result["failed"][0][1]
    assert result["freed_bytes"] == sizes[a] + sizes[c], "counted bytes it did not free"


def test_main_reports_a_failed_deletion_and_exits_non_zero(study, monkeypatch, capsys):
    b = study / "arena-study.PRE-B-20260101_000000.db"
    _db(b, [("s1", 1)])
    _age(b, 90)

    def unlink(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(type(b), "unlink", unlink)

    rc = prune.main(["--study-dir", str(study), "--apply"])

    out = capsys.readouterr().out
    assert rc == 1
    assert f"FAILED: {b.name}: PermissionError: " in out
    assert "removed 0 snapshot(s), 0 MB" in out
    assert "1 failed" in out
