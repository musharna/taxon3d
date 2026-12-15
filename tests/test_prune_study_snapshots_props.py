"""Invariants of the study-snapshot pruner, over generated directories.

The example tests in test_prune_study_snapshots.py pin each rule to one case. These generate a
live DB and a pile of snapshots (votes drawn from one small universe so subsets and overlaps are
common, ages either side of the window, sidecars present or not, names carrying the characters a
SQLite URI treats specially) and check what must hold for every pile:

- no vote held by any file before a run is missing from every file after it;
- every candidate lands in exactly one list, for the reason the rules give;
- a dry run deletes nothing and reports exactly what --apply then does;
- `freed_bytes` is the size of what was (or would be) removed, sidecars included.

Derandomized, like tests/test_property_fuzz.py, so a red run reproduces.
"""

from __future__ import annotations

import os
import runpy
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scripts import prune_study_snapshots as prune

SETTINGS = settings(
    max_examples=60,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

VOTE = st.tuples(st.sampled_from(["s1", "s2", "é"]), st.integers(min_value=-2, max_value=3))
# `%`, `#`, `?`, `&` and `=` all mean something inside a SQLite URI; the rest are ordinary.
NAME = st.text(alphabet="ab%#?&= é漢-_.41", min_size=1, max_size=8)
SNAPSHOT = st.fixed_dictionaries(
    {
        "name": NAME,
        "votes": st.sets(VOTE, max_size=4),
        "old": st.booleans(),
        "wal": st.sampled_from(["none", "empty", "full"]),
        "journal": st.sampled_from(["none", "empty", "full"]),
        "shm": st.booleans(),
    }
)


def _db(path, votes):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE vote (session_id TEXT, comparison_id INTEGER)")
    con.executemany("INSERT INTO vote VALUES (?, ?)", sorted(votes))
    con.commit()
    con.close()


def _read(path):
    con = sqlite3.connect(path.absolute().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        return set(con.execute("SELECT session_id, comparison_id FROM vote"))
    finally:
        con.close()


def _set_age(path, days):
    t = time.time() - days * 86400
    os.utime(path, (t, t))


def _build(root: Path, live_votes, snapshots) -> dict:
    """Write the pile; return {snapshot path: its spec}."""
    _db(root / prune.LIVE_NAME, live_votes)
    built = {}
    for spec in snapshots:
        path = root / f"arena-study.PRE-{spec['name']}.db"
        _db(path, spec["votes"])
        for suffix, kind in (("-wal", spec["wal"]), ("-journal", spec["journal"])):
            if kind != "none":
                # A "full" sidecar is never valid WAL/journal content, so an immutable read of the
                # .db is unaffected by it: what is tested is the rule, not SQLite's recovery.
                path.with_name(path.name + suffix).write_bytes(
                    b"\0" * 512 if kind == "full" else b""
                )
        if spec["shm"]:
            path.with_name(path.name + "-shm").write_bytes(b"\0" * 64)
        for p in [path, *prune._sidecars(path)]:
            _set_age(p, 90 if spec["old"] else 2)
        built[path] = spec
    return built


def _every_vote(root: Path) -> set:
    held = set()
    for p in root.iterdir():
        if p.name.endswith(prune.SIDECAR_SUFFIXES):
            continue
        held |= _read(p)
    return held


PILE = st.tuples(
    st.sets(VOTE, max_size=5),
    st.lists(SNAPSHOT, max_size=6, unique_by=lambda s: s["name"]),
)


@SETTINGS
@given(PILE)
def test_no_run_loses_a_vote_and_every_candidate_is_filed_by_the_rules(pile):
    live_votes, snapshots = pile
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        built = _build(root, live_votes, snapshots)
        before = _every_vote(root)

        result = prune.prune(root, older_than_days=30, apply=True)

        assert _every_vote(root) == before, "a vote no longer exists anywhere"
        assert result["failed"] == []
        assert result["unreadable"] == []
        filed = [p for key in ("removed", "kept_recent", "protected") for p in result[key]]
        assert sorted(filed) == sorted(built), "a candidate was filed twice or not at all"

        for path, spec in built.items():
            unsettled = "full" in (spec["wal"], spec["journal"])
            if not spec["old"]:
                expected = "kept_recent"
            elif spec["votes"] - live_votes or unsettled:
                expected = "protected"
            else:
                expected = "removed"
            assert path in result[expected], (path.name, expected)
            gone = expected == "removed"
            assert path.exists() is not gone
            for suffix in prune.SIDECAR_SUFFIXES:
                side = path.with_name(path.name + suffix)
                assert not (gone and side.exists()), f"orphaned {side.name}"

        assert (root / prune.LIVE_NAME).exists()
        assert sorted(p.name for p in root.iterdir() if p.name.startswith("arena-study.PRE-")) == (
            sorted(
                p.name for path in built if path.exists() for p in [path, *prune._sidecars(path)]
            )
        ), "a file appeared that the run should not have created"


@SETTINGS
@given(PILE)
def test_a_dry_run_deletes_nothing_and_reports_what_apply_does(pile):
    live_votes, snapshots = pile
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        built = _build(root, live_votes, snapshots)
        listing = {p.name: p.stat().st_size for p in root.iterdir()}
        expected_freed = sum(
            p.stat().st_size for path in built for p in [path, *prune._sidecars(path)]
        )

        dry = prune.prune(root, older_than_days=30, apply=False)
        assert {p.name: p.stat().st_size for p in root.iterdir()} == listing
        applied = prune.prune(root, older_than_days=30, apply=True)

        assert dry == applied
        removed = set(applied["removed"])
        assert applied["freed_bytes"] == sum(
            size
            for name, size in listing.items()
            for path in removed
            if name == path.name or name.startswith(path.name + "-")
        )
        assert applied["freed_bytes"] <= expected_freed


@pytest.mark.parametrize(
    ("age_offset", "expected"),
    [
        (-1, "removed"),  # one second past the window: a candidate
        (0, "kept_recent"),  # exactly at the cutoff: still inside the window
        (+1, "kept_recent"),
    ],
)
def test_the_window_boundary(tmp_path, monkeypatch, age_offset, expected):
    now = 2_000_000_000.0
    monkeypatch.setattr(prune.time, "time", lambda: now)
    _db(tmp_path / prune.LIVE_NAME, {("s1", 1)})
    snap = tmp_path / "arena-study.PRE-EDGE.db"
    _db(snap, {("s1", 1)})
    t = now - 30 * 86400 + age_offset
    os.utime(snap, (t, t))

    result = prune.prune(tmp_path, older_than_days=30, apply=False)

    assert result[expected] == [snap]


@pytest.mark.parametrize(
    ("snap_votes", "expected"),
    [
        (set(), "removed"),  # an empty vote table holds nothing the live DB lacks
        ({("s1", 1)}, "removed"),
        ({("s1", 1), ("s1", 2)}, "removed"),  # equal to live
        ({("s1", 3)}, "protected"),  # same session, other comparison
        ({("s3", 1)}, "protected"),  # same comparison id, other session
        ({("S1", 1)}, "protected"),  # session ids compare exactly, case included
    ],
)
def test_the_subset_check_is_on_the_exact_pair(tmp_path, snap_votes, expected):
    _db(tmp_path / prune.LIVE_NAME, {("s1", 1), ("s1", 2)})
    snap = tmp_path / "arena-study.PRE-X.db"
    _db(snap, snap_votes)
    _set_age(snap, 90)

    assert prune.prune(tmp_path, older_than_days=30, apply=False)[expected] == [snap]


def test_a_live_db_without_a_vote_table_is_refused(tmp_path):
    sqlite3.connect(tmp_path / prune.LIVE_NAME).execute("CREATE TABLE other (x)").connection.close()
    with pytest.raises(SystemExit, match="refusing to prune"):
        prune.prune(tmp_path)


def test_directories_dangling_links_and_stray_sidecars_are_left_alone(tmp_path):
    _db(tmp_path / prune.LIVE_NAME, {("s1", 1)})
    (tmp_path / "sub").mkdir()
    (tmp_path / "gone.db").symlink_to(tmp_path / "missing.db")
    (tmp_path / "orphan.db-wal").write_bytes(b"\0" * 64)
    for p in (tmp_path / "sub", tmp_path / "orphan.db-wal"):
        _set_age(p, 90)

    result = prune.prune(tmp_path, older_than_days=30, apply=True)

    assert {k: v for k, v in result.items() if v} == {}
    assert (tmp_path / "sub").is_dir() and (tmp_path / "orphan.db-wal").exists()


def test_main_dry_run_lists_each_decision(tmp_path, capsys):
    _db(tmp_path / prune.LIVE_NAME, {("s1", 1)})
    old = tmp_path / "arena-study.PRE-OLD.db"
    _db(old, {("s1", 1)})
    rogue = tmp_path / "arena-study.PRE-ROGUE.db"
    _db(rogue, {("s9", 9)})
    (tmp_path / "notes.csv").write_text("a,b\n")
    for p in (old, rogue):
        _set_age(p, 90)

    rc = prune.main(["--study-dir", str(tmp_path)])

    out = capsys.readouterr().out
    assert rc == 0
    stamp = time.strftime("%Y-%m-%d", time.localtime(old.stat().st_mtime))
    assert f"  would remove: {old.name}  ({stamp})\n" in out
    assert (
        f"  KEPT (holds votes the live DB lacks, or a non-empty WAL/journal): {rogue.name}" in out
    )
    assert (
        "\nwould remove 1 snapshot(s), 0 MB; kept 0 recent, 1 protected, 1 not a database\n" in out
    )
    assert out.endswith("dry run — nothing deleted. Re-run with --apply.\n")
    assert "failed" not in out
    assert old.exists()


def test_main_apply_names_what_it_removed(tmp_path, capsys):
    _db(tmp_path / prune.LIVE_NAME, {("s1", 1)})
    old = tmp_path / "arena-study.PRE-OLD.db"
    _db(old, {("s1", 1)})
    _set_age(old, 90)

    rc = prune.main(["--study-dir", str(tmp_path), "--older-than", "30", "--apply"])

    out = capsys.readouterr().out
    assert rc == 0
    assert f"  removed: {old.name}\n" in out  # no date: the file is gone
    assert "\nremoved 1 snapshot(s), 0 MB; kept 0 recent, 0 protected, 0 not a database\n" in out
    assert "dry run" not in out
    assert not old.exists()


def test_the_script_entry_point(tmp_path, monkeypatch, capsys):
    _db(tmp_path / prune.LIVE_NAME, {("s1", 1)})
    monkeypatch.setattr(sys, "argv", ["prune_study_snapshots.py", "--study-dir", str(tmp_path)])

    with pytest.raises(SystemExit) as exit_:
        runpy.run_path(prune.__file__, run_name="__main__")

    assert exit_.value.code == 0
    assert "would remove 0 snapshot(s)" in capsys.readouterr().out
