"""Correctness review of `scripts/harvest_live_votes.py` (2026-12-15).

Each regression test here was seen failing on the unfixed module, and each sits beside a positive
control that the valid path still works. The harvest touches only local SQLite files, so nothing
here needs a network, a subprocess or a mock beyond the clock and one fake connection.

What each one pins:

* a study path holding `#`, `?` or `%` was spliced raw into a `file:` URI, so SQLite read (and
  created) a DIFFERENT, empty file next to it: the plan failed with "no such table: vote" and left
  a stray database behind, and a snapshot taken that way would have been of the stray file;
* plan() bound every id of a harvest into one `IN (...)`, so a harvest larger than SQLite's bind
  limit (32,766) died with "too many SQL variables" — the backlog that most needs moving is the
  one that could not move;
* plan() never disposed its engine and leaked the study connection when a query raised, so every
  run left an open connection to the public database;
* two snapshots in one second shared a filename and the second silently overwrote the first, and
  a backup that failed half-way left a partial file under a name that reads as a good snapshot;
* the collision refusal trusted the plan's view of the study, so a row that landed internally
  between plan and apply surfaced as a bare IntegrityError instead of the documented refusal;
* the dry-run's "gold among them" counted gold over every comparison the new votes reference,
  including ones already internal, so it could exceed the "new comparisons needed" it qualifies.
"""

from __future__ import annotations

import gc
import os
import sqlite3
import string
import sys
import tempfile
import warnings
from datetime import datetime as real_datetime
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scripts import harvest_live_votes as harvest

_SCHEMA = """
create table comparison (
    id integer primary key, task_id integer, output_a_id integer, output_b_id integer,
    criterion_id integer, session_id text, is_gold integer default 0
);
create table vote (
    id integer primary key, comparison_id integer unique references comparison(id),
    winner text, session_id text
);
create table voter_session (
    session_id text primary key, trust real, gold_seen integer, gold_passed integer,
    n_votes integer, cohort text
);
"""

PROPS = settings(
    max_examples=40,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


def _db(path: Path, *, comps=(), votes=(), sessions=()) -> Path:
    """A database in the harvest's shape. comps: (id, session, is_gold); votes: (id, comp, session);
    sessions: (session_id, cohort)."""
    con = sqlite3.connect(path)
    try:
        con.executescript(_SCHEMA)
        con.executemany(
            "insert into comparison (id, task_id, session_id, is_gold) values (?, 7, ?, ?)", comps
        )
        con.executemany(
            "insert into vote (id, comparison_id, winner, session_id) values (?, ?, 'a', ?)", votes
        )
        con.executemany(
            "insert into voter_session (session_id, trust, cohort) values (?, 1.0, ?)", sessions
        )
        con.commit()
    finally:
        con.close()
    return path


def _rows(path: Path, sql: str) -> list[tuple]:
    con = sqlite3.connect(path)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _pair(tmp: Path, *, study_dir: Path | None = None):
    """A study with one vote and a public instance that also holds one live-only vote."""
    study = _db(
        (study_dir or tmp) / "study.db",
        comps=[(1, "old", 0)],
        votes=[(1, 1, "old")],
    )
    public = _db(
        tmp / "public.db",
        comps=[(1, "old", 0), (9, "live", 0)],
        votes=[(1, 1, "old"), (2, 9, "live")],
        sessions=[("old", None), ("live", "pilot-1")],
    )
    return study, public


# --- a study path is a path, not a URI fragment ------------------------------------------------


@pytest.mark.parametrize("dirname", ["a#b", "why?mode=rwc", "50%25off", "räum lich"])
def test_a_study_path_with_uri_metacharacters_is_read_not_replaced(tmp_path, dirname):
    """`#` ends a URI's path, `?` starts its query and `%` escapes, so the raw path named another
    file: SQLite created it empty beside the real one and plan() then found no `vote` table."""
    where = tmp_path / dirname
    where.mkdir()
    study, public = _pair(tmp_path, study_dir=where)
    before = {*tmp_path.iterdir(), *where.iterdir()}

    p = harvest.plan(study, f"sqlite:///{public}")

    assert [v["id"] for v in p["votes"]] == [2]
    after = {*tmp_path.iterdir(), *where.iterdir()}
    assert after == before, f"plan() created a stray database: {sorted(after - before)}"


def test_a_snapshot_of_a_study_path_with_a_hash_holds_the_study(tmp_path):
    where = tmp_path / "a#b"
    where.mkdir()
    study, _ = _pair(tmp_path, study_dir=where)

    snap = harvest.snapshot(study)

    assert snap.parent == where
    assert _rows(snap, "select id from vote") == [(1,)], "the snapshot is not of the study"


def test_a_plain_study_path_still_reads_and_snapshots(tmp_path):
    """Positive control: the ordinary path, including a relative one, keeps working."""
    study, public = _pair(tmp_path)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        p = harvest.plan(Path("study.db"), f"sqlite:///{public}")
        snap = harvest.snapshot(Path("study.db"))
    finally:
        os.chdir(cwd)
    assert [v["id"] for v in p["votes"]] == [2]
    assert _rows(tmp_path / snap, "select id from vote") == [(1,)]


def test_a_missing_study_is_an_error_not_a_new_empty_database(tmp_path):
    """mode=ro must survive the path quoting: a typo'd study path is refused, never created."""
    _, public = _pair(tmp_path)
    ghost = tmp_path / "nope#.db"
    with pytest.raises(sqlite3.OperationalError):
        harvest.plan(ghost, f"sqlite:///{public}")
    assert not ghost.exists() and not (tmp_path / "nope").exists()


# --- a harvest larger than one statement's bind limit ------------------------------------------


def _bind_limit() -> int:
    con = sqlite3.connect(":memory:")
    try:
        return con.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
    finally:
        con.close()


def test_plan_moves_more_votes_than_one_statement_can_bind(tmp_path):
    """Every new vote's comparison id went into ONE `IN (...)`. Past SQLite's bind limit that is
    "too many SQL variables", so the larger the unharvested backlog, the surer the harvest died."""
    n = _bind_limit() + 5
    study = _db(tmp_path / "study.db")
    public = _db(
        tmp_path / "public.db",
        comps=[(i, f"s{i % 7}", i % 2) for i in range(1, n + 1)],
        votes=[(i, i, f"s{i % 7}") for i in range(1, n + 1)],
        sessions=[(f"s{k}", None) for k in range(7)],
    )

    p = harvest.plan(study, f"sqlite:///{public}")

    assert len(p["votes"]) == n
    assert len(p["comparisons"]) == n, "comparisons past the bind limit were dropped"
    assert {c["id"] for c in p["comparisons"]} == set(range(1, n + 1))
    assert len(p["voter_sessions"]) == 7


def test_plan_moves_more_sessions_than_one_statement_can_bind(tmp_path):
    """The session lookup has the same shape: a backfill of many sessions is one `IN (...)`."""
    n = _bind_limit() + 5
    study = _db(tmp_path / "study.db")
    public = _db(
        tmp_path / "public.db",
        comps=[(i, f"s{i}", 0) for i in range(1, n + 1)],
        votes=[(i, i, f"s{i}") for i in range(1, n + 1)],
        sessions=[(f"s{i}", None) for i in range(1, n + 1)],
    )
    p = harvest.plan(study, f"sqlite:///{public}")
    assert len(p["voter_sessions"]) == n


# --- connections are closed ---------------------------------------------------------------------


def _unclosed_after(fn) -> list[str]:
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            fn()
        except sqlite3.OperationalError:
            pass
        gc.collect()
    return [str(w.message) for w in seen if issubclass(w.category, ResourceWarning)]


def test_plan_closes_its_connection_to_the_public_database(tmp_path):
    """The engine was never disposed, so its pooled connection to the public file stayed open."""
    study, public = _pair(tmp_path)
    gc.collect()
    leaked = _unclosed_after(lambda: harvest.plan(study, f"sqlite:///{public}"))
    assert leaked == [], leaked


def test_plan_closes_the_study_connection_when_a_query_fails(tmp_path):
    """A study without a voter_session table raises mid-read; the connection must still close."""
    study = tmp_path / "broken.db"
    con = sqlite3.connect(study)
    con.executescript("create table vote (id integer primary key, session_id text);")
    con.close()
    _, public = _pair(tmp_path)
    gc.collect()
    leaked = _unclosed_after(lambda: harvest.plan(study, f"sqlite:///{public}"))
    assert leaked == [], leaked


# --- snapshots are never overwritten or left half-written ---------------------------------------


class _FrozenClock(real_datetime):
    @classmethod
    def now(cls, tz=None):  # noqa: ARG003 - signature of datetime.now
        return real_datetime(2026, 12, 15, 9, 30, 0)


def test_a_second_snapshot_in_the_same_second_does_not_overwrite_the_first(tmp_path, monkeypatch):
    """Both runs named their snapshot by the second. The second backup replaced the first one's
    contents with the study as it stood AFTER the first harvest, so the pre-harvest copy the first
    run printed was gone."""
    monkeypatch.setattr(harvest, "datetime", _FrozenClock)
    study, _ = _pair(tmp_path)
    first = harvest.snapshot(study)

    con = sqlite3.connect(study)
    con.execute("insert into comparison (id, task_id, session_id) values (2, 7, 'later')")
    con.execute("insert into vote (id, comparison_id, winner, session_id) values (5, 2, 'b', 'x')")
    con.commit()
    con.close()

    with pytest.raises(FileExistsError) as e:
        harvest.snapshot(study)
    assert str(first) in str(e.value)
    assert _rows(first, "select id from vote") == [(1,)], "the first snapshot was overwritten"


def test_a_snapshot_lands_beside_the_study_with_every_row(tmp_path, monkeypatch):
    """Positive control: one snapshot per second is the normal case and must hold the study."""
    monkeypatch.setattr(harvest, "datetime", _FrozenClock)
    study, _ = _pair(tmp_path)
    snap = harvest.snapshot(study)
    assert snap == tmp_path / "study.PRE-HARVEST-20261215_093000.db"
    assert _rows(snap, "select id, comparison_id from vote") == [(1, 1)]


class _FailingBackup:
    """Stands in for the source connection: the backup dies part-way, as on a full disk."""

    closed = False

    def backup(self, target):
        target.execute("create table half (x)")
        target.commit()
        raise sqlite3.OperationalError("database or disk is full")

    def close(self):
        _FailingBackup.closed = True


def test_a_failed_snapshot_leaves_no_file_that_reads_as_a_snapshot(tmp_path, monkeypatch):
    """A half-written backup kept its PRE-HARVEST name, and nothing told a later restore apart."""
    study, _ = _pair(tmp_path)
    real_connect = sqlite3.connect

    def connect(target, *a, **kw):
        if str(target).startswith("file:"):
            return _FailingBackup()
        return real_connect(target, *a, **kw)

    monkeypatch.setattr(harvest.sqlite3, "connect", connect)
    _FailingBackup.closed = False
    with pytest.raises(sqlite3.OperationalError, match="disk is full"):
        harvest.snapshot(study)

    left = sorted(p.name for p in tmp_path.iterdir() if "PRE-HARVEST" in p.name)
    assert left == [], f"a partial snapshot was left behind: {left}"
    assert _FailingBackup.closed, "the source connection was not closed"


# --- the collision refusal holds against the study as it is at write time -----------------------


def test_a_vote_that_lands_internally_after_the_plan_is_refused_as_a_conflict(tmp_path):
    """plan() and apply() are separate reads of a study the internal instance may be writing to.
    A row that arrived between them was caught only by SQLite's UNIQUE check, as a bare
    IntegrityError, not the HarvestConflict the docstring and every caller expect."""
    study, public = _pair(tmp_path)
    p = harvest.plan(study, f"sqlite:///{public}")
    assert p["vote_collisions"] == [] and p["comparison_collisions"] == []

    con = sqlite3.connect(study)
    con.execute("insert into comparison (id, task_id, session_id) values (9, 99, 'internal')")
    con.execute(
        "insert into vote (id, comparison_id, winner, session_id) values (2, 9, 'b', 'internal')"
    )
    con.commit()
    con.close()

    with pytest.raises(harvest.HarvestConflict) as e:
        harvest.apply(study, p)
    assert "[2]" in str(e.value) and "[9]" in str(e.value)
    assert _rows(study, "select winner, session_id from vote where id = 2") == [("b", "internal")]
    assert _rows(study, "select count(*) from voter_session") == [(0,)], "sessions were written"


def test_a_plan_with_no_intervening_write_still_applies(tmp_path):
    """Positive control for the re-check: an unchanged study takes the whole plan."""
    study, public = _pair(tmp_path)
    p = harvest.plan(study, f"sqlite:///{public}")
    res = harvest.apply(study, p)
    assert res == {"votes_total": 2, "comparisons_total": 2, "voter_sessions_total": 2}


# --- the dry-run's gold count qualifies the comparisons it is printed under ---------------------


def test_gold_is_counted_among_the_new_comparisons_only(tmp_path):
    """Printed as "gold among them" under "new comparisons needed", it counted gold over every
    comparison the new votes referenced, including one the study already holds."""
    study = _db(tmp_path / "study.db", comps=[(9, "internal", 1)], votes=[(1, 9, "internal")])
    public = _db(
        tmp_path / "public.db",
        comps=[(9, "live", 1), (10, "live", 0)],
        votes=[(2, 9, "live"), (3, 10, "live")],
    )
    p = harvest.plan(study, f"sqlite:///{public}")
    assert [c["id"] for c in p["comparisons"]] == [10]
    assert p["comparison_collisions"] == [9]
    assert p["gold_votes"] == 0, "gold was counted on a comparison that is not new"


def test_gold_among_new_comparisons_is_counted(tmp_path):
    """Positive control: a new gold comparison is counted."""
    study = _db(tmp_path / "study.db")
    public = _db(
        tmp_path / "public.db",
        comps=[(9, "live", 1), (10, "live", 0)],
        votes=[(2, 9, "live"), (3, 10, "live")],
    )
    assert harvest.plan(study, f"sqlite:///{public}")["gold_votes"] == 1


# --- main(): the operator's entry point --------------------------------------------------------


@pytest.fixture
def cli(monkeypatch):
    def run(*argv, env=None):
        monkeypatch.delenv("BIO3D_PUBLIC_DATABASE_URL", raising=False)
        monkeypatch.delenv("BIO3D_DATABASE_URL", raising=False)
        for k, v in (env or {}).items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr(sys, "argv", ["harvest_live_votes.py", *argv])
        return harvest.main()

    return run


@pytest.mark.parametrize("flags", [[], ["--dry-run", "--apply"]])
def test_main_requires_exactly_one_mode(cli, flags):
    with pytest.raises(SystemExit, match="exactly one"):
        cli(*flags)


def test_main_requires_a_public_database_url(cli, tmp_path):
    study, _ = _pair(tmp_path)
    with pytest.raises(SystemExit, match="BIO3D_PUBLIC_DATABASE_URL"):
        cli("--dry-run", "--study", str(study))


def test_main_refuses_a_missing_study(cli, tmp_path):
    _, public = _pair(tmp_path)
    with pytest.raises(SystemExit, match="no study database"):
        cli(
            "--dry-run",
            "--study",
            str(tmp_path / "absent.db"),
            env={"BIO3D_PUBLIC_DATABASE_URL": f"sqlite:///{public}"},
        )
    assert not (tmp_path / "absent.db").exists()


def test_main_dry_run_reports_and_writes_nothing(cli, tmp_path, capsys):
    study, public = _pair(tmp_path)
    before = study.read_bytes()
    assert (
        cli("--dry-run", "--study", str(study), env={"BIO3D_DATABASE_URL": f"sqlite:///{public}"})
        == 0
    )
    out = capsys.readouterr().out
    assert "live votes to harvest  : 1" in out
    assert "cohorts=['pilot-1']" in out
    assert "--dry-run: nothing written." in out
    assert study.read_bytes() == before
    assert not [p for p in tmp_path.iterdir() if "PRE-HARVEST" in p.name]


def test_main_prefers_the_public_url_over_the_deploy_url(cli, tmp_path, capsys):
    """A sourced deploy env sets BIO3D_DATABASE_URL; the explicit public URL must win."""
    study, public = _pair(tmp_path)
    cli(
        "--dry-run",
        "--study",
        str(study),
        env={
            "BIO3D_PUBLIC_DATABASE_URL": f"sqlite:///{public}",
            "BIO3D_DATABASE_URL": f"sqlite:///{study}",
        },
    )
    assert "live votes to harvest  : 1" in capsys.readouterr().out


def test_main_apply_snapshots_then_harvests(cli, tmp_path, capsys):
    study, public = _pair(tmp_path)
    env = {"BIO3D_PUBLIC_DATABASE_URL": f"sqlite:///{public}"}
    assert cli("--apply", "--study", str(study), env=env) == 0
    out = capsys.readouterr().out
    snaps = [p for p in tmp_path.iterdir() if "PRE-HARVEST" in p.name]
    assert len(snaps) == 1 and str(snaps[0]) in out
    assert _rows(snaps[0], "select id from vote") == [(1,)], "snapshot taken after the write"
    assert _rows(study, "select id from vote order by id") == [(1,), (2,)]
    assert "study now: votes=2  comparisons=2  voter_sessions=2" in out

    # A re-run finds the study level and touches nothing.
    assert cli("--apply", "--study", str(study), env=env) == 0
    assert "nothing to harvest" in capsys.readouterr().out
    assert len([p for p in tmp_path.iterdir() if "PRE-HARVEST" in p.name]) == 1


def test_main_apply_with_a_collision_writes_nothing(cli, tmp_path):
    study = _db(tmp_path / "study.db", comps=[(9, "internal", 0)], votes=[(1, 9, "internal")])
    public = _db(tmp_path / "public.db", comps=[(9, "live", 0)], votes=[(2, 9, "live")])
    with pytest.raises(harvest.HarvestConflict):
        cli(
            "--apply",
            "--study",
            str(study),
            env={"BIO3D_PUBLIC_DATABASE_URL": f"sqlite:///{public}"},
        )
    assert _rows(study, "select id from vote") == [(1,)]


# --- property-based: the harvest's invariants over arbitrary id layouts ------------------------


@st.composite
def _layouts(draw):
    """A study and a public instance that agree on every shared vote id (the documented premise),
    plus live-only votes above study's max. Study also holds internal-only votes the public
    instance never saw, and a live vote's comparison id may collide with one of those — the
    independent-sequence case the refusal exists for."""
    study_ids = sorted(draw(st.sets(st.integers(1, 40), max_size=12)))
    study_comp = draw(
        st.lists(st.integers(1, 80), min_size=len(study_ids), max_size=len(study_ids), unique=True)
    )
    sessions = ["s0", "s1", "s2", "s3"]
    study_votes = [(v, c, draw(st.sampled_from(sessions))) for v, c in zip(study_ids, study_comp)]
    shared = [v for v in study_votes if draw(st.booleans())]
    shared_comps = {c for _v, c, _s in shared}
    top = max(study_ids, default=0)
    live_ids = sorted(draw(st.sets(st.integers(top + 1, top + 30), max_size=10)))
    may_collide = draw(st.booleans())
    pool = [
        c for c in range(1, 121) if c not in shared_comps and (may_collide or c not in study_comp)
    ]
    live_comp = draw(
        st.lists(st.sampled_from(pool), min_size=len(live_ids), max_size=len(live_ids), unique=True)
    )
    live_votes = [(v, c, draw(st.sampled_from(sessions))) for v, c in zip(live_ids, live_comp)]
    gold = draw(st.sets(st.integers(1, 120)))
    public_sessions = draw(st.sets(st.sampled_from(sessions)))
    study_sessions = draw(st.sets(st.sampled_from(sessions)))
    return study_votes, shared, live_votes, gold, public_sessions, study_sessions


def _build(tmp: Path, layout):
    study_votes, shared, live_votes, gold, public_sessions, study_sessions = layout
    comps = lambda vs: [(c, s, int(c in gold)) for _v, c, s in vs]  # noqa: E731
    study = _db(
        tmp / "study.db",
        comps=comps(study_votes),
        votes=study_votes,
        sessions=[(s, "internal") for s in sorted(study_sessions)],
    )
    public = _db(
        tmp / "public.db",
        comps=comps(shared + live_votes),
        votes=shared + live_votes,
        sessions=[(s, f"c-{s}") for s in sorted(public_sessions)],
    )
    return study, public


@PROPS
@given(_layouts())
def test_plan_selects_exactly_the_live_only_rows(layout):
    study_votes, _shared, live_votes, gold, public_sessions, study_sessions = layout
    with tempfile.TemporaryDirectory() as d:
        study, public = _build(Path(d), layout)
        p = harvest.plan(study, f"sqlite:///{public}")

    study_comps = {c for _v, c, _s in study_votes}
    live_comps = {c for _v, c, _s in live_votes}
    assert [v["id"] for v in p["votes"]] == [v for v, _c, _s in live_votes]
    assert p["study_max_vote_id"] == max((v for v, _c, _s in study_votes), default=0)
    assert p["vote_collisions"] == []
    assert p["comparison_collisions"] == sorted(live_comps & study_comps)
    assert sorted(c["id"] for c in p["comparisons"]) == sorted(live_comps - study_comps)
    assert p["gold_votes"] == len((live_comps - study_comps) & gold)
    voted = {s for _v, _c, s in study_votes + live_votes}
    assert {r["session_id"] for r in p["voter_sessions"]} == (
        voted & public_sessions
    ) - study_sessions
    assert p["sessions"] == len({s for _v, _c, s in live_votes})


@PROPS
@given(_layouts())
def test_apply_lands_the_plan_or_refuses_it_whole(layout):
    """A clean plan lands exactly, never alters an internal row, and leaves the study level with
    the public instance; a plan with a collision changes nothing at all."""
    with tempfile.TemporaryDirectory() as d:
        study, public = _build(Path(d), layout)
        before = {
            t: _rows(study, f"select * from {t} order by 1")  # nosec B608 - fixed table names
            for t in harvest.TABLES
        }
        p = harvest.plan(study, f"sqlite:///{public}")
        if p["comparison_collisions"]:
            with pytest.raises(harvest.HarvestConflict):
                harvest.apply(study, p)
            after = {t: _rows(study, f"select * from {t} order by 1") for t in harvest.TABLES}  # nosec B608 - fixed table names
            assert after == before
            return

        res = harvest.apply(study, p)
        assert res["votes_total"] == len(before["vote"]) + len(p["votes"])
        assert res["comparisons_total"] == len(before["comparison"]) + len(p["comparisons"])
        assert res["voter_sessions_total"] == len(before["voter_session"]) + len(
            p["voter_sessions"]
        )
        for t in harvest.TABLES:
            now = set(_rows(study, f"select * from {t}"))  # nosec B608 - fixed table names
            assert set(before[t]) <= now, f"an internal {t} row changed"

        again = harvest.plan(study, f"sqlite:///{public}")
        assert again["votes"] == [] and again["voter_sessions"] == [] and again["comparisons"] == []


_NAME = st.text(
    alphabet=st.sampled_from(string.ascii_letters + string.digits + " #?%&=;:'._-+éø中"),
    min_size=1,
    max_size=24,
).filter(lambda s: s not in {".", ".."})


@PROPS
@given(_NAME)
def test_any_directory_name_reads_the_study_it_names(name):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        where = tmp / name
        where.mkdir()
        study, public = _pair(tmp, study_dir=where)
        p = harvest.plan(study, f"sqlite:///{public}")
        snap = harvest.snapshot(study)
        assert [v["id"] for v in p["votes"]] == [2]
        assert _rows(snap, "select id from vote") == [(1,)]
        assert sorted(x.name for x in tmp.iterdir()) == sorted([name, "public.db"])
