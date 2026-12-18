"""The orphan-JudgeVote purge must be precise: orphans go, everything else stays.

Context: SQLite does not enforce declared foreign keys unless PRAGMA foreign_keys=ON, so
deleting a ModelOutput silently orphaned the JudgeVote rows referencing it (47 such rows
found in the 2026-07-26 pre-launch audit, from the 12 cube-only outputs removed in task
#90). This purge is the remediation.

The app now sets that pragma, so this corruption can no longer originate here. The purge is
still needed and still tested, because enforcement is per-connection: a database written by
the sqlite3 CLI, by another tool, or by any build predating the change can still arrive with
dangling rows. These tests therefore manufacture the orphan deliberately, with enforcement
suspended — see tests/factories.foreign_keys_suspended.
"""

from __future__ import annotations

import contextlib
import itertools
import sqlite3

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import insert, text

import scripts.purge_orphan_judge_votes as purge_mod
from app.models import Category, Criterion, Generator, JudgeVote, ModelOutput, Task
from scripts.purge_orphan_judge_votes import orphan_judge_vote_ids, purge
from tests.factories import foreign_keys_suspended

_seq = itertools.count()


def _fixture(db):
    """Two live outputs + one that we delete out from under its judge votes.

    Slugs are made unique per call: the shared db_session can already contain
    seeded rows (a 'plants' category, an 'overall' criterion), and hardcoded
    slugs collide on category.slug/criterion.slug depending on test order —
    passing in isolation while failing the full suite.
    """
    n = next(_seq)
    cat = Category(name=f"Cat{n}", slug=f"purge-cat-{n}")
    crit = Criterion(name=f"Crit{n}", slug=f"purge-crit-{n}")
    gen = Generator(name=f"G{n}", slug=f"purge-gen-{n}", kind="model")
    db.add_all([cat, crit, gen])
    db.flush()
    task = Task(category_id=cat.id, title="T", prompt="p", criteria_note="n", active=True)
    db.add(task)
    db.flush()
    outs = []
    for i in range(3):
        o = ModelOutput(
            task_id=task.id,
            generator_id=gen.id,
            title=f"o{i}",
            asset_path=f"x/{i}.glb",
            asset_format="glb",
            meta_json="{}",
            n_comparisons=0,
            is_gold=False,
        )
        db.add(o)
        outs.append(o)
    db.flush()
    return crit, task, outs


def _jv(db, crit, task, a, b, group="g"):
    jv = JudgeVote(
        task_id=task.id,
        swap_group=group,
        output_a_id=a,
        output_b_id=b,
        criterion_id=crit.id,
        winner="a",
        judge_model="m",
        view_condition="multi4",
    )
    db.add(jv)
    db.flush()
    return jv


def test_purge_removes_only_votes_whose_output_is_gone(db_session):
    db = db_session
    crit, task, outs = _fixture(db)
    live_a, live_b, doomed = outs

    keep = _jv(db, crit, task, live_a.id, live_b.id)
    orphan_left = _jv(db, crit, task, doomed.id, live_a.id)  # missing on the A side
    orphan_right = _jv(db, crit, task, live_b.id, doomed.id)  # ...and on the B side
    db.flush()

    # Delete the output the way it happened in production: directly, with FKs unenforced.
    doomed_id = doomed.id
    with foreign_keys_suspended(db):
        db.delete(doomed)
    assert db.get(ModelOutput, doomed_id) is None

    found = set(orphan_judge_vote_ids(db))
    assert found == {orphan_left.id, orphan_right.id}, "must catch BOTH sides of the pair"

    res = purge(db, apply=True)
    assert res == {"orphans": 2, "deleted": 2}

    remaining = {jv.id for jv in db.query(JudgeVote).all()}
    assert remaining == {keep.id}


def test_purge_dry_run_deletes_nothing(db_session):
    db = db_session
    crit, task, outs = _fixture(db)
    doomed = outs[2]
    _jv(db, crit, task, doomed.id, outs[0].id)
    with foreign_keys_suspended(db):
        db.delete(doomed)

    res = purge(db, apply=False)
    assert res == {"orphans": 1, "deleted": 0}
    assert db.query(JudgeVote).count() == 1


def test_purge_is_a_noop_on_a_clean_database(db_session):
    db = db_session
    crit, task, outs = _fixture(db)
    _jv(db, crit, task, outs[0].id, outs[1].id)
    db.commit()

    assert orphan_judge_vote_ids(db) == []
    assert purge(db, apply=True) == {"orphans": 0, "deleted": 0}
    assert db.query(JudgeVote).count() == 1


# --- regressions: one statement, an honest count ---------------------------------------------

_MISSING = 10**9  # an output id no fixture ever allocates


def _rows(task, crit, a, b, n):
    return [
        {
            "task_id": task.id,
            "swap_group": f"bulk{i}",
            "output_a_id": a,
            "output_b_id": b,
            "criterion_id": crit.id,
            "winner": "a",
            "judge_model": "m",
            "view_condition": "multi4",
            "rationale": "",
        }
        for i in range(n)
    ]


def test_apply_purges_more_orphans_than_one_statement_can_bind(db_session):
    """The apply path built `id IN (?, ?, ...)` from every orphan id, so past the driver's
    bind-parameter ceiling (SQLite 32,766; Postgres via psycopg 65,535) --apply raised
    `too many SQL variables` and purged nothing — on exactly the DBs that need it most."""
    db = db_session
    if db.get_bind().dialect.name != "sqlite":
        pytest.skip("the ceiling below is read from the sqlite3 connection")
    raw = db.connection().connection.dbapi_connection
    n = raw.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) + 1

    crit, task, outs = _fixture(db)
    keep = _jv(db, crit, task, outs[0].id, outs[1].id)
    with foreign_keys_suspended(db):
        db.execute(insert(JudgeVote), _rows(task, crit, _MISSING, outs[0].id, n))

    assert len(orphan_judge_vote_ids(db)) == n
    assert purge(db, apply=True) == {"orphans": n, "deleted": n}
    assert [jv.id for jv in db.query(JudgeVote).all()] == [keep.id]


def test_deleted_counts_rows_removed_not_rows_found(db_session, monkeypatch):
    """`deleted` was len(ids) found BEFORE the delete, so a row another writer removed in
    between (a second purge, an admin cleanup) was still reported as deleted by this run."""
    db = db_session
    crit, task, outs = _fixture(db)
    with foreign_keys_suspended(db):
        o1 = _jv(db, crit, task, _MISSING, outs[0].id)
        o2 = _jv(db, crit, task, outs[1].id, _MISSING)

    real = purge_mod.orphan_judge_vote_ids

    def found_then_raced(session):
        ids = real(session)
        session.execute(text("DELETE FROM judge_vote WHERE id = :i"), {"i": o1.id})
        return ids

    monkeypatch.setattr(purge_mod, "orphan_judge_vote_ids", found_then_raced)
    res = purge_mod.purge(db, apply=True)
    assert res == {"orphans": 2, "deleted": 1}
    assert db.execute(text("SELECT count(*) FROM judge_vote")).scalar() == 0
    assert o2.id not in {jv.id for jv in db.query(JudgeVote).all()}


def test_a_vote_on_a_missing_output_paired_with_itself_is_an_orphan(db_session):
    db = db_session
    crit, task, outs = _fixture(db)
    keep = _jv(db, crit, task, outs[0].id, outs[0].id)  # self-pair on a live output: kept
    with foreign_keys_suspended(db):
        gone = _jv(db, crit, task, _MISSING, _MISSING)
    assert orphan_judge_vote_ids(db) == [gone.id]
    assert purge(db, apply=True) == {"orphans": 1, "deleted": 1}
    assert [jv.id for jv in db.query(JudgeVote).all()] == [keep.id]


def test_purge_does_not_touch_other_tables(db_session):
    """Positive control: only judge_vote rows go; the live outputs stay."""
    db = db_session
    crit, task, outs = _fixture(db)
    with foreign_keys_suspended(db):
        _jv(db, crit, task, _MISSING, outs[0].id)
    n_out = db.query(ModelOutput).count()
    purge(db, apply=True)
    assert db.query(ModelOutput).count() == n_out


# --- main(): the CLI wrapper ----------------------------------------------------------------


@pytest.fixture
def cli(db_session, monkeypatch):
    """Point main() at the test's isolated session; never at a real engine."""
    monkeypatch.setattr(purge_mod, "init_db", lambda: None)
    monkeypatch.setattr(purge_mod, "SessionLocal", lambda: contextlib.nullcontext(db_session))
    return db_session


def test_main_dry_run_reports_and_deletes_nothing(cli, capsys):
    db = cli
    crit, task, outs = _fixture(db)
    _jv(db, crit, task, outs[0].id, outs[1].id)
    with foreign_keys_suspended(db):
        _jv(db, crit, task, _MISSING, outs[0].id)
    before = db.query(JudgeVote).count()

    assert purge_mod.main([]) == 0
    out = capsys.readouterr().out
    assert f"judge_vote rows: {before} -> {before}" in out
    assert "orphaned : 1" in out and "deleted  : 0" in out
    assert "DRY RUN" in out and "APPLIED" not in out
    assert db.query(JudgeVote).count() == before


def test_main_apply_deletes_and_reports(cli, capsys):
    db = cli
    crit, task, outs = _fixture(db)
    _jv(db, crit, task, outs[0].id, outs[1].id)
    with foreign_keys_suspended(db):
        _jv(db, crit, task, _MISSING, outs[0].id)
    before = db.query(JudgeVote).count()

    assert purge_mod.main(["--apply"]) == 0
    out = capsys.readouterr().out
    assert f"judge_vote rows: {before} -> {before - 1}" in out
    assert "orphaned : 1" in out and "deleted  : 1" in out
    assert "APPLIED" in out


def test_main_rejects_unknown_arguments_before_touching_the_db(monkeypatch):
    def _trip(*a, **k):
        raise AssertionError("opened the DB on a bad command line")

    monkeypatch.setattr(purge_mod, "init_db", _trip)
    monkeypatch.setattr(purge_mod, "SessionLocal", _trip)
    with pytest.raises(SystemExit) as e:
        purge_mod.main(["--aplly"])
    assert e.value.code == 2


# --- properties -----------------------------------------------------------------------------


@contextlib.contextmanager
def _isolated_session():
    """db_session for one hypothesis example: own connection, rolled back afterwards."""
    from sqlalchemy.orm import sessionmaker

    from app.database import engine, init_db

    init_db()
    conn = engine.connect()
    trans = conn.begin()
    s = sessionmaker(bind=conn, autoflush=False, expire_on_commit=False, future=True)()
    try:
        yield s
    finally:
        s.close()
        if trans.is_active:
            trans.rollback()
        conn.close()


# A vote's side points at: a live output (0-2), an output deleted under it (3-4), or an id no
# output ever had — including 0 and negatives, which no autoincrement key takes.
_side = st.one_of(
    st.sampled_from(["live0", "live1", "live2", "dead0", "dead1"]),
    st.integers(min_value=-(2**31), max_value=0),
    st.integers(min_value=_MISSING, max_value=_MISSING + 10),
)


@settings(
    max_examples=40,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(pairs=st.lists(st.tuples(_side, _side), max_size=12), apply=st.booleans())
def test_purge_matches_the_set_model(pairs, apply):
    """Invariants: the orphan set is exactly the votes with either side absent from
    model_output; --apply removes exactly that set and reports it; a dry run changes
    nothing; and a second apply finds nothing (idempotent)."""
    with _isolated_session() as db:
        crit, task, outs = _fixture(db)
        extra = []
        for i in range(2):
            o = ModelOutput(
                task_id=task.id,
                generator_id=outs[0].generator_id,
                title=f"d{i}",
                asset_path=f"d/{i}.glb",
                asset_format="glb",
                meta_json="{}",
                n_comparisons=0,
                is_gold=False,
            )
            db.add(o)
            extra.append(o)
        db.flush()
        ids = {f"live{i}": o.id for i, o in enumerate(outs)}
        ids |= {f"dead{i}": o.id for i, o in enumerate(extra)}
        dead = {o.id for o in extra}

        def resolve(side):
            return ids[side] if isinstance(side, str) else side

        with foreign_keys_suspended(db):
            votes = [_jv(db, crit, task, resolve(a), resolve(b)) for a, b in pairs]
            for o in extra:
                db.delete(o)
            db.flush()

        live = set(ids[k] for k in ("live0", "live1", "live2"))
        assert not (live & dead)
        expect = {v.id for v in votes if v.output_a_id not in live or v.output_b_id not in live}
        all_ids = {v.id for v in votes}

        found = orphan_judge_vote_ids(db)
        assert len(found) == len(set(found)), "no id reported twice"
        assert set(found) == expect

        res = purge(db, apply=apply)
        remaining = {jv_id for (jv_id,) in db.execute(text("SELECT id FROM judge_vote"))}
        assert res["orphans"] == len(expect)
        if apply:
            assert res["deleted"] == len(expect)
            assert remaining & all_ids == all_ids - expect
            assert orphan_judge_vote_ids(db) == []
            assert purge(db, apply=True) == {"orphans": 0, "deleted": 0}
        else:
            assert res["deleted"] == 0
            assert remaining & all_ids == all_ids


def test_script_entry_point_runs_main(monkeypatch, capsys):
    """`python scripts/purge_orphan_judge_votes.py --help` reaches argparse via __main__."""
    import runpy

    monkeypatch.setattr("sys.argv", [purge_mod.__file__, "--help"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(purge_mod.__file__, run_name="__main__")
    assert e.value.code == 0
    assert "--apply" in capsys.readouterr().out
