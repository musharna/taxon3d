"""Regressions from the 2026-12-15 correctness review of app/database.py.

Each test here was seen failing on the code before the fix it guards:

* the commission_attempt rebuild was not atomic: pysqlite autocommits DDL, so the RENAME and
  CREATE committed before the row copy ran, and a copy that failed left the rows stranded in
  ``commission_attempt_stale`` behind an empty table that the next boot accepted as current;
* the copy ran with the app's ``PRAGMA foreign_keys=ON``, so one legacy row whose parent had
  been deleted (rows written before enforcement existed) failed the whole rebuild;
* the schema self-heal read the schema and then altered it with no lock held, so two
  processes healing one file at once collided on "duplicate column name" / "already exists";
* a column added by the heal never got the index the model declares for it;
* a scalar default was written into the DDL with Python's ``repr()``, which is not SQL
  quoting: a backslash was doubled, a newline became the two characters ``\\n``, and a
  ``str`` enum default was a syntax error.
"""

from __future__ import annotations

import enum
import re
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from sqlalchemy import event
from sqlalchemy.exc import IntegrityError

from app import database
from tests.test_schema_selfheal import _LEGACY_DDL

# _LEGACY_DDL minus `created`: a NOT NULL column with only a callable default, which the column
# heal cannot add, so the row copy into the rebuilt table fails on it.
_LEGACY_DDL_NO_CREATED = _LEGACY_DDL.replace("    created DATETIME NOT NULL,\n", "")
assert _LEGACY_DDL_NO_CREATED != _LEGACY_DDL


def _file_engine(tmp_path: Path, name: str = "db.sqlite", *, app_pragmas: bool = False):
    eng = sa.create_engine(f"sqlite:///{tmp_path / name}", future=True)
    if app_pragmas:
        # The app engine's own connect hook (WAL, busy_timeout, foreign_keys=ON), not a copy.
        event.listen(eng, "connect", database._sqlite_pragmas)
    return eng


def _tables(eng) -> set[str]:
    with eng.connect() as c:
        return {
            r[0] for r in c.exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table'")
        }


def _index_names(eng, table: str) -> set[str]:
    return {i["name"] for i in sa.inspect(eng).get_indexes(table)}


# --- commission_attempt rebuild ------------------------------------------------------------


def test_a_rebuild_whose_copy_fails_rolls_back_and_keeps_the_rows_where_they_were(tmp_path):
    eng = _file_engine(tmp_path)
    with eng.begin() as c:
        c.exec_driver_sql(_LEGACY_DDL_NO_CREATED)
        c.exec_driver_sql(
            "INSERT INTO commission_attempt (id, task_id, model_id, status, error, script, "
            "mesh_stats_json, duration_ms) VALUES (1, 7, 'm', 'ok', '', '', '{}', 0)"
        )

    with pytest.raises(IntegrityError):
        database.ensure_schema(eng)

    # Nothing of the half-done rebuild survives: no stale copy, the original table still holds
    # its row and still carries the old identity, so the next boot retries the rebuild instead of
    # accepting an empty table as current.
    assert "commission_attempt_stale" not in _tables(eng)
    with eng.connect() as c:
        assert c.exec_driver_sql("SELECT id, model_id FROM commission_attempt").fetchall() == [
            (1, "m")
        ]
        unique_sets = [
            {r[2] for r in c.exec_driver_sql(f"PRAGMA index_info({idx[1]})")}
            for idx in list(c.exec_driver_sql("PRAGMA index_list(commission_attempt)"))
            if idx[2]
        ]
    assert {"model_id", "task_id"} in unique_sets
    eng.dispose()


def test_rebuild_under_the_app_pragmas_keeps_a_legacy_row_whose_parent_is_gone(tmp_path):
    setup = _file_engine(tmp_path)  # no enforcement: how the legacy rows were written
    with setup.begin() as c:
        c.exec_driver_sql(_LEGACY_DDL)
        c.exec_driver_sql(
            "INSERT INTO commission_attempt (id, task_id, model_id, status, error, script, "
            "mesh_stats_json, duration_ms, created) "
            "VALUES (1, 7, 'm', 'ok', '', '', '{}', 0, '2026-07-13')"
        )
    setup.dispose()

    eng = _file_engine(tmp_path, app_pragmas=True)
    database.ensure_schema(eng)

    assert "commission_attempt_stale" not in _tables(eng)
    with eng.connect() as c:
        rows = c.exec_driver_sql("SELECT id, task_id, protocol FROM commission_attempt").fetchall()
        assert rows == [(1, 7, "legacy")]
        # enforcement is back on for the pooled connection the rebuild used ...
        assert c.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
    # ... and still refuses a NEW orphan (positive control that it is really enforcing)
    with pytest.raises(IntegrityError), eng.begin() as c:
        c.exec_driver_sql(
            "INSERT INTO commission_attempt (task_id, model_id, status, protocol, error, script, "
            "mesh_stats_json, duration_ms, created) "
            "VALUES (99, 'n', 'ok', 'repair', '', '', '{}', 0, '2026-07-14')"
        )
    eng.dispose()


# --- check-then-act on the schema ----------------------------------------------------------


def _competitor_runs_first(eng, db_path: Path, pattern: str, outcome: dict) -> None:
    """Just before this engine runs the first statement matching ``pattern``, a second process
    (a plain sqlite3 connection that does not wait for locks) runs that same statement."""

    @event.listens_for(eng, "before_cursor_execute")
    def _race(_conn, _cursor, statement, *_args):  # noqa: ANN001
        if outcome or not re.match(pattern, statement.strip()):
            return
        other = sqlite3.connect(db_path, timeout=0)
        try:
            other.execute(statement.strip())
            other.commit()
            outcome["competitor"] = "won"
        except sqlite3.OperationalError as exc:
            outcome["competitor"] = str(exc)
        finally:
            other.close()


def test_column_heal_holds_the_write_lock_between_reading_and_altering(tmp_path):
    eng = _file_engine(tmp_path)
    with eng.begin() as c:
        c.exec_driver_sql("CREATE TABLE generator (id INTEGER PRIMARY KEY, slug TEXT)")
    outcome: dict = {}
    _competitor_runs_first(
        eng, tmp_path / "db.sqlite", r"ALTER TABLE generator ADD COLUMN", outcome
    )

    database._ensure_columns(eng)  # raised "duplicate column name" before the fix

    assert outcome["competitor"] == "database is locked"
    with eng.connect() as c:
        cols = [r[1] for r in c.exec_driver_sql("PRAGMA table_info(generator)")]
    assert len(cols) == len(set(cols))
    assert "paradigm" in cols
    eng.dispose()


def test_table_creation_holds_the_write_lock_between_checking_and_creating(tmp_path):
    eng = _file_engine(tmp_path)
    outcome: dict = {}
    _competitor_runs_first(eng, tmp_path / "db.sqlite", r"CREATE TABLE", outcome)

    database.ensure_schema(eng)  # raised "table ... already exists" before the fix

    assert outcome["competitor"] == "database is locked"
    assert set(database.Base.metadata.tables) <= _tables(eng)
    eng.dispose()


def test_concurrent_first_sessions_heal_the_schema_once(monkeypatch):
    n = 4
    barrier = threading.Barrier(n)
    calls: list[int] = []

    def slow_init():
        calls.append(1)
        threading.Event().wait(0.2)  # long enough for every thread to pass the flag check

    monkeypatch.setattr(database, "init_db", slow_init)
    monkeypatch.setattr(database, "_schema_ready", False)
    errors: list[BaseException] = []

    def first_session():
        barrier.wait()
        try:
            database.SessionLocal().close()
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assert below
            errors.append(exc)

    threads = [threading.Thread(target=first_session) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(calls) == 1


def test_a_failed_first_heal_is_retried_by_the_next_session(monkeypatch):
    """Positive control for the lock: the flag is still set only after a heal succeeds."""
    attempts: list[int] = []

    def flaky_init():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("database is locked")

    monkeypatch.setattr(database, "init_db", flaky_init)
    monkeypatch.setattr(database, "_schema_ready", False)

    with pytest.raises(RuntimeError):
        database.SessionLocal()
    assert database._schema_ready is False
    database.SessionLocal().close()
    assert database._schema_ready is True
    database.SessionLocal().close()
    assert len(attempts) == 2


# --- indexes on healed columns -------------------------------------------------------------


def test_a_healed_column_gets_the_index_its_model_declares():
    fresh = sa.create_engine("sqlite://", future=True)
    database.ensure_schema(fresh)
    want = _index_names(fresh, "generator")
    assert "ix_generator_paradigm" in want  # positive control: a fresh DB has it

    stale = sa.create_engine("sqlite://", future=True)
    with stale.begin() as c:
        c.exec_driver_sql(
            "CREATE TABLE generator (id INTEGER PRIMARY KEY, slug VARCHAR(64) NOT NULL, "
            "name VARCHAR(128) NOT NULL)"
        )
        c.exec_driver_sql("CREATE UNIQUE INDEX ix_generator_slug ON generator (slug)")
        c.exec_driver_sql("INSERT INTO generator (slug, name) VALUES ('a', 'A'), ('b', 'B')")
    database.ensure_schema(stale)

    assert _index_names(stale, "generator") == want


# --- scalar defaults in the DDL ------------------------------------------------------------


class _Kind(str, enum.Enum):
    MODEL = "model"


_TRICKY_DEFAULTS = {
    "quote": "it's",
    "backslash": "C:\\data",
    "newline": "line\nbreak",
    "unicode": "Arabidopsis thaliana ✓ é",
    "str_enum": _Kind.MODEL,
}


def _stub_base(*columns: sa.Column) -> SimpleNamespace:
    md = sa.MetaData()
    sa.Table("t", md, sa.Column("id", sa.Integer, primary_key=True), *columns)
    return SimpleNamespace(metadata=md)


@pytest.mark.parametrize("name", sorted(_TRICKY_DEFAULTS))
def test_a_healed_not_null_string_column_holds_exactly_its_default(monkeypatch, name):
    default = _TRICKY_DEFAULTS[name]
    stub = _stub_base(sa.Column("v", sa.Text, nullable=False, default=default))
    monkeypatch.setattr(database, "Base", stub)
    eng = sa.create_engine("sqlite://", future=True)
    with eng.begin() as c:
        c.exec_driver_sql("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        c.exec_driver_sql("INSERT INTO t (id) VALUES (1)")

    database._ensure_columns(eng)

    with eng.connect() as c:
        assert c.exec_driver_sql("SELECT v FROM t").scalar() == str.__str__(default)


def test_identity_rebuild_leaves_a_db_without_the_table_to_create_all():
    eng = sa.create_engine("sqlite://", future=True)
    database._ensure_commission_attempt_identity(eng)
    assert _tables(eng) == set()
    eng.dispose()
