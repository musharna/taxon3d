"""Property and table-driven tests for app/database.py's invariants.

* Convergence: whatever additive columns a SQLite DB is missing from one model table, one
  ensure_schema() brings that table to the columns and non-unique indexes a fresh DB has, and a
  second call changes nothing.
* Defaults: a column the heal adds NOT NULL holds, on every existing row, exactly its model's
  scalar default, for any text, 64-bit int, finite float or bool.
* engine_kwargs picks the SQLite arguments exactly for SQLite URLs; get_db always closes.

Derandomized, like tests/test_property_fuzz.py, so a run is reproducible.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import config, database, models  # noqa: F401  (models registers the tables)
from app.database import Base

PROPS = settings(
    max_examples=40,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


def _addable(col: sa.Column) -> bool:
    """What _ensure_columns is documented to heal: nullable, or a scalar default."""
    if col.primary_key:
        return False
    return col.nullable or database._default_sql(getattr(col.default, "arg", None)) is not None


_DRIFTABLE = {
    name: sorted(c.name for c in t.columns if _addable(c))
    for name, t in Base.metadata.tables.items()
}
_DRIFTABLE = {k: v for k, v in _DRIFTABLE.items() if v}


@st.composite
def _drift(draw):
    table = draw(st.sampled_from(sorted(_DRIFTABLE)))
    dropped = draw(st.sets(st.sampled_from(_DRIFTABLE[table]), min_size=1))
    return table, frozenset(dropped)


def _drifted_metadata(table_name: str, dropped: frozenset[str]) -> sa.MetaData:
    """The full model schema, except ``table_name`` predates the ``dropped`` columns (and any
    index or constraint over them), as a DB booted before they existed would."""
    md = sa.MetaData()
    for t in Base.metadata.tables.values():
        if t.name != table_name:
            t.to_metadata(md)
    src = Base.metadata.tables[table_name]
    cols = [
        sa.Column(
            c.name,
            c.type,
            *[sa.ForeignKey(fk.target_fullname) for fk in c.foreign_keys],
            primary_key=c.primary_key,
            nullable=c.nullable,
            unique=bool(c.unique and not c.index),
        )
        for c in src.columns
        if c.name not in dropped
    ]
    t = sa.Table(table_name, md, *cols)
    for idx in src.indexes:
        names = [c.name for c in idx.columns]
        if not set(names) & dropped:
            sa.Index(idx.name, *[t.c[n] for n in names], unique=idx.unique)
    for con in src.constraints:
        if isinstance(con, sa.UniqueConstraint) and len(con.columns) > 1:
            names = [c.name for c in con.columns]
            if not set(names) & dropped:
                t.append_constraint(sa.UniqueConstraint(*names, name=con.name))
    return md


def _shape(eng, table: str) -> tuple[set[str], set[str]]:
    insp = sa.inspect(eng)
    cols = {c["name"] for c in insp.get_columns(table)}
    nonunique = {i["name"] for i in insp.get_indexes(table) if not i["unique"]}
    return cols, nonunique


def _master(eng) -> list[tuple]:
    with eng.connect() as c:
        return sorted(c.exec_driver_sql("SELECT type, name, sql FROM sqlite_master").fetchall())


_FRESH = sa.create_engine("sqlite://", future=True)
database.ensure_schema(_FRESH)


@PROPS
@given(_drift())
def test_one_heal_converges_any_drifted_table_to_the_fresh_schema(drift):
    table, dropped = drift
    eng = sa.create_engine("sqlite://", future=True)
    _drifted_metadata(table, dropped).create_all(eng)
    assert dropped.isdisjoint(_shape(eng, table)[0])  # precondition: it really is drifted

    database.ensure_schema(eng)

    assert _shape(eng, table) == _shape(_FRESH, table)
    before = _master(eng)
    database.ensure_schema(eng)
    assert _master(eng) == before  # idempotent
    eng.dispose()


_TEXT = st.text(st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"))
_SCALARS = st.one_of(
    st.booleans().map(lambda v: (sa.Boolean(), v)),
    st.integers(min_value=-(2**63), max_value=2**63 - 1).map(lambda v: (sa.Integer(), v)),
    st.floats(allow_nan=False, allow_infinity=False).map(lambda v: (sa.Float(), v)),
    _TEXT.map(lambda v: (sa.Text(), v)),
)


def _heal_one_column(monkeypatch, column: sa.Column, rows: int = 2):
    md = sa.MetaData()
    sa.Table("t", md, sa.Column("id", sa.Integer, primary_key=True), column)
    monkeypatch.setattr(database, "Base", SimpleNamespace(metadata=md))
    eng = sa.create_engine("sqlite://", future=True)
    with eng.begin() as c:
        c.exec_driver_sql("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        for i in range(rows):
            c.exec_driver_sql(f"INSERT INTO t (id) VALUES ({i + 1})")
    database._ensure_columns(eng)
    return eng


@PROPS
@given(_SCALARS)
def test_a_healed_not_null_column_holds_its_exact_default_on_every_existing_row(case):
    coltype, default = case
    with pytest.MonkeyPatch.context() as mp:
        eng = _heal_one_column(mp, sa.Column("v", coltype, nullable=False, default=default))
        with eng.connect() as c:
            got = [r[0] for r in c.exec_driver_sql("SELECT v FROM t ORDER BY id")]
    want = int(default) if isinstance(default, bool) else default
    assert got == [want, want]
    eng.dispose()


@pytest.mark.parametrize(
    "value",
    [None, math.nan, math.inf, -math.inf, "a\x00b", b"bytes", lambda: 1, sa.func.now()],
    ids=["none", "nan", "inf", "-inf", "nul", "bytes", "callable", "sql-expr"],
)
def test_values_with_no_sql_literal_count_as_no_default(value):
    assert database._default_sql(value) is None


@pytest.mark.parametrize(
    ("value", "sql"),
    [
        (True, "1"),
        (False, "0"),
        (0, "0"),
        (-5, "-5"),
        (1000.0, "1000.0"),
        ("", "''"),
        ("it's", "'it''s'"),
        ("C:\\x", "'C:\\x'"),
    ],
)
def test_default_literals(value, sql):
    assert database._default_sql(value) == sql


def test_a_not_null_column_whose_default_has_no_literal_is_skipped_not_crashed(monkeypatch, caplog):
    eng = _heal_one_column(monkeypatch, sa.Column("v", sa.Text, nullable=False, default="a\x00b"))
    with eng.connect() as c:
        cols = {r[1] for r in c.exec_driver_sql("PRAGMA table_info(t)")}
    assert "v" not in cols
    assert "needs a migration" in caplog.text
    eng.dispose()


def test_a_unique_index_over_a_healed_column_is_logged_not_built(monkeypatch, caplog):
    md = sa.MetaData()
    sa.Table(
        "t",
        md,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("u", sa.Text, nullable=False, default="x", unique=True, index=True),
        sa.Column("n", sa.Text, nullable=True, index=True),
    )
    monkeypatch.setattr(database, "Base", SimpleNamespace(metadata=md))
    eng = sa.create_engine("sqlite://", future=True)
    with eng.begin() as c:
        c.exec_driver_sql("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        c.exec_driver_sql("INSERT INTO t (id) VALUES (1), (2)")

    database._ensure_columns(eng)  # building ix_t_u would fail: both rows hold 'x'

    assert {i["name"] for i in sa.inspect(eng).get_indexes("t")} == {"ix_t_n"}
    assert "unique index ix_t_u" in caplog.text
    eng.dispose()


# --- engine_kwargs / get_db ------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    ["sqlite://", "sqlite:///:memory:", "sqlite:////tmp/x.db", "sqlite+pysqlite:///rel.db"],
)
def test_sqlite_urls_get_the_threadpool_and_lock_wait_args(url):
    assert database.engine_kwargs(url) == {
        "connect_args": {"check_same_thread": False, "timeout": 30}
    }


@pytest.mark.parametrize(
    "url",
    ["postgresql+psycopg://u:p@h/db", "postgresql://h/db", "mysql+pymysql://h/db"],
)
def test_server_urls_get_a_checked_pool(url):
    assert database.engine_kwargs(url) == {
        "pool_pre_ping": True,
        "pool_size": config.DB_POOL_SIZE,
        "max_overflow": config.DB_MAX_OVERFLOW,
    }


class _FakeSession:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


def test_get_db_closes_the_session_after_the_request(monkeypatch):
    fake = _FakeSession()
    monkeypatch.setattr(database, "SessionLocal", lambda: fake)
    gen = database.get_db()
    assert next(gen) is fake
    with pytest.raises(StopIteration):
        next(gen)
    assert fake.closed == 1


def test_get_db_closes_the_session_when_the_handler_raises(monkeypatch):
    fake = _FakeSession()
    monkeypatch.setattr(database, "SessionLocal", lambda: fake)
    gen = database.get_db()
    next(gen)
    with pytest.raises(RuntimeError):
        gen.throw(RuntimeError("handler failed"))
    assert fake.closed == 1
