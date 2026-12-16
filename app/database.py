"""SQLAlchemy engine + session factory. SQLite for the MVP; swap DATABASE_URL for Postgres."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Connection
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from . import config

logger = logging.getLogger(__name__)

config.ensure_dirs()


def engine_kwargs(url: str) -> dict:
    """create_engine args by dialect.

    SQLite (single-file dev): share the connection across FastAPI's threadpool, and wait up
    to 30s for a write lock (``timeout``→busy_timeout) instead of failing instantly — so a
    batch scorer's brief per-output write never 500s a concurrent arena request.
    Postgres/MySQL (production): a real connection pool with liveness checks so the
    app survives idle-connection drops and many concurrent workers.
    """
    if url.startswith("sqlite"):
        return {"connect_args": {"check_same_thread": False, "timeout": 30}}
    return {
        "pool_pre_ping": True,  # validate connections before use (drop stale ones)
        "pool_size": config.DB_POOL_SIZE,
        "max_overflow": config.DB_MAX_OVERFLOW,
    }


# Re-exported so existing callers keep working; the single implementation lives in config,
# applied where the URL enters the process so EVERY engine inherits it — including the ones
# scripts build for themselves. See config.normalize_database_url for why.
normalize_database_url = config.normalize_database_url

# config.DATABASE_URL is already normalised; this alias just keeps the name available here.
DATABASE_URL = config.DATABASE_URL
engine = create_engine(DATABASE_URL, future=True, **engine_kwargs(DATABASE_URL))

if config.DATABASE_URL.startswith("sqlite"):

    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _record):  # noqa: ANN001
        """WAL so readers never block on the single writer; NORMAL sync is durable enough
        for a dev arena and far faster; busy_timeout backstops the connect-arg timeout.

        foreign_keys=ON because SQLite parses `REFERENCES` and then ignores it unless this is
        set — per connection, every connection. Without it every FK in models.py is decorative
        and a parent delete strands its children instead of being refused: that is how 45
        judge_vote rows and 12 calibration_pair rows were orphaned (the latter 500'd a live
        page). Both were fixed by purging the rows, which is remediation — this is the
        mechanism. Enforcement is checked at DML time only, so it never retroactively
        invalidates an existing DB; both live DBs measured 0 violations when this landed."""
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=30000")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()


_session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)

_schema_ready = False
# Serialises the first heal across threads: FastAPI's threadpool (or a script's workers) can open
# their first sessions at the same moment, and every one of them used to run init_db() at once.
# Re-entrant so a heal that itself opens a session cannot deadlock on it.
_schema_lock = threading.RLock()


def _ensure_schema_once() -> None:
    """Self-heal the schema the first time ANY session is opened — app boot, a standalone
    script, or a test — so no entry point has to remember to call init_db(). The recurring,
    money-losing failure this prevents: a generate_* script runs paid image→3D API calls and
    then dies at the DB write because the study DB predated a new column (create_all never adds
    columns to existing tables). Runs init_db() once per process; idempotent. The flag is set
    only AFTER init_db() succeeds so a transient failure retries on the next session."""
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if _schema_ready:  # another thread healed it while this one waited
            return
        init_db()
        _schema_ready = True


def SessionLocal(*args, **kwargs) -> Session:
    """Session factory that self-heals the schema on first use (see _ensure_schema_once).
    Callable-compatible drop-in for the underlying sessionmaker; `SessionLocal()` and
    `with SessionLocal() as db:` both work exactly as before."""
    _ensure_schema_once()
    return _session_factory(*args, **kwargs)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a scoped session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def _sqlite_schema_txn(bind) -> Iterator[Connection]:  # noqa: ANN001
    """One SQLite write transaction around a schema check AND the change it decides on.

    pysqlite opens a transaction only before INSERT/UPDATE/DELETE, so without this every DDL
    statement here autocommitted on its own. Two consequences, both seen: a rebuild whose row copy
    failed had already committed its RENAME and CREATE, stranding the rows in the stale table
    behind an empty one the next boot took as current; and two processes healing one file both
    read "missing" and both altered, the second dying on "duplicate column name" or "table
    already exists". BEGIN IMMEDIATE takes the write lock before the first read (busy_timeout
    makes a second healer wait for it, then see the healed schema), and any failure rolls the
    whole heal back.

    Foreign-key enforcement is suspended for the transaction, as SQLite's documented table-rebuild
    procedure requires: the rows being moved were written before enforcement existed, and a legacy
    row whose parent was deleted must be carried across, not abort the rebuild. It is a
    per-connection setting that cannot change inside a transaction, so it is switched off before
    BEGIN and back on after, before the connection returns to the pool.

    Given a Connection, the caller already owns the transaction and it is used as-is."""
    if isinstance(bind, Connection):
        yield bind
        return
    with bind.connect() as conn:
        fk_on = bool(conn.exec_driver_sql("PRAGMA foreign_keys").scalar())
        if fk_on:
            conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
        conn.commit()  # end SQLAlchemy's autobegun (driver-level empty) transaction
        try:
            with conn.begin():
                conn.exec_driver_sql("BEGIN IMMEDIATE")
                yield conn
        finally:
            if fk_on:
                conn.exec_driver_sql("PRAGMA foreign_keys=ON")
                conn.commit()


def _default_sql(value) -> str | None:  # noqa: ANN001
    """The SQL literal for a scalar Python column default, or None when it has none.

    Not repr(): Python's string syntax is not SQL's. repr() doubled every backslash, wrote a
    newline as the two characters `\\n`, and turned a str-enum default into `<Kind.X: 'x'>`, a
    syntax error. SQL needs only the single quote doubled. bool is tested before int because it
    is one; enum members go through their int/float/str base. Non-finite floats and strings
    holding NUL have no literal that ALTER TABLE ... DEFAULT accepts, so they count as no default."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(int(value))
    if isinstance(value, float):
        return repr(float(value)) if math.isfinite(value) else None
    if isinstance(value, str):
        if "\x00" in value:
            return None
        return "'" + str.replace(value, "'", "''") + "'"
    return None


def _ensure_columns(engine) -> None:  # noqa: ANN001
    """create_all does not add columns to existing tables; diff EVERY model table against the DB
    and ADD any missing additive column so a pre-existing / restored SQLite DB self-heals on boot.

    Model-driven (not a hardcoded list) — the hardcoded version drifted from the models and let
    voter_session.user_id (and hidden_at, generator.paradigm before it) break the app on a stale
    DB. Only columns that can be added safely are healed: a NULLABLE column, or one with a scalar
    Python default (embedded as a literal DEFAULT so a NOT NULL column is fillable). A NOT NULL
    column with only a callable/no default needs a real migration and is logged, not force-added.

    A healed column also gets the non-unique indexes the model declares over it: create_all builds
    a table's indexes only when it builds the table, so without this a healed DB silently lacked
    them. A UNIQUE index over a healed column is logged, not built: every existing row holds the
    same default, so it could only fail.

    Takes an engine (own write transaction, see _sqlite_schema_txn) or a Connection already in one."""
    from . import models  # noqa: F401  (registers tables on Base.metadata)

    with _sqlite_schema_txn(engine) as conn:
        db_tables = {
            r[0] for r in conn.exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table'")
        }
        for table in Base.metadata.tables.values():
            if table.name not in db_tables:
                continue  # a wholly-missing table is create_all's job, not ours
            have = {row[1] for row in conn.exec_driver_sql(f"PRAGMA table_info({table.name})")}
            added: set[str] = set()
            for col in table.columns:
                if col.name in have:
                    continue
                coltype = col.type.compile(conn.dialect)
                literal = _default_sql(getattr(col.default, "arg", None))
                if literal is not None:
                    default_sql = f" DEFAULT {literal}"
                elif col.nullable:
                    default_sql = ""
                else:
                    logger.warning(
                        "schema drift: %s.%s is NOT NULL with no scalar default — needs a "
                        "migration, skipping self-heal",
                        table.name,
                        col.name,
                    )
                    continue
                conn.exec_driver_sql(
                    f"ALTER TABLE {table.name} ADD COLUMN {col.name} {coltype}{default_sql}"
                )
                added.add(col.name)
                logger.info("self-healed missing column %s.%s", table.name, col.name)
            for idx in table.indexes:
                idx_cols = {c.name for c in idx.columns}
                if not idx_cols & added or not idx_cols <= have | added:
                    continue
                if idx.unique:
                    logger.warning(
                        "schema drift: unique index %s covers self-healed column(s) %s — needs a "
                        "migration, not building it",
                        idx.name,
                        ", ".join(sorted(idx_cols & added)),
                    )
                    continue
                idx.create(bind=conn, checkfirst=True)
                logger.info("self-healed missing index %s", idx.name)


def _ensure_commission_attempt_identity(engine) -> None:  # noqa: ANN001
    """Rebuild commission_attempt when it still carries the OLD UNIQUE(model_id, task_id).

    An attempt is a MEASUREMENT of a cell under a named harness, so its identity is
    (model_id, task_id, protocol) — see models.CommissionAttempt. A DB created before that was true
    asserts a cell can be measured once, ever, which forbids the very re-run the protocol change
    exists to run.

    This is the one schema fix _ensure_columns structurally cannot make: it only ADDs columns, and
    SQLite cannot ALTER a constraint at all — changing one means rebuilding the table. So: rename
    the stale table aside, let the ORM's own metadata create the correct one (no hand-written DDL to
    drift from the model), copy every row across, drop the stale one. Lossless by construction — the
    legacy rows are the evidence for why the protocol changed, and a migration that dropped them to
    make room would be deleting the finding.

    Atomic: the check and the whole rebuild run in one write transaction with foreign-key
    enforcement suspended (see _sqlite_schema_txn), so a copy that fails leaves the stale table
    exactly as it was for the next boot to retry, and a legacy row whose parent row is gone is
    carried across like any other.

    Idempotent: a DB whose unique index already spans protocol is left untouched."""
    from . import models  # noqa: F401  (registers the table on Base.metadata)

    name = "commission_attempt"
    table = Base.metadata.tables[name]
    stale_name = f"{name}_stale"
    with _sqlite_schema_txn(engine) as conn:
        tables = {
            r[0] for r in conn.exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if name not in tables:
            return  # create_all's job — it will build the correct constraint

        # Every cursor is drained into a list before the next statement runs: DDL against a table
        # whose PRAGMA cursor is still open locks it ("database table is locked").
        indexes = list(conn.exec_driver_sql(f"PRAGMA index_list({name})"))
        stale = any(
            idx[2]  # unique?
            and {r[2] for r in conn.exec_driver_sql(f"PRAGMA index_info({idx[1]})")}
            == {"model_id", "task_id"}
            for idx in indexes
        )
        if not stale:
            return

        have = {r[1] for r in conn.exec_driver_sql(f"PRAGMA table_info({name})")}
        carried = [c.name for c in table.columns if c.name in have]

        conn.exec_driver_sql(f"ALTER TABLE {name} RENAME TO {stale_name}")
        # SQLite does not rename a table's indexes along with it, so the stale table still owns the
        # names the new table is about to claim (ix_commission_attempt_model_id, ...). Drop the
        # explicitly created ones (origin 'c'); the constraint's own auto-indexes are unnamed and go
        # with the table. The stale table is dropped moments later, so nothing is lost.
        for idx in list(conn.exec_driver_sql(f"PRAGMA index_list({stale_name})")):
            if idx[3] == "c":
                conn.exec_driver_sql(f"DROP INDEX {idx[1]}")

        table.create(bind=conn)
        cols_sql = ", ".join(carried)
        conn.exec_driver_sql(f"INSERT INTO {name} ({cols_sql}) SELECT {cols_sql} FROM {stale_name}")  # nosec B608 - table name is a constant; column names come from the ORM table definition
        conn.exec_driver_sql(f"DROP TABLE {stale_name}")
        logger.info("rebuilt %s: identity is now (model_id, task_id, protocol)", name)


def ensure_schema(target_engine=None) -> None:  # noqa: ANN001
    """Bring a DB up to the current schema: create missing tables, and — on SQLite only — ADD
    missing additive columns and rebuild any table whose CONSTRAINTS are stale. Idempotent.

    Takes an engine so a tool that writes a DB other than this process's own (scripts that promote
    into the study DB) can heal its target instead of failing on a schema it never booted.

    The two repairs are gated on the dialect because they exist for a problem only a single-file
    SQLite database has: it gets copied between checkouts, restored from snapshots, and handed
    around, so it drifts behind the models, and the repairs read `sqlite_master` / `PRAGMA
    table_info` to catch it up. Postgres has no `sqlite_master`, so running them there is not
    merely pointless — it raises UndefinedTable on the boot path, which is exactly how the first
    public deploy died in a restart loop (2026-07-28). Managed Postgres drifts through migrations,
    not through file copies; `create_all` is the whole of what belongs here.

    Gating inside ensure_schema rather than at the call site is deliberate: every entry point —
    app boot, promotion scripts, tests — reaches the schema through this one function, so the fix
    holds for all of them and a future caller cannot reintroduce the crash by forgetting.

    On SQLite all three steps share one write transaction (_sqlite_schema_txn): each one checks
    the schema and then changes it, and two processes doing that on one file at once used to
    collide ("table ... already exists", "duplicate column name")."""
    from . import models  # noqa: F401  (import registers models on Base.metadata)

    eng = target_engine if target_engine is not None else engine
    if eng.dialect.name != "sqlite":
        Base.metadata.create_all(bind=eng)
        return
    with _sqlite_schema_txn(eng) as conn:
        Base.metadata.create_all(bind=conn)
        _ensure_columns(conn)
        _ensure_commission_attempt_identity(conn)


def init_db() -> None:
    """Self-heal this process's own DB. Idempotent."""
    ensure_schema(engine)
