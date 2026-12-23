"""Pytest bootstrap: isolate the test DB + assets into a temp dir before app import."""

import os
import re
import sys
import shutil
import tempfile
from pathlib import Path


# SAFETY GUARD: refuse to run if the DB has been pointed at a non-throwaway target. The suite
# drops/recreates tables and would WIPE it — this exact mistake destroyed the study DB on
# 2026-06-28 (pytest run with BIO3D_DATABASE_URL=…/arena-study.db). Tests isolate into a temp
# dir below, so these vars should never be set for a test run. NOTE: inlined (not imported from
# app.config) on purpose — importing app here, before the setdefaults below, would freeze config
# at the wrong env values. The same logic is unit-tested via app.config.is_safe_test_db_target.
def _is_safe_test_db_target(value: str | None) -> bool:
    if not value:
        return True
    low = value.lower()
    if any(marker in low for marker in (":memory:", "/tmp/", "bio3d_test_")):  # nosec B108 - '/tmp/' is a substring the safe-target check matches, not a path written to
        return True
    # "test"/"tests" only as a whole path or filename token (bounded by / _ - . or a string
    # end): `./test.db`, `tests/`, `test_arena.db` pass; `latest/` and `contest/` do not.
    return re.search(r"(?:^|[/_\-.])tests?(?:$|[/_\-.])", low) is not None


# Guard exactly the variables that choose the database — the same set app.envfile refuses to
# take from a .env. BIO3D_DATA_DIR belongs here because app.config derives DB_PATH from it.
# app.envfile is stdlib-only and app/__init__.py imports nothing, so this does NOT freeze config.
from app.envfile import DB_DESTINATION_VARS  # noqa: E402

GUARDED_DB_VARS = tuple(sorted(DB_DESTINATION_VARS))

for _var in GUARDED_DB_VARS:
    _val = os.environ.get(_var)
    if not _is_safe_test_db_target(_val):
        sys.stderr.write(
            f"\n*** REFUSING TO RUN TESTS: {_var}={_val!r} is a non-throwaway DB.\n"
            "    The suite drops/recreates tables and would WIPE it. Unset it (the suite\n"
            "    isolates into a temp DB automatically) or use a :memory:/tmp/test DB.\n\n"
        )
        raise SystemExit(2)

_tmp = Path(tempfile.mkdtemp(prefix="bio3d_test_"))
os.environ.setdefault("BIO3D_DATA_DIR", str(_tmp))
os.environ.setdefault("BIO3D_ADMIN_TOKEN", "test-token")
os.environ.setdefault("BIO3D_BT_BOOTSTRAP", "20")  # keep bootstrap cheap in tests
# Disable random gold injection by default so non-integrity tests are deterministic;
# test_integrity.py sets config.GOLD_RATE explicitly where it needs gold checks.
os.environ.setdefault("BIO3D_GOLD_RATE", "0")

# Seed reference photos into the isolated test ASSET_DIR so tests that read them (e.g.
# test_generate_multiview_recon) don't have to skip or set BIO3D_DATA_DIR externally.
# Source: real data/assets/reference/ (gitignored); skip gracefully if absent (CI without data).
_real_ref = Path(__file__).resolve().parent / "data" / "assets" / "reference"
_test_ref = Path(os.environ["BIO3D_DATA_DIR"]) / "assets" / "reference"
_test_ref.mkdir(parents=True, exist_ok=True)
for _slug in ("arabidopsis", "pinus", "tomato", "rose", "soybean"):
    for _ext in (".jpg", ".json"):
        _src = _real_ref / f"{_slug}_ref{_ext}"
        _dst = _test_ref / f"{_slug}_ref{_ext}"
        if _src.exists() and not _dst.exists():
            shutil.copy(_src, _dst)


import pytest  # noqa: E402  (after the temp-dir/env bootstrap above, by design)


def pytest_configure(config):
    """Two adjustments for a mutmut run; both do nothing in any other.

    The stats marker stays out of the processes the tests start: a child that inherits
    MUTANT_UNDER_TEST=stats looks for a [tool.mutmut] config in its own working directory and
    dies there. mutmut (3.8+) holds the marker in the process as well, so stats are unaffected.

    A worker is titled with its mutant, as mutmut's fork mode does and its forkserver mode does
    not: the nightly reads the titles to see which mutants its time cap cut off.
    """
    if "mutmut" not in sys.modules:
        return
    import setproctitle  # installed with mutmut

    # The first call finds the title's memory, and only while the environment is where the
    # process started with it: a test module that rebuilds os.environ moves it.
    setproctitle.getproctitle()
    mutant = os.environ.get("MUTANT_UNDER_TEST", "")
    if mutant == "stats":
        del os.environ["MUTANT_UNDER_TEST"]
    elif "__mutmut_" in mutant:
        setproctitle.setproctitle(f"mutmut: {mutant}")


@pytest.fixture(autouse=True)
def _reset_asset_caches():
    """Drop the process-wide storage singleton and gallery-manifest cache around every test.

    Both are `lru_cache`s that are correct in production — config is fixed at boot and the
    reference gallery only changes with a new bundle or image — and wrong across tests, which
    routinely repoint `config.ASSET_DIR` at a tmp_path. Without this the storage backend keeps
    the root it was built with on first use, so a later `monkeypatch.setattr(config,
    "ASSET_DIR", ...)` silently has no effect and the test reads someone else's fixture.
    """
    from app import integrity, service
    from app.storage import get_storage

    get_storage.cache_clear()
    service.reference_gallery_cache_clear()
    # The whole suite is one client IP; the per-IP caps (votes, and since 2026-09-04 ballot
    # requests) would otherwise saturate mid-run and turn later /api/next calls into 429s.
    integrity.reset_rate_limits()
    yield
    get_storage.cache_clear()
    service.reference_gallery_cache_clear()


@pytest.fixture(autouse=True)
def _reset_commission_db(request):
    """Isolate commission tests by resetting the database before each test."""
    # Only reset for commission_ingest tests to ensure they have a clean database
    if "test_commission_ingest" in request.node.nodeid:
        from app.database import Base, engine

        # Dropping every table is whole-schema surgery, not DML — per-statement FK checks are
        # meaningless when the referents are being removed too. It also cannot be ordered
        # safely: task ↔ model_output is a reference cycle and SQLite has no ALTER to break it,
        # so SQLAlchemy cannot sort the DROPs (it says so, as an SAWarning). With enforcement
        # on, the first DROP whose referents still exist fails and leaves the schema half torn
        # down, which then errors every later test in the run.
        #
        # AUTOCOMMIT because `PRAGMA foreign_keys` is a silent no-op inside a transaction, and
        # restore it in a finally: this connection goes back to the pool, and the connect-time
        # listener in app/database.py fires only for NEW connections — so a stale OFF would
        # leak enforcement-off into whatever checks out next.
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
            try:
                Base.metadata.drop_all(bind=conn)
                Base.metadata.create_all(bind=conn)
            finally:
                conn.exec_driver_sql("PRAGMA foreign_keys=ON")
    yield


@pytest.fixture
def db_session():
    """Per-test isolated ``Session`` on the suite's shared (temp-dir) engine.

    ``app.database.engine`` is a single engine for the whole run (see the temp-dir
    setup above), so a plain ``SessionLocal()`` would let rows from one test leak into
    the next. Instead bind a dedicated ``Session`` to its own connection + outer
    transaction, and roll that transaction back on teardown -- nothing the test wrote
    survives past it. Prefer ``db.flush()`` over ``db.commit()`` in tests using this
    fixture (flush is enough to assign PKs); an explicit ``db.commit()`` would end the
    isolation transaction early and persist rows into later tests.
    """
    from sqlalchemy.orm import sessionmaker

    from app.database import engine, init_db

    init_db()
    connection = engine.connect()
    transaction = connection.begin()
    session = sessionmaker(bind=connection, autoflush=False, expire_on_commit=False, future=True)()
    try:
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()
