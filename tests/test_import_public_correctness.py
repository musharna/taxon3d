"""Correctness review of scripts/import_public.py: regressions for the two bugs it found.

1. **A transient fault on the existence HEAD ended the run.** `_upload_assets` asks
   `storage.size(rel)` before every PUT, and the S3 backend's `size()` re-raises every non-404
   ClientError and every transport error (it must: a 5xx is not "absent"). That HEAD rides the
   same flaky link as the PUT the retry loop was written for, but it sat OUTSIDE the loop, so
   one corrupted TLS record on a HEAD killed a multi-GB release exactly the way the docstring
   says the retry prevents ("keeps a transient network fault from ending the run at all").

2. **`import_bundle` never disposed the engine it built.** Every call left its pooled
   connection open: a file handle on a SQLite target until garbage collection, a live
   server-side session on Postgres. That includes the failure paths, where the caller cannot
   reach the engine to close it.

All storage here is in-process; no network, no Postgres, no real sleep.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from scripts import import_public


class _FlakyHeadStorage:
    """Storage whose `size()` HEAD fails N times per key before answering, like S3 over a bad
    link. `save()` always succeeds so the only fault in play is the HEAD."""

    remote = True

    def __init__(self, head_failures: dict[str, int]):
        self.objects: dict[str, bytes] = {}
        self.head_failures = dict(head_failures)
        self.head_calls: list[str] = []

    def size(self, rel):
        self.head_calls.append(rel)
        if self.head_failures.get(rel, 0) > 0:
            self.head_failures[rel] -= 1
            raise OSError(f"SSLV3_ALERT_BAD_RECORD_MAC on HEAD {rel}")
        return len(self.objects[rel]) if rel in self.objects else None

    def read(self, rel):
        return self.objects[rel]

    def save(self, rel, data):
        self.objects[rel] = data


def _bundle(tmp_path, files: dict[str, bytes] | None = None, tables: dict | None = None):
    b = tmp_path / "bundle"
    (b / "assets").mkdir(parents=True)
    (b / "gt").mkdir()
    for rel, data in (files or {"sub/o0.glb": b"glb0", "sub/o1.glb": b"glb1"}).items():
        p = b / "assets" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    rows = json.dumps(tables or {}, indent=0, sort_keys=True).encode()
    (b / "rows.json").write_bytes(rows)
    (b / "manifest.json").write_text(json.dumps({"sha256": hashlib.sha256(rows).hexdigest()}))
    return b


@pytest.fixture
def no_sleep(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(import_public.time, "sleep", slept.append)
    return slept


# --- 1. the existence HEAD is retried like the PUT ---------------------------------------------


def test_a_transient_fault_on_the_head_is_retried_not_fatal(tmp_path, no_sleep):
    b = _bundle(tmp_path)
    st = _FlakyHeadStorage(head_failures={"sub/o1.glb": 2})

    counts = import_public._upload_assets(b, st)

    assert counts == {"uploaded": 2, "already_present": 0, "replaced": 0}
    assert st.objects["sub/o1.glb"] == b"glb1"
    assert st.head_calls.count("sub/o1.glb") == 3, "two failed HEADs, then the one that answered"
    assert no_sleep == [2, 4], "the HEAD retries back off like the PUT retries"


def test_a_head_retry_still_skips_an_identical_object(tmp_path, no_sleep):
    """The retried HEAD's answer must still drive the skip decision: an object already present
    with the bundle's size is skipped once the HEAD finally answers, not blindly re-PUT."""
    b = _bundle(tmp_path)
    st = _FlakyHeadStorage(head_failures={"sub/o0.glb": 1})
    st.objects["sub/o0.glb"] = b"glb0"

    counts = import_public._upload_assets(b, st)

    assert counts == {"uploaded": 1, "already_present": 1, "replaced": 0}


def test_a_persistent_head_fault_still_raises(tmp_path, no_sleep):
    """Positive control for the loud path: a HEAD that never answers (bad credentials, missing
    bucket) must end the run with the real error, after the same number of attempts as a PUT."""
    b = _bundle(tmp_path)
    st = _FlakyHeadStorage(head_failures={"sub/o0.glb": 99})

    with pytest.raises(OSError, match="BAD_RECORD_MAC"):
        import_public._upload_assets(b, st)
    assert st.head_calls.count("sub/o0.glb") == 4
    assert "sub/o0.glb" not in st.objects


# --- 2. import_bundle releases its engine ------------------------------------------------------


@pytest.fixture
def engines(monkeypatch):
    """Record every engine import_bundle builds, so the test can inspect its pool afterwards."""
    built = []
    real = import_public.create_engine

    def spy(*a, **k):
        eng = real(*a, **k)
        built.append(eng)
        return eng

    monkeypatch.setattr(import_public, "create_engine", spy)
    return built


class _MemStorage:
    remote = True

    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def size(self, rel):
        return len(self.objects[rel]) if rel in self.objects else None

    def save(self, rel, data):
        self.objects[rel] = data


def test_import_bundle_disposes_its_engine(tmp_path, engines):
    b = _bundle(tmp_path, tables={"category": [{"id": 1, "slug": "c", "name": "C"}]})
    url = f"sqlite:///{tmp_path / 'public.db'}"

    counts = import_public.import_bundle(b, database_url=url, storage=_MemStorage())

    assert counts["category"] == 1  # positive control: the import really ran
    assert len(engines) == 1
    assert engines[0].pool.checkedin() == 0, "import_bundle left a pooled connection open"


def test_import_bundle_disposes_its_engine_when_the_row_phase_fails(tmp_path, engines, monkeypatch):
    """The failure path matters most: the caller never sees the engine, so only import_bundle
    can close it."""
    b = _bundle(tmp_path, tables={"category": [{"id": 1, "slug": "c", "name": "C"}]})

    def boom(eng, tables):
        raise RuntimeError("board reload failed")

    monkeypatch.setattr(import_public, "replace_board_caches", boom)

    with pytest.raises(RuntimeError, match="board reload failed"):
        import_public.import_bundle(
            b, database_url=f"sqlite:///{tmp_path / 'p.db'}", storage=_MemStorage()
        )
    assert engines[0].pool.checkedin() == 0


def test_zero_attempts_is_refused_rather_than_uploading_nothing(tmp_path):
    """`attempts=0` used to skip the retry loop entirely: no PUT, no error, and a count that
    read as a clean pass. A retry budget that cannot try once is a caller bug; say so."""
    b = _bundle(tmp_path)
    with pytest.raises(ValueError, match="attempts must be >= 1"):
        import_public._upload_assets(b, _MemStorage(), attempts=0)


def test_one_attempt_uploads_with_no_retry(tmp_path, no_sleep):
    """Positive control for the boundary: attempts=1 is a single try, no backoff."""
    b = _bundle(tmp_path)
    st = _MemStorage()
    assert import_public._upload_assets(b, st, attempts=1)["uploaded"] == 2
    assert no_sleep == []


@pytest.mark.parametrize(
    ("synced", "expected"), [({}, None), ({"vote": 461}, 1), ({"vote": 461, "task": 9}, 2)]
)
def test_import_reports_how_many_sequences_it_advanced(tmp_path, monkeypatch, synced, expected):
    """A lagging sequence fixed at import time is named in the counts; none fixed, no key."""
    b = _bundle(tmp_path)
    monkeypatch.setattr(import_public, "sync_id_sequences", lambda conn: dict(synced))

    counts = import_public.import_bundle(
        b, database_url=f"sqlite:///{tmp_path / 'p.db'}", storage=_MemStorage()
    )

    assert counts.get("sequences_synced") == expected
