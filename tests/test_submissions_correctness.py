"""Correctness tests for app/submissions.py called directly (no HTTP layer).

The route-level tests live in tests/test_submissions.py and
tests/test_security_review_2026_12_14.py. These call the module's functions with a real
SQLAlchemy session on the suite's throwaway SQLite DB and a recording fake in place of the
storage backend, so nothing is written to the asset directory and every blob write is visible.
No network, GPU, Blender or subprocess is involved.
"""

from __future__ import annotations

import json
import uuid

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import func, select

from app import ingest, submissions
from app.database import SessionLocal
from app.models import Generator, ModelOutput, Submission, Task
from app.seed import seed_all

# One ATOM record is the smallest asset validate_asset accepts; it keeps these tests off trimesh.
PDB = b"ATOM      1  CA  ALA A   1      11.104  13.207   2.100  1.00  0.00           C\n"

PROPERTY = settings(
    max_examples=40,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)


class RecordingStorage:
    """Stands in for app.storage.get_storage(): records every blob the module writes."""

    def __init__(self):
        self.saved: dict[str, bytes] = {}

    def save(self, rel_path: str, data: bytes) -> None:
        self.saved[rel_path] = data


def setup_module(_module):
    seed_all(force=True)


@pytest.fixture
def storage(monkeypatch):
    fake = RecordingStorage()
    monkeypatch.setattr(submissions, "get_storage", lambda: fake)
    return fake


@pytest.fixture
def task_id():
    with SessionLocal() as db:
        return db.execute(select(Task.id).order_by(Task.id)).scalars().first()


def _sid() -> str:
    return f"t-{uuid.uuid4().hex[:20]}"


def _pending(db, task_id: int, **kw) -> Submission:
    """A committed pending submission (storage must already be faked by the caller)."""
    fields = {"generator_slug": f"gen-{uuid.uuid4().hex[:12]}", "data": PDB, "ext": "pdb"}
    fields.update(kw)
    sub = submissions.create_submission(db, task_id, **fields)
    db.commit()
    return sub


# ------------------------------------------------------------ create_submission: stored blobs


def test_slot_no_longer_reserved_stores_nothing(storage, task_id):
    """A slot that was released (or already filled) is refused BEFORE the upload is written.

    Regression: the slot was checked after get_storage().save(), so the refusal left a blob in
    storage that no row points at and nothing ever deletes."""
    with SessionLocal() as db:
        slot = submissions.reserve_slot(db, _sid(), task_id, cap=5)
        assert slot is not None
        submissions.release_slot(db, slot)
        with pytest.raises(ingest.IngestError, match="no longer reserved"):
            submissions.create_submission(db, task_id, "orphan-gen", PDB, ext="pdb", slot=slot)
    assert storage.saved == {}


def test_unknown_slot_id_stores_nothing(storage, task_id):
    with SessionLocal() as db:
        missing = (db.execute(select(func.max(Submission.id))).scalar() or 0) + 10_000
        with pytest.raises(ingest.IngestError, match="no longer reserved"):
            submissions.create_submission(db, task_id, "orphan-gen", PDB, ext="pdb", slot=missing)
    assert storage.saved == {}


def test_unserializable_meta_stores_nothing(storage, task_id):
    """meta_json is built before the blob is written, so a meta that cannot be stored leaves no
    orphan (the route only passes parsed JSON, but the module does not rely on that)."""
    with SessionLocal() as db:
        with pytest.raises(TypeError):
            submissions.create_submission(
                db, task_id, "meta-gen", PDB, ext="pdb", meta={"x": object()}
            )
    assert storage.saved == {}


def test_reserved_slot_is_filled_and_blob_stored(storage, task_id):
    """Positive control: a live slot becomes the pending row and the blob is written once."""
    sid = _sid()
    with SessionLocal() as db:
        slot = submissions.reserve_slot(db, sid, task_id, cap=5)
        sub = submissions.create_submission(
            db, task_id, "slot-gen", PDB, ext="PDB", session_id=sid, slot=slot, title="t"
        )
        db.commit()
        assert sub.id == slot
        assert sub.status == "pending"
        assert sub.asset_format == "pdb"
        assert list(storage.saved) == [sub.asset_path]
        assert storage.saved[sub.asset_path] == PDB
        assert (
            db.execute(
                select(func.count(Submission.id)).where(Submission.session_id == sid)
            ).scalar()
            == 1
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"task_id": 10**9}, "Unknown task_id"),
        ({"generator_slug": ""}, "generator_slug is required"),
        ({"data": b"", "ext": "pdb"}, "no ATOM"),
        ({"ext": "exe"}, "Unsupported format"),
        ({"ext": "../../etc/passwd"}, "Unsupported format"),
    ],
)
def test_invalid_input_raises_ingest_error_and_stores_nothing(storage, task_id, kwargs, match):
    args = {"task_id": task_id, "generator_slug": "bad-gen", "data": PDB, "ext": "pdb"}
    args.update(kwargs)
    with SessionLocal() as db:
        with pytest.raises(ingest.IngestError, match=match):
            submissions.create_submission(db, **args)
    assert storage.saved == {}


# ------------------------------------------------------------ approve: generator identity


def test_approve_does_not_rename_an_existing_generator(storage, task_id):
    """A submitter-supplied generator_name names a generator the approval CREATES; it does not
    overwrite the display name of one that already exists under that slug.

    Regression: approve() passed generator_name to upsert_generator, which renames an existing
    row, so approving one community output under a curated generator's slug renamed it on every
    leaderboard and model page."""
    with SessionLocal() as db:
        gen = ingest.upsert_generator(db, f"curated-{uuid.uuid4().hex[:8]}", name="Curated Name")
        db.commit()
        sub = _pending(db, task_id, generator_slug=gen.slug, generator_name="Renamed By Submitter")
        out = submissions.approve(db, sub.id)
        db.commit()
        db.refresh(gen)
        assert out.generator_id == gen.id
        assert gen.name == "Curated Name"


def test_approve_names_a_new_generator_from_the_submission(storage, task_id):
    """Positive control: a slug with no generator yet is created with the submitted name."""
    slug = f"fresh-{uuid.uuid4().hex[:8]}"
    with SessionLocal() as db:
        sub = _pending(db, task_id, generator_slug=slug, generator_name="Fresh Gen", title="")
        out = submissions.approve(db, sub.id, note="ok")
        db.commit()
        gen = db.execute(select(Generator).where(Generator.slug == slug)).scalar_one()
        assert gen.name == "Fresh Gen"
        assert out.generator_id == gen.id
        task = db.get(Task, task_id)
        assert out.title == f"{task.title} — Fresh Gen"
        assert out.asset_path == sub.asset_path
        assert out.meta_json == sub.meta_json
        db.refresh(sub)
        assert (sub.status, sub.review_note, sub.model_output_id) == ("approved", "ok", out.id)
        assert sub.reviewed_at is not None


def test_approve_without_generator_name_falls_back_to_slug(storage, task_id):
    slug = f"noname-{uuid.uuid4().hex[:8]}"
    with SessionLocal() as db:
        sub = _pending(db, task_id, generator_slug=slug, title="Given title")
        out = submissions.approve(db, sub.id)
        db.commit()
        assert out.title == "Given title"
        gen = db.get(Generator, out.generator_id)
        assert gen.name == slug


# ------------------------------------------------------------ moderation races


@pytest.mark.parametrize(
    ("first", "second"),
    [("approve", "approve"), ("approve", "reject"), ("reject", "approve"), ("reject", "reject")],
)
def test_concurrent_moderation_acts_once(storage, task_id, first, second):
    """Two moderators (two sessions) acting on the same pending submission: the second loses.

    Regression: approve/reject read `status == "pending"` and then wrote, so two requests that
    both read before either committed both succeeded: approve+approve made two ModelOutputs from
    one blob, and approve+reject left the submission `rejected` with its output in the arena."""
    with SessionLocal() as setup:
        sub_id = _pending(setup, task_id).id
    s1, s2 = SessionLocal(), SessionLocal()
    try:
        # Both requests have read the row before either writes; holding the instances keeps
        # them in each session's identity map, as a handler mid-request does.
        seen = [s1.get(Submission, sub_id), s2.get(Submission, sub_id)]
        assert [s.status for s in seen] == ["pending", "pending"]
        getattr(submissions, first)(s1, sub_id)
        s1.commit()
        with pytest.raises(ingest.IngestError, match="already"):
            getattr(submissions, second)(s2, sub_id)
        s2.rollback()
    finally:
        s1.close()
        s2.close()
    with SessionLocal() as db:
        sub = db.get(Submission, sub_id)
        outputs = db.execute(
            select(func.count(ModelOutput.id)).where(ModelOutput.asset_path == sub.asset_path)
        ).scalar()
        assert sub.status == ("approved" if first == "approve" else "rejected")
        assert outputs == (1 if first == "approve" else 0)
        assert (sub.model_output_id is not None) == (first == "approve")


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_moderating_unknown_submission_is_ingest_error(action):
    with SessionLocal() as db:
        with pytest.raises(ingest.IngestError, match="Unknown submission"):
            getattr(submissions, action)(db, 10**9)


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_reserved_row_cannot_be_moderated(task_id, action):
    """A placeholder slot holds no asset; neither action may touch it."""
    with SessionLocal() as db:
        slot = submissions.reserve_slot(db, _sid(), task_id, cap=5)
        with pytest.raises(ingest.IngestError, match="already reserved"):
            getattr(submissions, action)(db, slot)
        db.rollback()
        row = db.get(Submission, slot)
        assert (row.status, row.model_output_id, row.reviewed_at) == ("reserved", None, None)
        submissions.release_slot(db, slot)


def test_reject_records_note_and_time(storage, task_id):
    with SessionLocal() as db:
        sub = _pending(db, task_id)
        out = submissions.reject(db, sub.id, note="blurry ✗ — 模糊")
        db.commit()
        db.refresh(out)
        assert (out.status, out.review_note, out.model_output_id) == (
            "rejected",
            "blurry ✗ — 模糊",
            None,
        )
        assert out.reviewed_at is not None


# ------------------------------------------------------------ slots and listing


def test_release_slot_never_deletes_a_filled_submission(storage, task_id):
    sid = _sid()
    with SessionLocal() as db:
        slot = submissions.reserve_slot(db, sid, task_id, cap=1)
        submissions.create_submission(db, task_id, "keep-gen", PDB, ext="pdb", slot=slot)
        db.commit()
        submissions.release_slot(db, slot)
        assert db.get(Submission, slot).status == "pending"


def test_list_submissions_filters_and_orders_newest_first(storage, task_id):
    with SessionLocal() as db:
        a = _pending(db, task_id)
        b = _pending(db, task_id)
        submissions.reject(db, a.id)
        db.commit()
        db.expire_all()  # read every row back from the DB, as a fresh request would
        pending = submissions.list_submissions(db, status="pending")
        assert all(s.status == "pending" for s in pending)
        assert b.id in {s.id for s in pending} and a.id not in {s.id for s in pending}
        rejected_ids = {s.id for s in submissions.list_submissions(db, status="rejected")}
        assert a.id in rejected_ids
        everything = submissions.list_submissions(db)
        assert {a.id, b.id} <= {s.id for s in everything}
        created = [s.created for s in everything]
        assert created == sorted(created, reverse=True)
        assert submissions.list_submissions(db, status="no-such-status") == []


# ------------------------------------------------------------ properties


@PROPERTY
@given(
    cap=st.integers(min_value=-2, max_value=4),
    ops=st.lists(st.sampled_from(["reserve", "release", "fill"]), max_size=12),
)
def test_slots_held_never_exceed_cap(storage, task_id, cap, ops):
    """Whatever the order of reserve / release / fill, a session never holds more than `cap`
    unmoderated rows, and reserve_slot answers None exactly when it holds `cap` already."""
    sid = _sid()
    held: list[int] = []
    with SessionLocal() as db:
        for op in ops:
            count = db.execute(
                select(func.count(Submission.id)).where(
                    Submission.session_id == sid, Submission.status.in_(("pending", "reserved"))
                )
            ).scalar()
            if op == "reserve":
                slot = submissions.reserve_slot(db, sid, task_id, cap)
                assert (slot is None) == (count >= cap)
                if slot is not None:
                    held.append(slot)
            elif op == "release" and held:
                submissions.release_slot(db, held.pop())
            elif op == "fill" and held:
                submissions.create_submission(
                    db, task_id, "prop-gen", PDB, ext="pdb", session_id=sid, slot=held.pop(0)
                )
                db.commit()
            after = db.execute(
                select(func.count(Submission.id)).where(
                    Submission.session_id == sid, Submission.status.in_(("pending", "reserved"))
                )
            ).scalar()
            assert after <= max(cap, 0)


_SERVER_KEYS = ["sha256", "submitted", "kind", "atoms"]
_json_scalar = st.none() | st.booleans() | st.integers() | st.text(max_size=20)


@PROPERTY
@given(
    meta=st.dictionaries(
        st.sampled_from(_SERVER_KEYS) | st.text(max_size=12), _json_scalar, max_size=6
    ),
    title=st.text(max_size=40),
    submitter=st.text(max_size=40),
)
def test_server_provenance_always_wins_over_meta(storage, task_id, meta, title, submitter):
    """Any submitter meta (unicode keys, keys that name server fields) is kept except where it
    collides with a server-computed key, which the server's value always overrides; the blob is
    stored once under submissions/<uuid hex>.<ext> and nothing else."""
    with SessionLocal() as db:
        sub = submissions.create_submission(
            db, task_id, "prov-gen", PDB, ext="pdb", meta=meta, title=title, submitter=submitter
        )
        db.rollback()
    stored = json.loads(sub.meta_json)
    assert stored["sha256"] == ingest.sha256(PDB)
    assert stored["submitted"] is True
    assert stored["kind"] == "molecular" and stored["atoms"] == 1
    for k, v in meta.items():
        if k not in _SERVER_KEYS:
            assert stored[k] == v
    (path,) = [p for p in storage.saved if p == sub.asset_path]
    head, name = path.split("/")
    stem, ext = name.split(".")
    assert head == "submissions" and ext == "pdb"
    assert len(stem) == 32 and int(stem, 16) >= 0
    storage.saved.clear()


@PROPERTY
@given(actions=st.lists(st.sampled_from(["approve", "reject"]), min_size=1, max_size=5))
def test_a_submission_is_moderated_exactly_once(storage, task_id, actions):
    """For any sequence of moderation calls only the first succeeds; the final state matches it
    and an approval yields exactly one ModelOutput."""
    with SessionLocal() as db:
        sub = _pending(db, task_id)
        first, *rest = actions
        getattr(submissions, first)(db, sub.id)
        db.commit()
        for action in rest:
            with pytest.raises(ingest.IngestError, match="already"):
                getattr(submissions, action)(db, sub.id)
            db.rollback()
        db.refresh(sub)
        outputs = db.execute(
            select(func.count(ModelOutput.id)).where(ModelOutput.asset_path == sub.asset_path)
        ).scalar()
        assert sub.status == ("approved" if first == "approve" else "rejected")
        assert outputs == (1 if first == "approve" else 0)


def test_reserve_slot_takes_a_per_session_advisory_lock_on_postgres(task_id, monkeypatch):
    """On Postgres two READ COMMITTED statements can see the same count, so reserve_slot takes a
    transaction-scoped advisory lock keyed on the session first. The dialect is faked (no
    Postgres in the suite) and the lock statement intercepted; the INSERT still runs on SQLite."""
    from types import SimpleNamespace

    sid = _sid()
    with SessionLocal() as db:
        real_execute = db.execute
        locks: list[dict] = []

        def execute(stmt, params=None, *a, **kw):
            if "pg_advisory_xact_lock" in str(stmt):
                locks.append(params)
                return None
            return real_execute(stmt, params, *a, **kw)

        real_get_bind = db.get_bind
        fake_pg = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
        # reserve_slot asks get_bind() with no arguments; the ORM's own calls pass a mapper.
        monkeypatch.setattr(
            db, "get_bind", lambda *a, **k: fake_pg if not (a or k) else real_get_bind(*a, **k)
        )
        monkeypatch.setattr(db, "execute", execute)
        slot = submissions.reserve_slot(db, sid, task_id, cap=1)
        assert slot is not None
        assert locks == [{"k": f"submit-slot:{sid}"}]
        monkeypatch.undo()
        submissions.release_slot(db, slot)
