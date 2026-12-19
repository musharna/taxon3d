"""Retry / idempotency audit: the same operation run twice, a run resumed after a crash part-way,
and retry/backoff loops run until they give up.

Covers the bounded-retry loops and resumable passes that spend money or touch durable state:

- `app.database._ensure_commission_attempt_identity`, the one table rebuild the self-heal does;
- `scripts.judge_vlm.submit_batch` and `run_batch_api`, the Message Batches path of the VLM judge;
- the paid submit POSTs of `app.image3d`'s fal, Replicate and NVS transports;
- `scripts.import_public._upload_assets`, the resumable bundle upload;
- `app.commission.run_batch`, resumed after the harness dies part-way;
- `app.database._ensure_schema_once`, after a failed first init.

Every network, API, Blender and sleep call is a recording stand-in; nothing is billed, started,
fetched or waited for. A test marked xfail(strict=True) reproduces a bug on the current code and
names it in its reason; it turns into an XPASS (a failure under strict) once the bug is fixed.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx
import pytest
import trimesh
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

import app.database as database
import scripts.judge_vlm as jv
from app import commission, image3d
from app.database import Base, ensure_schema
from app.models import (
    CalibrationPair,
    Category,
    CommissionAttempt,
    Criterion,
    Generator,
    JudgeVote,
    ModelOutput,
    Task,
)
from app.storage import LocalStorageBackend
from scripts import import_public

# --------------------------------------------------------------------------------------------
# app.database: the commission_attempt rebuild, run twice and resumed after a crash
# --------------------------------------------------------------------------------------------

# The pre-protocol table as the live sweep DB carried it (same DDL as test_schema_selfheal.py).
_LEGACY_DDL = """
CREATE TABLE commission_attempt (
    id INTEGER NOT NULL,
    task_id INTEGER NOT NULL,
    model_id VARCHAR(128) NOT NULL,
    generator_id INTEGER,
    output_id INTEGER,
    status VARCHAR(20) NOT NULL,
    error TEXT NOT NULL,
    script TEXT NOT NULL,
    mesh_stats_json TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    created DATETIME NOT NULL,
    PRIMARY KEY (id),
    CONSTRAINT uq_commission_attempt UNIQUE (model_id, task_id),
    FOREIGN KEY(task_id) REFERENCES task (id),
    FOREIGN KEY(generator_id) REFERENCES generator (id),
    FOREIGN KEY(output_id) REFERENCES model_output (id)
)
"""

_LEGACY_ROWS = (
    "INSERT INTO commission_attempt "
    "(id, task_id, model_id, status, error, script, mesh_stats_json, duration_ms, created) VALUES "
    "(1, 7, 'x-ai/grok-4.20', 'invalid_mesh', 'Traceback', 'import bpy', '{}', 900, '2026-07-13'),"
    "(2, 8, 'openai/gpt-5', 'ok', '', 'import bpy', '{}', 1200, '2026-07-13')"
)

_EXPECTED_ROWS = [
    (1, 7, "x-ai/grok-4.20", "invalid_mesh", "legacy"),
    (2, 8, "openai/gpt-5", "ok", "legacy"),
]


@pytest.fixture
def legacy_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}", future=True)
    with engine.begin() as conn:
        conn.exec_driver_sql(_LEGACY_DDL)
        conn.exec_driver_sql(
            "CREATE INDEX ix_commission_attempt_model_id ON commission_attempt (model_id)"
        )
        conn.exec_driver_sql(_LEGACY_ROWS)
    yield engine
    engine.dispose()


def _commission_tables(engine) -> list[str]:
    with engine.begin() as conn:
        return sorted(
            r[0]
            for r in conn.exec_driver_sql(
                "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'commission%'"
            )
        )


def _attempt_rows(engine) -> list[tuple]:
    with engine.begin() as conn:
        return [
            tuple(r)
            for r in conn.exec_driver_sql(
                "SELECT id, task_id, model_id, status, protocol FROM commission_attempt ORDER BY id"
            )
        ]


def test_rebuilding_the_attempt_table_twice_keeps_every_row_once(legacy_engine):
    ensure_schema(legacy_engine)
    assert _attempt_rows(legacy_engine) == _EXPECTED_ROWS
    assert _commission_tables(legacy_engine) == ["commission_attempt"]

    ensure_schema(legacy_engine)  # the second boot: already rebuilt, so left alone

    assert _attempt_rows(legacy_engine) == _EXPECTED_ROWS
    assert _commission_tables(legacy_engine) == ["commission_attempt"]


@pytest.mark.xfail(
    strict=True,
    reason="database.py:196 rebuild is not atomic on SQLite: a crash after the RENAME leaves every "
    "legacy row in commission_attempt_stale, and the next boot creates an empty table and stops",
)
def test_a_rebuild_killed_after_the_rename_loses_no_rows_on_the_next_boot(
    legacy_engine, monkeypatch
):
    table = Base.metadata.tables["commission_attempt"]
    real_create = type(table).create

    def killed_mid_rebuild(self, *args, **kwargs):
        if self.name == "commission_attempt":
            raise RuntimeError("process killed mid-rebuild")
        return real_create(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(type(table), "create", killed_mid_rebuild)
        with pytest.raises(RuntimeError, match="process killed mid-rebuild"):
            ensure_schema(legacy_engine)

    # Positive control: the crash really happened inside the rebuild, after the rename.
    assert "commission_attempt_stale" in _commission_tables(legacy_engine)

    ensure_schema(legacy_engine)  # the restart

    assert _attempt_rows(legacy_engine) == _EXPECTED_ROWS
    assert _commission_tables(legacy_engine) == ["commission_attempt"]


# --------------------------------------------------------------------------------------------
# scripts.judge_vlm.submit_batch: retries, exhaustion, and creating the batch only once
# --------------------------------------------------------------------------------------------


class _Transient(Exception):
    """Stands in for a retryable SDK error (passed as `retryable=`)."""


def _result(custom_id: str) -> SimpleNamespace:
    msg = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="tool_use", name="record_verdict", input={"winner": "a", "rationale": "r"}
            )
        ]
    )
    return SimpleNamespace(
        custom_id=custom_id, result=SimpleNamespace(type="succeeded", message=msg)
    )


class _Batches:
    """client.messages.batches stand-in. Each create() is a new billed batch; `create_plan` and
    `retrieve_plan` list per-call outcomes (an exception to raise, or a status string) and run out
    to the default afterwards."""

    def __init__(self, *, create_plan=(), retrieve_plan=(), default_status="ended"):
        self.create_plan = list(create_plan)
        self.retrieve_plan = list(retrieve_plan)
        self.default_status = default_status
        self.batches: list[list[str]] = []  # custom_ids of each batch that was created
        self.calls: list[tuple] = []

    def create(self, requests):
        self.calls.append(("create", len(requests)))
        outcome = self.create_plan.pop(0) if self.create_plan else None
        if isinstance(outcome, BaseException):
            raise outcome
        self.batches.append([r["custom_id"] for r in requests])
        return SimpleNamespace(id=f"b{len(self.batches)}")

    def retrieve(self, batch_id):
        self.calls.append(("retrieve", batch_id))
        outcome = self.retrieve_plan.pop(0) if self.retrieve_plan else self.default_status
        if isinstance(outcome, BaseException):
            raise outcome
        return SimpleNamespace(id=batch_id, processing_status=outcome)

    def results(self, batch_id):
        self.calls.append(("results", batch_id))
        return [_result(cid) for cid in self.batches[int(batch_id[1:]) - 1]]


_REQ = [{"custom_id": "x-1-2", "params": {}}]


def test_a_poll_blip_is_retried_without_creating_a_second_batch():
    blip_1, blip_2 = _Transient("reset"), _Transient("reset again")
    fake = _Batches(retrieve_plan=[blip_1, blip_2, "ended"])
    slept: list = []

    out = jv.submit_batch(fake, _REQ, sleep_fn=slept.append, retryable=(_Transient,))

    assert list(out) == ["x-1-2"] and out["x-1-2"].type == "succeeded"
    assert slept == [2.0, 4.0]
    assert fake.calls == [
        ("create", 1),
        ("retrieve", "b1"),
        ("retrieve", "b1"),
        ("retrieve", "b1"),
        ("results", "b1"),
    ]


def test_a_poll_that_never_recovers_gives_up_after_the_attempts_with_a_capped_backoff():
    errors = [_Transient(f"down {i}") for i in range(8)]
    fake = _Batches(retrieve_plan=list(errors))
    slept: list = []

    with pytest.raises(_Transient) as exc:
        jv.submit_batch(
            fake, _REQ, sleep_fn=slept.append, retry_attempts=8, retryable=(_Transient,)
        )

    assert exc.value is errors[-1]  # the last error, not a wrapper or the first one
    assert slept == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]  # doubling, capped at a minute
    assert fake.calls == [("create", 1)] + [("retrieve", "b1")] * 8
    assert len(fake.batches) == 1


def test_a_batch_that_never_ends_stops_after_max_polls_and_names_the_wait():
    fake = _Batches(default_status="in_progress")
    slept: list = []

    with pytest.raises(RuntimeError) as exc:
        jv.submit_batch(fake, _REQ, sleep_fn=slept.append, poll_interval=30, max_polls=3)

    assert str(exc.value) == "batch b1 did not end within 90s"
    assert slept == [30, 30, 30]
    assert fake.calls == [("create", 1)] + [("retrieve", "b1")] * 3  # results never fetched


def test_zero_retry_attempts_is_refused_before_anything_is_created():
    fake = _Batches()

    with pytest.raises(ValueError) as exc:
        jv.submit_batch(fake, _REQ, sleep_fn=lambda s: None, retry_attempts=0)

    assert str(exc.value) == "retry_attempts must be >= 1"
    assert fake.calls == []
    # Positive control: one attempt is enough for a healthy client.
    assert list(jv.submit_batch(fake, _REQ, sleep_fn=lambda s: None, retry_attempts=1)) == ["x-1-2"]


def test_a_create_that_timed_out_after_sending_is_not_sent_again():
    request = httpx.Request("POST", "https://api.anthropic.invalid/v1/messages/batches")
    timeout = anthropic.APITimeoutError(request=request)
    # Positive control: the default retry set is the one in play, and it covers this error.
    assert isinstance(timeout, jv._transient_batch_errors())
    fake = _Batches(create_plan=[timeout])

    with contextlib.suppress(anthropic.APITimeoutError):
        jv.submit_batch(fake, _REQ, sleep_fn=lambda s: None)

    assert [c for c in fake.calls if c[0] == "create"] == [("create", 1)]


def test_a_create_that_lost_its_connection_is_not_sent_again_but_a_5xx_is():
    """A dropped connection leaves the create's outcome as unknown as a timeout does, so it is
    raised, not re-sent. Positive control: a 5xx is the server answering that it failed, so that
    create is re-sent and the run completes with one batch."""
    request = httpx.Request("POST", "https://api.anthropic.invalid/v1/messages/batches")
    dropped = _Batches(create_plan=[anthropic.APIConnectionError(request=request)])

    with pytest.raises(anthropic.APIConnectionError):
        jv.submit_batch(dropped, _REQ, sleep_fn=lambda s: None)
    assert dropped.calls == [("create", 1)]

    five_xx = anthropic.InternalServerError(
        "boom", response=httpx.Response(500, request=request), body=None
    )
    answered = _Batches(create_plan=[five_xx])
    assert list(jv.submit_batch(answered, _REQ, sleep_fn=lambda s: None)) == ["x-1-2"]
    assert answered.calls[:2] == [("create", 1), ("create", 1)]
    assert len(answered.batches) == 1


# --------------------------------------------------------------------------------------------
# scripts.judge_vlm.run_batch_api: each ordered comparison judged once, and resumed after a crash
# --------------------------------------------------------------------------------------------


@pytest.fixture
def judge_db():
    """One active task with two outputs from different generators, and a calibration pair on
    them under the 'overall' criterion: the grid and the calibration ladder overlap at multi4."""
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        cat = Category(slug="c", name="C")
        crit = Criterion(slug="overall", name="Overall", description="d")
        g1, g2 = Generator(slug="g1", name="G1"), Generator(slug="g2", name="G2")
        db.add_all([cat, crit, g1, g2])
        db.flush()
        task = Task(category_id=cat.id, title="t", prompt="p")
        db.add(task)
        db.flush()
        o1 = ModelOutput(task_id=task.id, generator_id=g1.id, asset_path="a.glb")
        o2 = ModelOutput(task_id=task.id, generator_id=g2.id, asset_path="b.glb")
        db.add_all([o1, o2])
        db.flush()
        db.add(
            CalibrationPair(
                task_id=task.id, output_a_id=o1.id, output_b_id=o2.id, criterion_id=crit.id
            )
        )
        db.commit()
        yield db
    engine.dispose()


def _keys(items) -> list[tuple]:
    return [(i["swap_group"], i["output_a_id"], i["output_b_id"]) for i in items]


def _vote_keys(db) -> list[tuple]:
    return sorted(
        (v.swap_group, v.output_a_id, v.output_b_id) for v in db.query(JudgeVote).order_by("id")
    )


def _sheet(output_id, condition):
    return "QQ=="


def test_the_sync_runner_judges_each_ordered_comparison_once(judge_db):
    work = jv.enumerate_work(judge_db, "multi4", ["overall"])
    assert len(work) == 8 and len(set(_keys(work))) == 6  # the multi4 calibration rows repeat

    res = jv.run_batch(
        judge_db,
        judge_fn=lambda *a: ("a", "r"),
        sheet_b64=_sheet,
        grid_condition="multi4",
        criteria_slugs=["overall"],
    )

    assert res == {"written": 6, "skipped": 2, "errors": 0}
    assert _vote_keys(judge_db) == sorted(set(_keys(work)))


@pytest.mark.parametrize("chunk_size", [100, 1])
def test_the_batch_runner_judges_each_ordered_comparison_once(judge_db, chunk_size):
    work = jv.enumerate_work(judge_db, "multi4", ["overall"])
    unique = sorted(set(_keys(work)))
    # Positive control: the overlap the sync runner skips is present in the work list.
    assert len(work) == 8 and len(unique) == 6
    fake = _Batches()

    res = jv.run_batch_api(
        judge_db,
        sheet_b64=_sheet,
        batches_client=fake,
        work=work,
        chunk_size=chunk_size,
        sleep_fn=lambda s: None,
    )

    submitted = sorted(cid for batch in fake.batches for cid in batch)
    assert submitted == sorted(f"{g}-{a}-{b}" for g, a, b in unique)
    assert res == {"written": 6, "skipped": 2, "errors": 0}
    assert _vote_keys(judge_db) == unique


def test_a_batch_run_killed_part_way_resumes_with_only_the_unjudged_rows(judge_db):
    work = jv.enumerate_work(judge_db, "multi4", ["overall"], calibration_only=True)
    keys = _keys(work)
    assert len(work) == 6 and len(set(keys)) == 6  # single, multi4, turntable x two orders
    died = _Batches(create_plan=[None, RuntimeError("worker SIGTERM")])

    with pytest.raises(RuntimeError, match="worker SIGTERM"):
        jv.run_batch_api(
            judge_db,
            sheet_b64=_sheet,
            batches_client=died,
            work=work,
            chunk_size=2,
            sleep_fn=lambda s: None,
        )
    assert _vote_keys(judge_db) == sorted(keys[:2])  # the first chunk was committed

    resumed = _Batches()
    res = jv.run_batch_api(
        judge_db,
        sheet_b64=_sheet,
        batches_client=resumed,
        work=work,
        chunk_size=2,
        sleep_fn=lambda s: None,
    )

    assert res == {"written": 4, "skipped": 2, "errors": 0}
    assert resumed.batches == [
        [f"{g}-{a}-{b}" for g, a, b in keys[2:4]],
        [f"{g}-{a}-{b}" for g, a, b in keys[4:6]],
    ]
    assert _vote_keys(judge_db) == sorted(keys)


# --------------------------------------------------------------------------------------------
# app.image3d: a paid submit POST must not be sent twice
# --------------------------------------------------------------------------------------------


class _Client:
    """httpx.Client stand-in. `posts` lists per-call outcomes for POST (an exception to raise, or
    a JSON body); GET answers from `gets` by URL, raising a listed exception once if given."""

    def __init__(self, *, posts, gets):
        self.post_plan = list(posts)
        self.gets = {k: list(v) for k, v in gets.items()}
        self.calls: list[tuple] = []

    def post(self, url, headers=None, json=None, **_):
        self.calls.append(("POST", url))
        outcome = self.post_plan.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return httpx.Response(200, json=outcome, request=httpx.Request("POST", url))

    def get(self, url, headers=None, **_):
        self.calls.append(("GET", url))
        plan = self.gets[url]
        outcome = plan.pop(0) if len(plan) > 1 else plan[0]
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, bytes):
            return httpx.Response(200, content=outcome, request=httpx.Request("GET", url))
        return httpx.Response(200, json=outcome, request=httpx.Request("GET", url))


_FAL_URL = "https://queue.fal.run/fal-ai/trellis"
_REP = "https://api.replicate.com/v1"
_MODEL_INFO = {
    "latest_version": {
        "id": "v1",
        "openapi_schema": {"components": {"schemas": {"Input": {"properties": {"image": {}}}}}},
    }
}
_FAL_HANDLE = {"request_id": "r1", "status_url": "https://s", "response_url": "https://r"}

# (transport class, submit call, the POST it bills, its JSON answer, GETs it makes first, handle)
_SUBMITS = {
    "fal": (
        image3d.FalTransport,
        lambda t: t.submit(b"img", "fal-ai/trellis", "k"),
        _FAL_URL,
        _FAL_HANDLE,
        {},
        _FAL_HANDLE,
    ),
    "replicate": (
        image3d.ReplicateTransport,
        lambda t: t.submit(b"img", "o/m", "k"),
        f"{_REP}/predictions",
        {"urls": {"get": "https://g"}},
        {f"{_REP}/models/o/m": [_MODEL_INFO]},
        {"get_url": "https://g"},
    ),
    "nvs": (
        image3d.NvsReplicateTransport,
        lambda t: t.submit(b"img", "o/m", "k"),
        f"{_REP}/predictions",
        {"urls": {"get": "https://g"}},
        {f"{_REP}/models/o/m": [_MODEL_INFO]},
        {"get_url": "https://g"},
    ),
}


@pytest.fixture
def slept(monkeypatch):
    waits: list = []
    monkeypatch.setattr(image3d, "time", SimpleNamespace(sleep=waits.append))
    return waits


@pytest.mark.parametrize("provider", sorted(_SUBMITS))
def test_a_submit_that_never_connected_is_sent_again(provider, slept):
    cls, submit, post_url, body, gets, handle = _SUBMITS[provider]
    never_sent = httpx.ConnectError("connection refused", request=httpx.Request("POST", post_url))
    client = _Client(posts=[never_sent, body], gets=gets)

    assert submit(cls(client=client)) == handle
    assert [c for c in client.calls if c[0] == "POST"] == [("POST", post_url)] * 2
    assert slept == [2.0]


@pytest.mark.xfail(
    strict=True,
    reason="image3d.py:287/410/685 retry the paid submit POST on httpx.ReadTimeout (request "
    "already delivered), so a job the provider accepted is submitted and billed a second time",
)
@pytest.mark.parametrize("provider", sorted(_SUBMITS))
def test_a_submit_whose_reply_timed_out_is_not_sent_again(provider, slept):
    cls, submit, post_url, body, gets, _handle = _SUBMITS[provider]
    glb_url = "https://cdn.invalid/out.glb"
    read_timeout = httpx.ReadTimeout("read timed out", request=httpx.Request("GET", glb_url))
    client = _Client(
        posts=[httpx.ReadTimeout("read timed out", request=httpx.Request("POST", post_url)), body],
        gets={**gets, glb_url: [read_timeout, b"GLB"]},
    )
    transport = cls(client=client)
    if hasattr(transport, "download"):
        # Positive control: an idempotent GET whose reply timed out is fetched again.
        assert transport.download(glb_url) == b"GLB"
        assert [c for c in client.calls if c == ("GET", glb_url)] == [("GET", glb_url)] * 2
        assert slept == [2.0]

    with contextlib.suppress(httpx.ReadTimeout):
        submit(transport)

    assert [c for c in client.calls if c[0] == "POST"] == [("POST", post_url)]


# --------------------------------------------------------------------------------------------
# scripts.import_public._upload_assets: retry, exhaustion, resume
# --------------------------------------------------------------------------------------------


class _FlakyStore(LocalStorageBackend):
    """A local store whose save() fails per key as scripted, recording every attempt."""

    def __init__(self, root, failures: dict[str, list[BaseException]] | None = None):
        super().__init__(root)
        self.failures = {k: list(v) for k, v in (failures or {}).items()}
        self.saves: list[str] = []

    def save(self, rel_path, data):
        self.saves.append(rel_path)
        plan = self.failures.get(rel_path)
        if plan:
            raise plan.pop(0)
        super().save(rel_path, data)


@pytest.fixture
def bundle(tmp_path):
    b = tmp_path / "bundle"
    (b / "assets" / "uploads").mkdir(parents=True)
    (b / "gt").mkdir()
    (b / "assets" / "uploads" / "a.glb").write_bytes(b"AAAA")
    (b / "assets" / "uploads" / "b.glb").write_bytes(b"BBBBBB")
    (b / "gt" / "zea.glb").write_bytes(b"GT")
    return b


@pytest.fixture
def upload_sleeps(monkeypatch):
    waits: list = []
    monkeypatch.setattr(import_public, "time", SimpleNamespace(sleep=waits.append))
    return waits


def test_a_blob_that_fails_twice_is_uploaded_on_the_third_try(bundle, tmp_path, upload_sleeps):
    store = _FlakyStore(tmp_path / "r", {"uploads/a.glb": [OSError("bad record mac")] * 2})

    res = import_public._upload_assets(bundle, store)

    assert res == {"uploaded": 3, "already_present": 0, "replaced": 0}
    assert store.saves == ["uploads/a.glb"] * 3 + ["uploads/b.glb", "gt/zea.glb"]
    assert upload_sleeps == [2, 4]
    assert store.read("uploads/a.glb") == b"AAAA"


def test_a_blob_that_never_uploads_raises_its_last_error_after_the_attempts(
    bundle, tmp_path, upload_sleeps
):
    errors = [OSError(f"reset {i}") for i in range(4)]
    store = _FlakyStore(tmp_path / "r", {"uploads/a.glb": list(errors)})

    with pytest.raises(OSError) as exc:
        import_public._upload_assets(bundle, store)

    assert exc.value is errors[-1]
    assert store.saves == ["uploads/a.glb"] * 4  # nothing after it is attempted
    assert upload_sleeps == [2, 4, 8]


def test_an_upload_killed_part_way_resumes_with_only_what_is_missing(
    bundle, tmp_path, upload_sleeps
):
    root = tmp_path / "r"
    dying = _FlakyStore(root, {"uploads/b.glb": [OSError("link dropped")]})
    with pytest.raises(OSError, match="link dropped"):
        import_public._upload_assets(bundle, dying, attempts=1)
    assert dying.saves == ["uploads/a.glb", "uploads/b.glb"]
    assert upload_sleeps == []  # one attempt means no wait

    resumed = _FlakyStore(root)
    res = import_public._upload_assets(bundle, resumed)

    assert res == {"uploaded": 2, "already_present": 1, "replaced": 0}
    assert resumed.saves == ["uploads/b.glb", "gt/zea.glb"]
    assert import_public._upload_assets(bundle, resumed) == {
        "uploaded": 0,
        "already_present": 3,
        "replaced": 0,
    }


# --------------------------------------------------------------------------------------------
# app.commission.run_batch: resumed after the harness dies part-way
# --------------------------------------------------------------------------------------------

_BOX = trimesh.creation.box().export(file_type="glb")
_TASKS = [("Zea mays", 10), ("Amanita muscaria", 20), ("Danaus plexippus", 30)]


@pytest.fixture
def commission_db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        yield db
    engine.dispose()


class _Sandbox:
    """complete_fn + run_fn. Every script exports a valid box; run_fn raises HarnessError for the
    task ids in `dead_for` (the sandbox dying, never the model's fault)."""

    def __init__(self, dead_for=()):
        self.dead_for = set(dead_for)
        self.completes: list[tuple] = []

    def complete(self, model_id, prompt):
        task = next(t for taxon, t in _TASKS if taxon in prompt)
        self.completes.append((model_id, task))
        return f"```python\n# task {task}\n```"

    def run(self, script, out_glb):
        task = int(script.rsplit(" ", 1)[1])
        if task in self.dead_for:
            raise commission.HarnessError("sandbox gone")
        Path(out_glb).write_bytes(_BOX)
        return {"status": "ok", "stderr": "", "duration_ms": 1, "glb_path": str(out_glb)}


def _run(db, sandbox, tmp_path):
    return commission.run_batch(
        db,
        complete_fn=sandbox.complete,
        run_fn=sandbox.run,
        roster=["a/m"],
        taxon_tasks=_TASKS,
        asset_dir=tmp_path / "assets",
    )


def _attempts(db) -> list[tuple]:
    return [
        (a.model_id, a.task_id, a.protocol, a.status, a.output_id is not None)
        for a in db.query(CommissionAttempt).order_by(CommissionAttempt.id)
    ]


def test_a_sweep_whose_sandbox_died_resumes_with_only_the_unrecorded_cells(commission_db, tmp_path):
    dying = _Sandbox(dead_for={20})
    with pytest.raises(commission.HarnessError, match="sandbox gone"):
        _run(commission_db, dying, tmp_path)
    assert _attempts(commission_db) == [("a/m", 10, "repair", "ok", True)]
    assert dying.completes == [("a/m", 10), ("a/m", 20)]

    healthy = _Sandbox()
    counts = _run(commission_db, healthy, tmp_path)

    assert counts == {
        "ok": 2,
        "error": 0,
        "script_error": 0,
        "timeout": 0,
        "invalid_mesh": 0,
        "skipped": 1,
        "dispatch_failed": 0,
        "pass_oneshot": 2,
    }
    assert healthy.completes == [("a/m", 20), ("a/m", 30)]  # the recorded cell is not re-billed
    assert _attempts(commission_db) == [
        ("a/m", 10, "repair", "ok", True),
        ("a/m", 20, "repair", "ok", True),
        ("a/m", 30, "repair", "ok", True),
    ]
    assert commission_db.query(ModelOutput).count() == 3
    assert _run(commission_db, _Sandbox(), tmp_path)["skipped"] == 3  # a third run does nothing


# --------------------------------------------------------------------------------------------
# app.database._ensure_schema_once: a failed first init is tried again
# --------------------------------------------------------------------------------------------


def test_a_failed_first_schema_heal_is_retried_by_the_next_session(monkeypatch):
    calls: list[str] = []

    def init_db():
        calls.append("init")
        if len(calls) == 1:
            raise OSError("database is locked")

    monkeypatch.setattr(database, "init_db", init_db)
    monkeypatch.setattr(database, "_schema_ready", False)

    with pytest.raises(OSError, match="database is locked"):
        database.SessionLocal()
    assert database._schema_ready is False

    database.SessionLocal().close()
    assert calls == ["init", "init"] and database._schema_ready is True

    database.SessionLocal().close()
    assert calls == ["init", "init"]  # healed once, not on every session
