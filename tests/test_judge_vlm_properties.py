"""Property and path tests for scripts/judge_vlm.py.

The properties are the module's own claims: enumerate_sample never pairs a generator with
itself, keeps the generator graph connected, and gives each output its `per_output_k`
different-generator partners; both run paths write exactly one vote per distinct unseen ordered
comparison and honour the cap; a batch custom_id fits the Batch API's id grammar and maps back
to one ordered pair; submit_batch retries only what it was told to, a bounded number of times.

Derandomized and bounded, no example database, like tests/test_property_fuzz.py. Nothing here
reaches the network, a browser or a GPU: the VLM is a stub, the Batch API a strict fake, and
main() runs with its client and browser factories replaced.
"""

from __future__ import annotations

import re
import sys
from types import SimpleNamespace as NS

import httpx
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import scripts.judge_vlm as jv
from app import judge
from app.database import SessionLocal, init_db
from app.models import CalibrationPair, Generator, JudgeVote, ModelOutput
from tests._judge_vlm_fixtures import StrictBatches, key, seed_task


def setup_module(_m):
    init_db()


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


def _no_sleep(*_a):
    return None


# ---- enumerate_sample -------------------------------------------------------------------------


@_settings(60)
@given(
    labels=st.lists(st.sampled_from("abcd"), min_size=0, max_size=8),
    k=st.integers(0, 4),
    with_reference=st.booleans(),
)
def test_enumerate_sample_invariants(labels, k, with_reference):
    with SessionLocal() as db:
        task, outs, gen_of, crit = seed_task(db, labels)
        excluded = None
        if with_reference:
            g = Generator(slug=f"{task.title}-ref", name=f"{task.title}-ref")
            db.add(g)
            db.flush()
            ref = ModelOutput(
                task_id=task.id, generator_id=g.id, asset_path=f"{task.title}/ref.glb",
                asset_format="glb", source="rose-x",
            )  # fmt: skip
            db.add(ref)
            db.commit()
            excluded = ref.id
        rows = jv.enumerate_sample(db, [task.id], per_output_k=k)

    pairs = [tuple(sorted((r["output_a_id"], r["output_b_id"]))) for r in rows]
    # Two ordered rows per logical pair, both orders, one swap_group computed by judge.
    assert len(rows) % 2 == 0
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        assert (first["output_a_id"], first["output_b_id"]) == (
            second["output_b_id"],
            second["output_a_id"],
        )
        assert (
            first["swap_group"]
            == second["swap_group"]
            == judge.swap_group_id(
                task.id, first["output_a_id"], first["output_b_id"], crit.id, jv.GRID_CONDITION
            )
        )
        assert first["output_a_id"] < first["output_b_id"]
    logical = pairs[::2]
    assert len(logical) == len(set(logical))  # no logical pair twice
    assert all(gen_of[a] != gen_of[b] for a, b in logical)  # never a self-edge
    assert excluded is None or all(excluded not in p for p in logical)
    assert {r["task_id"] for r in rows} <= {task.id}
    assert len(logical) <= len(outs) * k

    # Each output gets min(k, other-generator outputs) distinct partners.
    for o in outs:
        others = sum(1 for p in outs if gen_of[p] != gen_of[o])
        degree = sum(1 for p in logical if o in p)
        assert degree >= min(k, others)

    # The generator graph is connected once each output may spend at least one partner.
    gens = set(gen_of.values())
    if k >= 1 and len(gens) >= 2:
        reach, frontier = set(), [next(iter(gens))]
        while frontier:
            g = frontier.pop()
            if g in reach:
                continue
            reach.add(g)
            frontier += [gen_of[b] for a, b in logical if gen_of[a] == g]
            frontier += [gen_of[a] for a, b in logical if gen_of[b] == g]
        assert reach == gens
    elif k == 0 or len(gens) < 2:
        assert rows == []


def test_enumerate_sample_unknown_criterion_is_empty():
    with SessionLocal() as db:
        task, *_ = seed_task(db, ["a", "b"])
        assert jv.enumerate_sample(db, [task.id], criterion_slug="no-such-criterion") == []


def test_enumerate_sample_carries_criterion_and_condition():
    with SessionLocal() as db:
        task, _o, _g, crit = seed_task(db, ["a", "b"])
        rows = jv.enumerate_sample(db, [task.id], condition="single")
    assert [(r["criterion_id"], r["criterion_slug"], r["condition"]) for r in rows] == [
        (crit.id, "overall", "single")
    ] * 2


# ---- enumerate_work ---------------------------------------------------------------------------


def test_enumerate_work_grid_skips_unknown_criteria_and_orders_rows():
    with SessionLocal() as db:
        task, outs, _g, crit = seed_task(db, ["a", "b", "c"], active=True)
        try:
            rows = [
                r
                for r in jv.enumerate_work(db, criteria_slugs=["no-such", "overall"])
                if r["task_id"] == task.id
            ]
        finally:
            task.active = False
            db.commit()
    a, b, c = sorted(outs)
    assert [(r["output_a_id"], r["output_b_id"]) for r in rows] == [
        (a, b), (b, a), (a, c), (c, a), (b, c), (c, b),
    ]  # fmt: skip
    assert {r["condition"] for r in rows} == {"multi4"}
    assert {r["criterion_id"] for r in rows} == {crit.id}


def test_enumerate_work_inactive_task_is_not_in_the_grid():
    with SessionLocal() as db:
        task, *_ = seed_task(db, ["a", "b"])
        assert [r for r in jv.enumerate_work(db) if r["task_id"] == task.id] == []


def test_enumerate_work_calibration_pair_is_sorted_and_spans_conditions():
    with SessionLocal() as db:
        task, outs, _g, crit = seed_task(db, ["a", "b"])
        lo, hi = sorted(outs)
        cp = CalibrationPair(task_id=task.id, output_a_id=hi, output_b_id=lo, criterion_id=crit.id)
        db.add(cp)
        db.commit()
        try:
            rows = [
                r for r in jv.enumerate_work(db, calibration_only=True) if r["task_id"] == task.id
            ]
        finally:
            db.delete(cp)
            db.commit()
    assert [(r["condition"], r["output_a_id"], r["output_b_id"]) for r in rows] == [
        (c, *o) for c in jv.judge_render.CONDITIONS for o in ((lo, hi), (hi, lo))
    ]


# ---- run_batch / run_batch_api agree ----------------------------------------------------------

_LABELS = ["a", "b", "c", "d"]


def _base_rows(db):
    task, *_ = seed_task(db, _LABELS)
    return task, jv.enumerate_sample(db, [task.id], per_output_k=2)


def _preseed(db, rows, idx):
    for i in idx:
        r = rows[i]
        db.add(
            JudgeVote(
                task_id=r["task_id"], output_a_id=r["output_a_id"], output_b_id=r["output_b_id"],
                criterion_id=r["criterion_id"], winner="tie", view_condition=r["condition"],
                judge_model="seed", swap_group=r["swap_group"], rationale="",
            )
        )  # fmt: skip
    db.commit()


def _expected(rows, picks, seen_idx, cap):
    seen = {key(rows[i]) for i in seen_idx}
    out = []
    for i in picks:
        k = key(rows[i])
        if k in seen:
            continue
        if cap is not None and len(out) >= cap:
            break
        seen.add(k)
        out.append(k)
    return out


@_settings(40)
@given(
    picks=st.lists(st.integers(0, 11), max_size=16),
    seen_idx=st.sets(st.integers(0, 11), max_size=4),
    cap=st.none() | st.integers(0, 6),
    chunk=st.integers(1, 4),
    api=st.booleans(),
)
def test_run_paths_write_each_distinct_unseen_comparison_once(picks, seen_idx, cap, chunk, api):
    with SessionLocal() as db:
        task, rows = _base_rows(db)
        assert len(rows) == 12  # n=4 distinct gens, k=2: every one of the C(4,2)=6 pairs
        _preseed(db, rows, seen_idx)
        work = [rows[i] for i in picks]
        if api:
            fake = StrictBatches()
            res = jv.run_batch_api(
                db, sheet_b64=lambda o, c: "QQ==", batches_client=fake, work=work,
                max_votes=cap, chunk_size=chunk, sleep_fn=_no_sleep,
            )  # fmt: skip
            assert all(len(b) <= chunk for b in fake.batches)
        else:
            res = jv.run_batch(
                db, judge_fn=lambda *a: ("a", "r"), sheet_b64=lambda o, c: "QQ==", work=work,
                max_votes=cap,
            )  # fmt: skip
        written = [
            (v.swap_group, v.output_a_id, v.output_b_id)
            for v in db.query(JudgeVote)
            .filter_by(task_id=task.id)
            .filter(JudgeVote.judge_model != "seed")
            .order_by(JudgeVote.id)
        ]
    expected = _expected(rows, picks, seen_idx, cap)
    assert written == expected
    assert res["written"] == len(expected) and res["errors"] == 0
    if cap is None:
        assert res["written"] + res["skipped"] == len(work)


def test_run_batch_judge_error_is_counted_and_rolled_back(capsys):
    with SessionLocal() as db:
        task, rows = _base_rows(db)
        calls = []

        def judge_fn(*a):
            calls.append(a)
            if len(calls) == 1:
                raise RuntimeError("vlm said no")
            return "b", "why"

        res = jv.run_batch(db, judge_fn=judge_fn, sheet_b64=lambda o, c: f"S{o}", work=rows[:2])
        votes = db.query(JudgeVote).filter_by(task_id=task.id).all()
    assert res == {"written": 1, "skipped": 0, "errors": 1}
    assert [(v.output_a_id, v.winner, v.rationale, v.judge_model) for v in votes] == [
        (rows[1]["output_a_id"], "b", "why", judge.JUDGE_MODEL)
    ]
    # judge_fn got the species, prompt, criterion and the A-then-B sheets.
    assert calls[1][1:] == ("p", "Overall", calls[1][3], f"S{rows[1]['output_a_id']}",
                            f"S{rows[1]['output_b_id']}")  # fmt: skip
    assert "judge error on" in capsys.readouterr().err


class _Bodies(StrictBatches):
    """Answers each request with a body chosen by its position."""

    def __init__(self, bodies):
        super().__init__()
        self.bodies = bodies

    def results(self, batch_id):
        reqs = self.batches[int(batch_id.split("_")[1]) - 1]
        for r, body in zip(reqs, self.bodies, strict=False):
            if body is not None:
                yield NS(custom_id=r["custom_id"], result=body)


def test_run_batch_api_scopes_each_bad_result_to_its_row(capsys):
    def verdict(winner):
        block = NS(
            type="tool_use", name="record_verdict", input={"winner": winner, "rationale": "x"}
        )
        return NS(type="succeeded", message=NS(content=[block]))

    with SessionLocal() as db:
        task, rows = _base_rows(db)
        fake = _Bodies([verdict("tie"), verdict("not-a-winner"), NS(type="expired"), None])
        res = jv.run_batch_api(
            db, sheet_b64=lambda o, c: "QQ==", batches_client=fake, work=rows[:4],
            sleep_fn=_no_sleep,
        )  # fmt: skip
        votes = db.query(JudgeVote).filter_by(task_id=task.id).all()
    assert res == {"written": 1, "skipped": 0, "errors": 3}
    assert [(v.output_a_id, v.output_b_id, v.winner) for v in votes] == [
        (rows[0]["output_a_id"], rows[0]["output_b_id"], "tie")
    ]
    assert "verdict parse error" in capsys.readouterr().err


def test_run_batch_api_render_failure_drops_the_pair_and_skips_an_empty_chunk(capsys):
    def sheet(oid, cond):
        raise OSError("no browser")

    with SessionLocal() as db:
        _task, rows = _base_rows(db)
        fake = StrictBatches()
        res = jv.run_batch_api(
            db, sheet_b64=sheet, batches_client=fake, work=rows[:3], chunk_size=2,
            sleep_fn=_no_sleep,
        )  # fmt: skip
    assert res == {"written": 0, "skipped": 0, "errors": 3}
    assert fake.batches == []  # no request built → no batch submitted
    assert capsys.readouterr().err.count("no browser") == 3


def test_run_paths_default_to_the_enumerated_grid(monkeypatch):
    seen = []

    def fake_enum(db, grid_condition, criteria_slugs, *, calibration_only):
        seen.append((grid_condition, criteria_slugs, calibration_only))
        return []

    monkeypatch.setattr(jv, "enumerate_work", fake_enum)
    with SessionLocal() as db:
        assert jv.run_batch(db, judge_fn=None, sheet_b64=None, criteria_slugs=["x"]) == {
            "written": 0, "skipped": 0, "errors": 0,
        }  # fmt: skip
        assert jv.run_batch_api(
            db, sheet_b64=None, batches_client=None, grid_condition="single", calibration_only=True
        ) == {"written": 0, "skipped": 0, "errors": 0}
    assert seen == [("multi4", ["x"], False), ("single", None, True)]


# ---- build_judge_request ----------------------------------------------------------------------

_CUSTOM_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}\Z")  # the Batch API's custom_id grammar
_ids = st.integers(0, 2**63 - 1)
_hex16 = st.text("0123456789abcdef", min_size=16, max_size=16)


@_settings(300)
@given(g1=_hex16, a1=_ids, b1=_ids, g2=_hex16, a2=_ids, b2=_ids)
def test_custom_id_fits_the_batch_grammar_and_is_injective(g1, a1, b1, g2, a2, b2):
    task = NS(category=None, prompt="p")
    crit = NS(name="n", description="d")

    def cid(g, a, b):
        item = {"swap_group": g, "output_a_id": a, "output_b_id": b}
        return jv.build_judge_request(task, crit, item, "A", "B")[0]

    c1, c2 = cid(g1, a1, b1), cid(g2, a2, b2)
    assert _CUSTOM_ID.match(c1)
    assert (c1 == c2) == ((g1, a1, b1) == (g2, a2, b2))


def test_build_judge_request_params_match_judge_pair():
    task = NS(category=NS(name="Rosa"), prompt="a rose")
    crit = NS(name="Overall", description="all of it")
    item = {"swap_group": "0" * 16, "output_a_id": 1, "output_b_id": 2}
    cid, params = jv.build_judge_request(task, crit, item, "AAA", "BBB")
    assert cid == "0000000000000000-1-2"
    assert params == {
        "model": judge.JUDGE_MODEL,
        "max_tokens": 400,
        "tools": [judge.VERDICT_TOOL],
        "tool_choice": {"type": "tool", "name": "record_verdict"},
        "messages": judge.build_messages("Rosa", "a rose", "Overall", "all of it", "AAA", "BBB"),
    }


# ---- submit_batch -----------------------------------------------------------------------------


class _Flaky:
    """create/retrieve/results fail `fails[step]` times with `exc` before succeeding."""

    def __init__(self, fails, exc, status_after=0):
        self.fails, self.exc, self.calls = dict(fails), exc, []
        self.status_after = status_after
        self.polls = 0

    def _step(self, name):
        self.calls.append(name)
        if self.fails.get(name, 0) > 0:
            self.fails[name] -= 1
            raise self.exc

    def create(self, requests):
        self._step("create")
        return NS(id="b1")

    def retrieve(self, batch_id):
        self._step("retrieve")
        self.polls += 1
        return NS(processing_status="ended" if self.polls > self.status_after else "in_progress")

    def results(self, batch_id):
        self._step("results")
        return iter([NS(custom_id="x", result="R")])


class _Blip(Exception):
    pass


@_settings(200)
@given(
    step=st.sampled_from(["create", "retrieve", "results"]),
    fails=st.integers(0, 8),
    attempts=st.integers(1, 7),
)
def test_submit_batch_retries_a_step_at_most_attempts_times(step, fails, attempts):
    slept = []
    fake = _Flaky({step: fails}, _Blip())
    if fails < attempts:
        out = jv.submit_batch(
            fake, [], sleep_fn=slept.append, retry_attempts=attempts, retryable=(_Blip,)
        )
        assert out == {"x": "R"}
        assert fake.calls.count(step) == fails + 1
        assert fake.calls.count("create") == 1 + (fails if step == "create" else 0)
    else:
        with pytest.raises(_Blip):
            jv.submit_batch(
                fake, [], sleep_fn=slept.append, retry_attempts=attempts, retryable=(_Blip,)
            )
        assert fake.calls.count(step) == attempts
    n = min(fails, attempts - 1)
    assert slept == [min(2.0 * 2**i, 60.0) for i in range(n)]


def test_submit_batch_does_not_retry_an_unlisted_error():
    fake = _Flaky({"create": 1}, KeyError("bad request"))
    with pytest.raises(KeyError):
        jv.submit_batch(fake, [], sleep_fn=_no_sleep, retryable=(_Blip,))
    assert fake.calls == ["create"]


@pytest.mark.parametrize("attempts", [0, -1])
def test_submit_batch_refuses_no_attempts(attempts):
    with pytest.raises(ValueError, match="retry_attempts"):
        jv.submit_batch(_Flaky({}, _Blip()), [], sleep_fn=_no_sleep, retry_attempts=attempts)


def test_submit_batch_gives_up_after_max_polls():
    slept = []
    fake = _Flaky({}, _Blip(), status_after=10**6)
    with pytest.raises(RuntimeError, match=r"batch b1 did not end within 15s"):
        jv.submit_batch(fake, [], sleep_fn=slept.append, poll_interval=5, max_polls=3)
    assert slept == [5, 5, 5] and "results" not in fake.calls


def test_submit_batch_default_retries_the_sdks_transient_errors():
    import anthropic

    req = httpx.Request("POST", "https://api.invalid/v1/messages/batches")
    transient = [
        anthropic.APIConnectionError(request=req),
        anthropic.APITimeoutError(request=req),
        anthropic.InternalServerError("boom", response=httpx.Response(500, request=req), body=None),
    ]
    assert set(jv._transient_batch_errors()) == {type(e) for e in transient}
    for exc in transient:
        fake = _Flaky({"retrieve": 1}, exc)
        assert jv.submit_batch(fake, [], sleep_fn=_no_sleep) == {"x": "R"}
    bad = anthropic.BadRequestError("no", response=httpx.Response(400, request=req), body=None)
    with pytest.raises(anthropic.BadRequestError):
        jv.submit_batch(_Flaky({"create": 1}, bad), [], sleep_fn=_no_sleep)


# ---- _chunks ----------------------------------------------------------------------------------


@_settings(300)
@given(seq=st.lists(st.integers(), max_size=40), size=st.integers(1, 12))
def test_chunks_partition_in_order(seq, size):
    chunks = list(jv._chunks(seq, size))
    assert [x for c in chunks for x in c] == seq
    assert all(len(c) == size for c in chunks[:-1])
    assert all(0 < len(c) <= size for c in chunks)
    assert len(chunks) == -(-len(seq) // size)


# ---- main() wiring ----------------------------------------------------------------------------


class _FakeClient:
    def __init__(self):
        self.created = []
        self.messages = NS(create=self._create, batches=StrictBatches(winner="b"))

    def _create(self, **kw):
        self.created.append(kw)
        block = NS(type="tool_use", name="record_verdict", input={"winner": "a", "rationale": "s"})
        return NS(content=[block])


@pytest.fixture
def fake_world(monkeypatch):
    import app.llm
    import scripts.judge_capture

    client = _FakeClient()
    monkeypatch.setattr(app.llm, "anthropic_client", lambda: client)
    monkeypatch.setattr(scripts.judge_capture, "browser_capture_multi_factory", lambda: "CAP")
    built = []

    def factory(db, capture):
        built.append(capture)
        return lambda oid, cond: f"S{oid}{cond}"

    monkeypatch.setattr(jv, "_real_sheet_b64_factory", factory)
    return NS(client=client, built=built)


@pytest.mark.parametrize("batch", [False, True])
def test_main_sample_run_judges_the_sample(monkeypatch, fake_world, capsys, batch):
    with SessionLocal() as db:
        task, *_ = seed_task(db, ["a", "b"])
    argv = ["judge_vlm.py", "--sample", f"--tasks={task.id}", "--max=1"]
    monkeypatch.setattr(sys, "argv", argv + (["--batch"] if batch else []))
    assert jv.main() == 0
    assert fake_world.built == ["CAP"]
    out = capsys.readouterr().out
    assert "1 pairs / 2 ordered rows; 2 uncovered" in out
    assert "{'written': 1, 'skipped': 0, 'errors': 0}" in out
    with SessionLocal() as db:
        votes = db.query(JudgeVote).filter_by(task_id=task.id).all()
        assert [v.winner for v in votes] == (["b"] if batch else ["a"])
    if batch:
        assert fake_world.client.created == []
        [[req]] = fake_world.client.messages.batches.batches
        assert req["params"]["messages"][0]["content"][2]["source"]["data"].startswith("S")
    else:
        [call] = fake_world.client.created
        assert call["model"] == judge.JUDGE_MODEL


def test_main_full_run_passes_its_flags_through(monkeypatch, fake_world, capsys):
    got = {}

    def fake_run(db, **kw):
        got.update(kw)
        return {"written": 0, "skipped": 0, "errors": 0}

    monkeypatch.setattr(jv, "run_batch", fake_run)
    monkeypatch.setattr(sys, "argv", ["judge_vlm.py", "--calibration-only", "--max=7"])
    assert jv.main() == 0
    assert got["max_votes"] == 7 and got["calibration_only"] is True and got["work"] is None
    assert got["sheet_b64"](3, "single") == "S3single"
    # The wired judge_fn is judge.judge_pair on the built client.
    assert got["judge_fn"]("sp", "pr", "cn", "cd", "A", "B") == ("a", "s")
    [call] = fake_world.client.created
    assert call["messages"] == judge.build_messages("sp", "pr", "cn", "cd", "A", "B")


def test_main_sample_tasks_tolerate_blanks_and_spaces(monkeypatch, fake_world, capsys):
    with SessionLocal() as db:
        task, *_ = seed_task(db, ["a", "b"])
    monkeypatch.setattr(
        sys, "argv", ["judge_vlm.py", "--sample", "--dry-run", f"--tasks= {task.id},,"]
    )
    assert jv.main() == 0
    assert f"tasks=[{task.id}]" in capsys.readouterr().out
    assert fake_world.built == []
