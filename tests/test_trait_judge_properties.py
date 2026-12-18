"""Property tests for scripts/trait_judge.py: run_batch's bookkeeping and the rubric reader.

run_batch is driven against an in-memory stand-in for the session (add/commit/rollback plus
the one `select(TraitVerdict)` existing_keys issues) that enforces uq_trait_verdict, so
hypothesis can try thousands of work lists, judge answers and failures in well under a second.
Nothing renders or calls an API: sheet_b64 and check_fn are generated stubs. Derandomized, as
in tests/test_property_fuzz.py, so a failure reproduces on every run.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import scripts.trait_judge as tj
from app.models import TraitVerdict

PROPS = settings(
    max_examples=200,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# Small alphabets so outputs, keys and models collide often: duplicates are the interesting case.
KEYS = st.sampled_from(["habit", "leaf", "flöwer", "果実", ""])
OIDS = st.integers(min_value=1, max_value=6)
MODEL = "m"


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return iter(self._rows)


class FakeDB:
    """add/commit/rollback with uq_trait_verdict enforced at commit, as the real table does."""

    def __init__(self, stored=()):
        self.stored: list[TraitVerdict] = list(stored)
        self.pending: list[TraitVerdict] = []
        self.commits = self.rollbacks = 0

    def execute(self, stmt):
        assert stmt.column_descriptions[0]["entity"] is TraitVerdict
        return _Result(list(self.stored))

    def add(self, row):
        self.pending.append(row)

    def commit(self):
        keys = {_key(v) for v in self.stored}
        for v in self.pending:
            if _key(v) in keys:
                self.pending = []
                raise RuntimeError("UNIQUE constraint failed: uq_trait_verdict")
            keys.add(_key(v))
        self.stored += self.pending
        self.pending = []
        self.commits += 1

    def rollback(self):
        self.pending = []
        self.rollbacks += 1


def _key(v):
    return (v.output_id, v.trait_key, v.judge_model)


def _verdict_row(oid, key, model=MODEL):
    return TraitVerdict(
        output_id=oid,
        rubric_id=1,
        trait_key=key,
        trait_class="c",
        verdict="absent",
        judge_model=model,
    )


@st.composite
def scenarios(draw):
    """A work list (outputs may repeat), what is already stored, and per-output behaviour of
    the renderer and the judge."""
    work = draw(
        st.lists(
            st.builds(
                lambda oid, keys: {
                    "output_id": oid,
                    "task_id": 1,
                    "rubric_id": 1,
                    "species": "S",
                    "prompt": "p",
                    "traits": [{"key": k, "trait_class": "c"} for k in keys],
                },
                OIDS,
                st.lists(KEYS, min_size=1, max_size=4),
            ),
            max_size=8,
        )
    )
    stored = draw(st.lists(st.tuples(OIDS, KEYS, st.sampled_from([MODEL, "other"])), unique=True))
    queued = sorted({w["output_id"] for w in work}) or [1]  # [1]: an empty work list
    picked = st.sampled_from(queued)
    render_fails = draw(st.sets(picked, max_size=2))
    # per queued output: None = the judge raises after the call; a list = the keys it answers
    # for (often none, or keys already stored); absent = every rubric key.
    answers = draw(
        st.dictionaries(
            picked,
            st.one_of(st.none(), st.just([]), st.lists(KEYS, max_size=5)),
        )
    )
    # per output: a key whose row is malformed (no trait_class), failing the output part-way.
    malformed = draw(st.dictionaries(picked, KEYS, max_size=2))
    max_outputs = draw(st.one_of(st.none(), st.integers(min_value=0, max_value=5)))
    return work, stored, render_fails, answers, malformed, max_outputs


def _run(work, stored, render_fails, answers, malformed, max_outputs):
    db = FakeDB(_verdict_row(o, k, m) for o, k, m in stored)
    calls: list[int] = []

    def sheet_b64(oid):
        if oid in render_fails:
            raise RuntimeError("render failed")
        return f"sheet-{oid}"

    def check_fn(species, prompt, b64, traits):
        oid = int(b64.removeprefix("sheet-"))
        calls.append(oid)
        keys = answers.get(oid, [t["key"] for t in traits])
        if keys is None:
            raise ValueError("no record_traits tool_use block in response")
        rows = [
            {"trait_key": k, "trait_class": "c", "verdict": "absent", "rationale": ""} for k in keys
        ]
        if oid in malformed:
            rows.append({"trait_key": malformed[oid], "verdict": "absent"})
        return rows

    before = {_key(v) for v in db.stored}
    res = tj.run_batch(
        db,
        check_fn=check_fn,
        sheet_b64=sheet_b64,
        work=work,
        judge_model=MODEL,
        max_outputs=max_outputs,
    )
    return db, before, calls, res


@PROPS
@given(scenarios())
def test_written_is_exactly_the_rows_this_run_stored(scenario):
    db, before, _, res = _run(*scenario)
    after = [_key(v) for v in db.stored]
    assert len(after) == len(set(after)), "uq_trait_verdict violated"
    new = set(after) - before
    assert res["written"] == len(new)
    assert all(m == MODEL for (_, _, m) in new)
    assert min(res.values()) >= 0


@PROPS
@given(scenarios())
def test_max_outputs_bounds_the_paid_calls(scenario):
    *_, max_outputs = scenario
    _, _, calls, _ = _run(*scenario)
    if max_outputs is not None:
        assert len(calls) <= max_outputs


@PROPS
@given(scenarios())
def test_no_paid_call_for_an_output_whose_rubric_is_fully_stored(scenario):
    work, stored, *_ = scenario
    have = set(stored)
    oids = {w["output_id"] for w in work}
    covered = {  # every work row for the output (a repeated output may carry another rubric)
        oid
        for oid in oids
        if all(
            (oid, t["key"], MODEL) in have
            for w in work
            if w["output_id"] == oid
            for t in w["traits"]
        )
    }
    _, _, calls, _ = _run(*scenario)
    assert not covered & set(calls)


@PROPS
@given(scenarios())
def test_each_error_is_one_rolled_back_output(scenario):
    work = scenario[0]
    db, _, _, res = _run(*scenario)
    assert db.rollbacks == res["errors"] <= len(work)
    assert not db.pending  # nothing left half-written after the batch


@PROPS
@given(scenarios())
def test_a_second_run_with_a_complete_judge_records_nothing_new(scenario):
    """Idempotence: once a run's judge answered every rubric key, re-running the same work
    makes no paid call and writes nothing."""
    work, stored, *_ = scenario
    first, _, _, _ = _run(work, stored, set(), {}, {}, None)
    again = [(o, k, m) for (o, k, m) in (_key(v) for v in first.stored)]
    db2, _, calls, res = _run(work, again, set(), {}, {}, None)
    assert calls == []
    assert res["written"] == 0 and res["errors"] == 0


# ---- the rubric reader ------------------------------------------------------------------------

JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=5),
    lambda kids: (
        st.lists(kids, max_size=3) | st.dictionaries(st.text(max_size=5), kids, max_size=3)
    ),
    max_leaves=8,
)
TRAIT = st.fixed_dictionaries(
    {"key": st.text(max_size=8), "trait_class": st.text(max_size=8)},
    optional={"expected": JSON, "visual": st.booleans()},
)


def _rubric(traits_json):
    return SimpleNamespace(id=1, taxon="T", task_id=1, traits_json=traits_json)


@PROPS
@given(JSON | st.lists(TRAIT, max_size=4))
def test_rubric_traits_returns_only_lists_run_batch_can_iterate(value):
    """Whatever traits_json holds, the reader returns [] or a list whose every trait has the
    string key and trait_class run_batch and the verdict row read."""
    traits = tj._rubric_traits(_rubric(json.dumps(value)))
    assert isinstance(traits, list)
    for t in traits:
        assert isinstance(t, dict)
        assert isinstance(t["key"], str) and isinstance(t["trait_class"], str)


@PROPS
@given(st.lists(TRAIT, min_size=1, max_size=4))
def test_rubric_traits_returns_a_well_formed_rubric_unchanged(traits):
    assert tj._rubric_traits(_rubric(json.dumps(traits))) == traits


@PROPS
@given(st.text(max_size=20))
def test_rubric_traits_never_raises_on_arbitrary_text(raw):
    assert isinstance(tj._rubric_traits(_rubric(raw)), list)
