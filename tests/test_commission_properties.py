"""Property-based tests for `app/commission.py`'s invariants (hypothesis, derandomized).

Each property is one thing the harness promises for EVERY input, not just the examples the
other test files pin: the script parser returns a slice of the reply and finds the script in any
Python fence; the sandbox environment never carries a secret and drops nothing else; the exit
map, the account-failure test and the retry loop are total over their inputs; the repair loop
spends a round only on a failure; and a batch records each in-scope cell at most once.

No process is started and nothing is fetched: the model, the sandbox and the HTTP client are
stand-ins.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import commission
from app.models import Base, CommissionAttempt


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )


FAST = _settings(300)
SLOW = _settings(40)

# Text a model might send, surrogates included (st.text excludes them by default).
_ANY_CHAR = st.characters(codec=None, exclude_categories=())
_REPLY = st.text(alphabet=_ANY_CHAR, max_size=200) | st.text(
    alphabet=st.sampled_from("`\n\r \tpythonPY3abc#=()'é\ud800"), max_size=80
)
# A script body: no fence inside it, no leading/trailing whitespace to make strip() ambiguous.
_BODY = (
    st.text(alphabet=st.characters(exclude_characters="`\r", codec="utf-8"), min_size=1)
    .map(str.strip)
    .filter(bool)
)
_PROSE = st.text(alphabet=st.characters(exclude_characters="`", codec="utf-8"), max_size=40)
_PY_TAG = st.sampled_from(["python", "py", "Python", "PY", "python3", "Py3", "PYTHON"])


# --- extract_script -------------------------------------------------------------------------------


@FAST
@given(_REPLY)
def test_extract_script_returns_encodable_text_sliced_from_the_reply(reply):
    out = commission.extract_script(reply)
    assert isinstance(out, str)
    out.encode("utf-8")  # a lone surrogate never survives
    cleaned = re.sub("[\ud800-\udfff]", "�", reply)
    assert out in cleaned  # never invented, only cut out of what the model said
    assert out == out.strip()


@FAST
@given(_REPLY.filter(lambda r: "```" not in r))
def test_extract_script_without_a_fence_is_the_whole_reply_stripped(reply):
    cleaned = re.sub("[\ud800-\udfff]", "�", reply)
    assert commission.extract_script(reply) == cleaned.strip()


@FAST
@given(
    before=_PROSE,
    tag=_PY_TAG,
    pad=st.sampled_from(["", " ", "\t", "  "]),
    body=_BODY,
    after=_PROSE,
    eol=st.sampled_from(["\n", "\r\n"]),
)
def test_extract_script_finds_the_body_of_any_python_fence(before, tag, pad, body, after, eol):
    reply = f"{before}\n```{pad}{tag}{eol}{body}{eol}```{eol}{after}"
    assert commission.extract_script(reply) == body


@FAST
@given(
    other=st.sampled_from(["bash", "sh", "text", "json", "console"]),
    junk=_BODY,
    body=_BODY,
    tag=_PY_TAG,
)
def test_a_python_fence_wins_over_any_block_before_it(other, junk, body, tag):
    reply = f"```{other}\n{junk}\n```\nthen\n```{tag}\n{body}\n```\n"
    assert commission.extract_script(reply) == body


@FAST
@given(
    others=st.lists(
        st.tuples(st.sampled_from(["bash", "sh", "text", "json", ""]), _BODY), max_size=3
    ),
    tag=_PY_TAG,
    body=_BODY,
)
def test_a_truncated_python_block_wins_over_every_closed_block_before_it(others, tag, body):
    """The review gate's #317 finding, generalized: any closed blocks (untagged included), then
    the real script cut off before its closing fence."""
    before = "".join(f"```{t}\n{junk}\n```\nnext\n" for t, junk in others)
    assert commission.extract_script(f"{before}```{tag}\n{body}") == body


@FAST
@given(tag=_PY_TAG | st.just(""), body=_BODY)
def test_an_unclosed_fence_is_stripped_and_the_rest_is_the_script(tag, body):
    assert commission.extract_script(f"```{tag}\n{body}") == body


# --- _sandbox_env ---------------------------------------------------------------------------------

_ENV_KEY = st.text(
    alphabet=st.characters(min_codepoint=0x21, max_codepoint=0x7E, exclude_characters="="),
    min_size=1,
    max_size=24,
)
_SECRET_NAME = st.builds(
    lambda pre, m, post: pre + m + post,
    st.text(alphabet="ABC_xyz", max_size=6),
    st.sampled_from(["KEY", "key", "Token", "SECRET", "password"]),
    st.text(alphabet="ABC_xyz", max_size=6),
)
_CRED_URL = st.builds(
    lambda scheme, user, pw, host: f"{scheme}://{user}:{pw}@{host}/db",
    st.sampled_from(["postgresql", "redis", "http", "mysql+pymysql"]),
    st.text(alphabet="abcxyz", max_size=6),
    st.text(alphabet="abcXYZ019", min_size=1, max_size=8),
    st.sampled_from(["db", "cache.internal:6379", "[::1]:5432"]),
)
_PLAIN_VALUE = st.text(alphabet=st.characters(exclude_characters="@\x00"), max_size=30)


@FAST
@given(
    plain=st.dictionaries(_ENV_KEY, _PLAIN_VALUE, max_size=8),
    named=st.dictionaries(_SECRET_NAME, _PLAIN_VALUE, max_size=4),
    urls=st.dictionaries(_ENV_KEY, _CRED_URL, max_size=4),
)
def test_the_sandbox_env_drops_every_secret_and_keeps_everything_else(plain, named, urls):
    base = {**plain, **named, **urls}
    env = commission._sandbox_env("/o.glb", base_env=base)
    assert env["OUT_GLB"] == "/o.glb"
    for k, v in base.items():
        secret = (
            k in commission._SECRET_ENV_EXACT
            or any(m in k.upper() for m in commission._SECRET_ENV_MARKERS)
            or (k in urls and v == urls[k])
        )
        if k == "OUT_GLB":
            continue
        if secret:
            assert k not in env
        else:
            assert env[k] == v
    assert set(env) <= set(base) | {"OUT_GLB"}


# --- small total functions ------------------------------------------------------------------------


@FAST
@given(st.text(alphabet=_ANY_CHAR, max_size=60))
def test_slug_is_a_clean_url_segment(model_id):
    slug = commission.slug_for_model(model_id)
    assert re.fullmatch(r"openrouter-(?:[a-z0-9]+(?:-[a-z0-9]+)*)?", slug)
    # a model id that is already a slug maps to itself under the prefix
    suffix = slug.removeprefix("openrouter-")
    assert commission.slug_for_model(suffix) == slug


@FAST
@given(st.text(alphabet=_ANY_CHAR, max_size=300) | st.none())
def test_the_foregrounded_exception_is_a_real_line_and_never_the_sentinel(error):
    line = commission._final_exception_line(error)
    assert "@@BIO3D_MODEL_ERROR@@" not in line
    if line:
        assert line in [ln.strip() for ln in (error or "").splitlines()]


@FAST
@given(st.integers(min_value=-(2**31), max_value=2**31), st.text(max_size=50))
def test_every_exit_code_maps_to_one_outcome(code, stderr):
    if code == commission.EXIT_HARNESS_EXPORT_ERROR:
        with pytest.raises(commission.HarnessError):
            commission.classify_exit(code, stderr=stderr)
        return
    expected = {0: None, commission.EXIT_MODEL_ERROR: "script_error"}.get(code, "error")
    assert commission.classify_exit(code, stderr=stderr) == expected


@FAST
@given(st.integers(min_value=100, max_value=599))
def test_only_401_402_403_are_our_account(code):
    exc = RuntimeError("boom")
    exc.response = NS(status_code=code)
    assert commission._is_account_failure(exc) is (code in {401, 402, 403})


@FAST
@given(
    max_retries=st.integers(min_value=1, max_value=6),
    failures=st.integers(min_value=0, max_value=8),
)
def test_openrouter_retries_exactly_until_success_or_its_budget(max_retries, failures):
    calls, sleeps = [], []

    def post(url, **kw):
        calls.append(kw["json"])
        if len(calls) <= failures:
            raise ConnectionError(f"attempt {len(calls)}")
        return NS(
            raise_for_status=lambda: None,
            json=lambda: {"choices": [{"message": {"content": "x = 1"}}]},
        )

    def go():
        return commission.openrouter_complete(
            post, "a/m", "p", api_key="k", max_retries=max_retries, sleep_fn=sleeps.append
        )

    if failures < max_retries:
        assert go() == "x = 1"
        assert len(calls) == failures + 1
        assert sleeps == [2**i for i in range(failures)]
    else:
        with pytest.raises(ConnectionError, match=f"attempt {max_retries}$"):
            go()
        assert len(calls) == max_retries
        assert sleeps == [2**i for i in range(max_retries - 1)]


# --- run_with_repair ------------------------------------------------------------------------------

_STATUS = st.sampled_from(["ok", "script_error", "invalid_mesh", "timeout", "error"])


@FAST
@given(statuses=st.lists(_STATUS, min_size=1, max_size=6), max_repairs=st.integers(0, 5))
def test_a_repair_round_is_spent_only_on_a_failure(statuses, max_repairs):
    seq = iter(statuses + ["ok"] * 10)
    prompts = []

    def complete(model_id, prompt):
        prompts.append(prompt)
        return f"```python\n# round {len(prompts)}\n```"

    def run(script, out_glb):
        return {"status": next(seq), "stderr": f"Error in {script}"}

    res = commission.run_with_repair(
        complete_fn=complete,
        run_fn=run,
        model_id="a/m",
        prompt="ASK",
        out_glb="o.glb",
        max_repairs=max_repairs,
    )
    padded = statuses + ["ok"] * 10
    first_ok = padded.index("ok")
    rounds = min(first_ok, max_repairs) + 1
    assert res["rounds"] == rounds == len(prompts)
    assert res["status_oneshot"] == statuses[0]
    assert res["run"]["status"] == padded[rounds - 1]
    assert res["script"] == f"# round {rounds}"
    assert prompts[0] == "ASK"
    assert all(p.startswith("ASK\n\n---") for p in prompts[1:])


# --- run_batch ------------------------------------------------------------------------------------

_MODELS = ["a/m", "b/m", "c/m"]
_TASKS = [("Zea mays", 10), ("Amanita muscaria", 20), ("Danaus plexippus", 30)]
_OUTCOME = st.sampled_from(["ok", "script_error", "invalid_mesh", "timeout", "dispatch"])


@SLOW
@given(
    roster=st.lists(st.sampled_from(_MODELS), max_size=4),
    tasks=st.lists(st.sampled_from(_TASKS), max_size=4),
    outcomes=st.dictionaries(
        st.tuples(st.sampled_from(_MODELS), st.sampled_from([10, 20, 30])), _OUTCOME
    ),
    seeded=st.sets(st.tuples(st.sampled_from(_MODELS), st.sampled_from([10, 20, 30]))),
    max_calls=st.none() | st.integers(0, 6),
)
def test_a_batch_records_each_cell_at_most_once_and_counts_every_row(
    tmp_path, roster, tasks, outcomes, seeded, max_calls
):
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)

    def complete(model_id, prompt):
        task = next(t for name, t in _TASKS if f"({name})" in prompt.split("\n", 1)[0])
        if outcomes.get((model_id, task), "ok") == "dispatch":
            raise ConnectionError("503")
        return f"```python\n# {outcomes.get((model_id, task), 'ok')}\n```"

    def run(script, out_glb):
        status = script.split()[-1]
        if status == "ok":
            Path(out_glb).write_bytes(b"glb")
            return {"status": "ok", "stderr": "", "duration_ms": 1, "glb_path": str(out_glb)}
        return {"status": status, "stderr": "E", "duration_ms": 1, "glb_path": None}

    with Session(engine) as db:
        for m, t in seeded:
            db.add(CommissionAttempt(model_id=m, task_id=t, protocol="repair", status="ok"))
        db.flush()
        counts = commission.run_batch(
            db,
            complete_fn=complete,
            run_fn=run,
            roster=roster,
            taxon_tasks=tasks,
            asset_dir=tmp_path,
            max_calls=max_calls,
            max_repairs=0,
        )
        rows = [(a.model_id, a.task_id) for a in db.query(CommissionAttempt)]
    engine.dispose()

    assert len(rows) == len(set(rows))  # never two rows for one cell
    new = [r for r in rows if r not in seeded]
    recorded = sum(counts[s] for s in ("ok", "script_error", "invalid_mesh", "timeout", "error"))
    assert recorded == len(new)
    if max_calls is not None:
        assert len(new) <= max_calls
    for m, t in new:  # a recorded cell was in scope and was not a dispatch failure
        assert m in roster and t in [tid for _, tid in tasks]
        assert outcomes.get((m, t), "ok") != "dispatch"
    assert counts["pass_oneshot"] == counts["ok"]  # max_repairs=0: every ok is a one-shot ok
