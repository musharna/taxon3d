"""Hypothesis properties for scripts/score_semantic.py.

main(): for any work list, any --limit >= 0 and any set of failing outputs, the outputs scored
are exactly the first N in order (all when N is 0), they go to evaluate_outputs in chunks of at
most _CHUNK with one commit after each, the printed totals are the chunk sums, every failed
output is named once, and the exit code is 0 exactly when nothing failed.

The two argument parsers accept exactly the values their help/docs promise and refuse the rest
with the documented exception. The DB, renderer and VLM are replaced in process; every test is
derandomized, bounded and keeps no example database.
"""

from __future__ import annotations

import argparse
import ast

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import scripts.score_semantic as ss

PROPS = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


class _FakeDB:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _drive(capsys, *, ids, limit, bad, flagged_ids, mode):
    db = _FakeDB()
    chunks: list[list[int]] = []

    def _evaluate(_db, chunk, *, client, sheet_for, emit_flags):
        got = [w["output_id"] for w in chunk]
        chunks.append(got)
        failures = [{"output_id": i, "error": f"RuntimeError('boom {i}')"} for i in got if i in bad]
        ok = [i for i in got if i not in bad]
        return {
            "scored": len(ok),
            "errors": len(failures),
            "flagged": sum(1 for i in ok if i in flagged_ids) if emit_flags else 0,
            "failures": failures,
        }

    argv = ["score_semantic.py", "--apply"] + (["--limit", str(limit)] if limit is not None else [])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ss, "init_db", lambda: None)
        mp.setattr(ss, "SessionLocal", lambda: db)
        mp.setattr(
            ss,
            "enumerate_semantic_work",
            lambda _db, generators=None: [{"output_id": i, "taxon": None} for i in ids],
        )
        mp.setattr(ss, "evaluate_outputs", _evaluate)
        mp.setattr(ss, "_build_client", lambda: object())
        mp.setattr(ss.config, "SEMANTIC_ADMISSIBILITY_MODE", mode)
        mp.setattr(ss.config, "DATABASE_URL", "sqlite:////tmp/copy-of-study.db")
        mp.setattr("sys.argv", argv)
        capsys.readouterr()
        rc = ss.main()
    out = capsys.readouterr()
    return rc, chunks, db, out


@PROPS
@given(
    ids=st.lists(st.integers(1, 10_000), unique=True, max_size=90),
    limit=st.one_of(st.none(), st.integers(0, 120)),
    data=st.data(),
    mode=st.sampled_from(["off", "advisory", "gate"]),
)
def test_main_scores_exactly_the_requested_prefix_in_chunks(capsys, ids, limit, data, mode):
    bad = set(data.draw(st.lists(st.sampled_from(ids), unique=True) if ids else st.just([])))
    flagged_ids = set(
        data.draw(st.lists(st.sampled_from(ids), unique=True) if ids else st.just([]))
    )

    rc, chunks, db, out = _drive(
        capsys, ids=ids, limit=limit, bad=bad, flagged_ids=flagged_ids, mode=mode
    )

    expected = ids[:limit] if limit else ids
    assert [i for c in chunks for i in c] == expected
    assert all(0 < len(c) <= ss._CHUNK for c in chunks)
    assert all(len(c) == ss._CHUNK for c in chunks[:-1])
    assert db.commits == len(chunks) == -(-len(expected) // ss._CHUNK)

    failed = [i for i in expected if i in bad]
    named = [ln for ln in out.err.splitlines() if ln.startswith("  failed: output ")]
    assert named == [f"  failed: output {i}: RuntimeError('boom {i}')" for i in failed]

    totals = ast.literal_eval(out.out.splitlines()[-1])
    flagged = sum(1 for i in expected if i in flagged_ids and i not in bad)
    assert totals == {
        "mode": mode,
        "scored": len(expected) - len(failed),
        "errors": len(failed),
        "flagged": flagged if mode == "advisory" else 0,
    }
    assert rc == (1 if failed else 0)


@PROPS
@given(st.integers(-(10**12), 10**12))
def test_limit_accepts_exactly_the_non_negative_integers(n):
    if n >= 0:
        assert ss._limit(str(n)) == n
    else:
        with pytest.raises(argparse.ArgumentTypeError, match=r"must be >= 0"):
            ss._limit(str(n))


@PROPS
@given(st.text(max_size=12))
def test_render_timeout_is_a_positive_int_or_a_named_value_error(raw):
    try:
        expected = int(raw)
    except ValueError:
        expected = None
    if expected is not None and expected > 0:
        assert ss._render_timeout_s(raw) == expected
    else:
        with pytest.raises(ValueError, match="^BIO3D_RENDER_TIMEOUT_S must be a positive integer"):
            ss._render_timeout_s(raw)


@PROPS
@given(st.integers(-(10**6), 10**6))
def test_render_timeout_integer_boundary(n):
    if n > 0:
        assert ss._render_timeout_s(str(n)) == n
    else:
        with pytest.raises(ValueError, match="BIO3D_RENDER_TIMEOUT_S"):
            ss._render_timeout_s(str(n))
