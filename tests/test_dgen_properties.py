"""Hypothesis properties of `app/dgen.py`, the D-Gen rubric-in-the-loop refinement.

Each test states an invariant the module documents and lets Hypothesis look for an input that
breaks it: the fidelity ratio and its bounds, when a critique is empty and what it is bounded to,
which round `_select_best` promotes, and the loop's plateau stop. `refine_loop` runs against
recording seams and a list-backed stand-in for the session, with `ingest_best` patched out, so
no LLM, Blender, VLM, browser or database runs. Every test is derandomized and keeps no example
database, so a run is the same run every time.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import mock

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import dgen
from app.dgen import _select_best, _taxon_slug, build_critique, fidelity, refine_loop
from app.models import DGenIteration


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )


FAST = _settings(300)
SLOW = _settings(80)

VERDICTS = ["present_correct", "present_wrong", "absent", "not_assessable"]
text = st.text(max_size=40)
# A run error of any length up to run_bpy's 4000-char tail. Plain st.text() almost never draws
# past the 1500-char bound, so a padded middle is drawn explicitly: the head and the tail differ,
# and the property can tell which end was kept.
run_errors = st.builds(
    lambda head, n, tail: head + "." * n + tail,
    st.text(max_size=30),
    st.integers(min_value=0, max_value=4000),
    st.text(min_size=1, max_size=30),
)
verdict_rows = st.lists(
    st.fixed_dictionaries(
        {"trait_key": st.sampled_from(["a", "b", "c", "d"]), "verdict": st.sampled_from(VERDICTS)}
    ),
    max_size=12,
)


# --- fidelity ------------------------------------------------------------------------------


@FAST
@given(verdict_rows, st.randoms(use_true_random=False))
def test_fidelity_is_correct_over_assessable_and_order_free(rows, rnd):
    fid, n_correct, n_assessable = fidelity(rows)
    assessable = [r for r in rows if r["verdict"] != "not_assessable"]
    assert n_assessable == len(assessable)
    assert n_correct == sum(r["verdict"] == "present_correct" for r in rows)
    assert 0 <= n_correct <= n_assessable
    if n_assessable == 0:
        assert fid is None
    else:
        assert fid == n_correct / n_assessable and 0.0 <= fid <= 1.0
    shuffled = list(rows)
    rnd.shuffle(shuffled)
    assert fidelity(shuffled) == (fid, n_correct, n_assessable)


# --- build_critique ------------------------------------------------------------------------

statuses = st.sampled_from(["", "ok", "error", "script_error", "invalid_mesh", "timeout"])
categories = st.sampled_from([None, "", "complete", "partial-organism", "fragment"])


@FAST
@given(
    verdict_rows,
    statuses,
    categories,
    st.lists(st.text(min_size=1, max_size=10), max_size=3),
    st.one_of(st.none(), run_errors),
)
def test_critique_is_empty_exactly_when_nothing_needs_fixing(rows, status, category, missing, err):
    traits = [{"key": k, "expected": f"expect-{k}"} for k in "abcd"]
    comp = {"category": category, "missing_organs": missing}
    critique = build_critique(rows, traits, comp, status, err)

    failed = bool(status) and status != "ok"
    wrong = [r for r in rows if r["verdict"] in ("absent", "present_wrong")]
    incomplete = bool(category) and category != "complete"
    assert (critique == "") == (not failed and not wrong and not incomplete)

    # one FIX line per wrong or missing trait, naming its key and the rubric's expectation
    fix_lines = [ln for ln in critique.split("\n") if ln.startswith("FIX ")]
    if not failed or "FIX " not in (err or ""):
        assert len(fix_lines) == len(wrong)
    for r in wrong:
        assert f"FIX {r['trait_key']} " in critique and f"expect-{r['trait_key']}" in critique

    if failed:
        head = f"The script failed to run (status: {status}). Fix this error:\n"
        assert critique.startswith(head)
        tail = (err or "")[-1500:]
        # the error part is bounded and is the END of the error (where the exception is)
        assert critique[len(head) :].startswith(tail)
    if incomplete:
        assert f"(currently: {category})" in critique


@FAST
@given(run_errors)
def test_the_last_character_of_any_run_error_reaches_the_critique(err):
    critique = build_critique([], [], {}, "script_error", err)
    assert critique.endswith(err[-1500:])
    assert len(critique) - len(err[-1500:]) == len(
        "The script failed to run (status: script_error). Fix this error:\n"
    )


# --- _select_best --------------------------------------------------------------------------

round_recs = st.lists(
    st.tuples(
        st.sampled_from(["ok", "error", "render_error", "invalid_mesh"]),
        st.one_of(st.none(), st.sampled_from([0.0, 0.25, 0.5, 0.75, 1.0])),
        st.sampled_from(["", "complete", "partial-organism"]),
        st.booleans(),  # has a score dict at all
    ),
    max_size=8,
)


def _recs(spec):
    return [
        {
            "round": i,
            "status": status,
            "score": {"fidelity": fid} if has_score else None,
            "comp_cat": cat,
        }
        for i, (status, fid, cat, has_score) in enumerate(spec)
    ]


@FAST
@given(round_recs, st.randoms(use_true_random=False))
def test_select_best_is_the_top_valid_round_by_fidelity_then_complete_then_earliest(spec, rnd):
    recs = _recs(spec)
    valid = [
        r for r in recs if r["status"] == "ok" and r["score"] and r["score"]["fidelity"] is not None
    ]
    best = _select_best(recs)
    if not valid:
        assert best is None
        return
    assert best in valid
    top = max(r["score"]["fidelity"] for r in valid)
    assert best["score"]["fidelity"] == top
    at_top = [r for r in valid if r["score"]["fidelity"] == top]
    complete = [r for r in at_top if r["comp_cat"] == "complete"]
    expected = min(complete or at_top, key=lambda r: r["round"])
    assert best is expected
    shuffled = list(recs)
    rnd.shuffle(shuffled)
    assert _select_best(shuffled) is expected


# --- _taxon_slug ---------------------------------------------------------------------------


@FAST
@given(st.text(max_size=40))
def test_taxon_slug_is_lowercase_spaceless_and_a_fixpoint(taxon):
    slug = _taxon_slug(taxon)
    assert " " not in slug
    assert slug == slug.lower()
    assert len(slug) == len(taxon.lower())
    assert _taxon_slug(slug) == slug


# --- refine_loop ---------------------------------------------------------------------------


class _Session:
    """What refine_loop asks of a session: add + flush. Rows are kept for inspection."""

    def __init__(self):
        self.rows: list = []

    def add(self, obj):
        self.rows.append(obj)

    def flush(self):
        pass


# One round's outcome: "dispatch" (the LLM call raised), "fail" (the script failed),
# "judge" (it ran but scoring raised), or (fidelity, completeness category) for a scored round.
outcome = st.one_of(
    st.sampled_from(["dispatch", "fail", "judge"]),
    st.tuples(
        st.one_of(st.none(), st.sampled_from([0.0, 0.25, 0.5, 0.75, 1.0])),
        st.sampled_from(["complete", "partial-organism"]),
    ),
)


@SLOW
@given(st.lists(outcome, min_size=1, max_size=6), st.integers(min_value=1, max_value=6))
def test_refine_loop_plateau_stop_and_best_round(plan, max_rounds):
    plan = (plan * max_rounds)[:max_rounds]  # an outcome for every round that could run
    db = _Session()
    calls = {"complete": 0, "run": 0, "score": 0}
    ingested: list[dict] = []

    def complete_fn(model_id, prompt):
        n = calls["complete"]
        calls["complete"] += 1
        if plan[n] == "dispatch":
            raise RuntimeError("quota")
        return f"```python\nSCRIPT-{n}\n```"

    def run_fn(script, out_glb):
        n = int(script.split("-")[1])
        calls["run"] += 1
        if plan[n] == "fail":
            return {"status": "script_error", "stderr": "boom", "glb_path": None}
        Path(out_glb).write_bytes(b"GLB")
        return {"status": "ok", "stderr": "", "glb_path": str(out_glb)}

    def score_fn(glb_path):
        n = int(Path(glb_path).stem.rsplit("_r", 1)[1])
        calls["score"] += 1
        if plan[n] == "judge":
            raise ValueError("judge down")
        fid, cat = plan[n]
        return {
            "fidelity": fid,
            "n_correct": 0,
            "n_assessable": 0 if fid is None else 4,
            "trait_results": [],
            "completeness_category": cat,
            "completeness_score": 1.0 if cat == "complete" else 0.5,
            "completeness_missing_organs": [],
        }

    with (
        tempfile.TemporaryDirectory() as td,
        mock.patch.object(dgen, "ingest_best", lambda db, **kw: ingested.append(kw) or 1),
    ):
        summary = refine_loop(
            db,
            run_id=7,
            taxon="Zea mays",
            task_id=1,
            prompt="p",
            common="maize",
            model_id="m",
            traits=[],
            complete_fn=complete_fn,
            run_fn=run_fn,
            score_fn=score_fn,
            asset_dir=td,
            max_rounds=max_rounds,
        )

    # the model: run rounds until max_rounds, or stop after the first scored round with a
    # fidelity that does not beat the best one so far (a failed round never stops the loop)
    ran, best = 0, None
    for o in plan:
        ran += 1
        if isinstance(o, tuple) and o[0] is not None:
            if best is not None and o[0] <= best:
                break
            best = o[0] if best is None else max(best, o[0])
    executed = plan[:ran]
    scored = [(i, o) for i, o in enumerate(executed) if isinstance(o, tuple) and o[0] is not None]

    assert summary["n_rounds"] == ran <= max_rounds
    iters = [r for r in db.rows if isinstance(r, DGenIteration)]
    assert [it.round for it in iters] == list(range(ran))
    assert summary["fidelity_best"] == (max(o[0] for _, o in scored) if scored else None)
    if not scored:
        assert summary["best_round"] is None and ingested == []
    else:
        top = max(o[0] for _, o in scored)
        at_top = [(i, o) for i, o in scored if o[0] == top]
        complete = [i for i, o in at_top if o[1] == "complete"]
        assert summary["best_round"] == min(complete or [i for i, _ in at_top])
        assert len(ingested) == 1 and ingested[0]["best_iter"] is iters[summary["best_round"]]
    first = executed[0]
    assert summary["fidelity_0"] == (first[0] if isinstance(first, tuple) else None)
    # every round's status is recorded as what happened to it
    expect_status = {"dispatch": "error", "fail": "script_error", "judge": "render_error"}
    assert [it.status for it in iters] == [
        expect_status[o] if isinstance(o, str) else "ok" for o in executed
    ]
    assert calls["complete"] == ran
