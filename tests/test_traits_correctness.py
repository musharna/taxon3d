"""Correctness regressions for app/traits.py, each beside a positive control.

1. A reply that names one rubric trait twice was returned twice by `parse_traits`. The prompt
   asks for "one entry per trait", the DB holds one TraitVerdict per (output, trait, judge)
   (`uq_trait_verdict`), and `trait_judge.run_batch` already keeps only the first. D-Gen did
   not: `dgen.fidelity` counted the trait twice, and `dgen.ingest_best` inserted both rows, so
   promoting the best round failed on the unique constraint after every paid round had run.
   The parser now keeps the first row for a key, the one `run_batch` always stored.

2. `judgeable_reason` exempts an off-taxon token (e.g. "arabidopsis") on a rubric for that
   taxon. It looked only at the FIRST token the wrong-taxon pattern matched, so the taxon's own
   name written before a different off-taxon token ("... like commelina") exempted that token
   too. Every match is now checked.

No network, subprocess, Blender or GPU: the VLM client is a stub returning a canned reply.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app import traits
from app.dgen import fidelity, ingest_best
from app.judge import JUDGE_MODEL
from app.models import DGenIteration, DGenRun, TraitRubric, TraitVerdict
from tests._service_db import cat, close_db, new_db, task

_RUBRIC = [
    {"key": "spadix", "trait_class": "presence", "expected": "present"},
    {"key": "leaf_shape", "trait_class": "organ_shape", "expected": "ovate"},
]


def _reply(rows):
    return NS(content=[NS(type="tool_use", name="record_traits", input={"traits": rows})])


class _Client:
    def __init__(self, response):
        self._response = response
        self.messages = self

    def create(self, **_kw):
        return self._response


def _check(rows):
    return traits.check_traits(
        _Client(_reply(rows)),
        species="Amorphophallus titanum",
        prompt="a corpse flower",
        sheet_b64="QQ==",
        traits=_RUBRIC,
    )


# ---- 1. a trait named twice in the reply -------------------------------------------------

_DUP_ROWS = [
    {"trait_key": "spadix", "verdict": "present_correct", "rationale": "first"},
    {"trait_key": "leaf_shape", "verdict": "absent", "rationale": "no leaves"},
    {"trait_key": "spadix", "verdict": "present_correct", "rationale": "again"},
]


def test_a_trait_named_twice_is_returned_once_with_its_first_verdict():
    assert _check(_DUP_ROWS) == [
        {
            "trait_key": "spadix",
            "trait_class": "presence",
            "verdict": "present_correct",
            "rationale": "first",
        },
        {
            "trait_key": "leaf_shape",
            "trait_class": "organ_shape",
            "verdict": "absent",
            "rationale": "no leaves",
        },
    ]


def test_a_conflicting_repeat_does_not_override_the_first_verdict():
    rows = [
        {"trait_key": "leaf_shape", "verdict": "present_wrong", "rationale": "cordate"},
        {"trait_key": "leaf_shape", "verdict": "present_correct", "rationale": "ovate"},
    ]
    assert _check(rows) == [
        {
            "trait_key": "leaf_shape",
            "trait_class": "organ_shape",
            "verdict": "present_wrong",
            "rationale": "cordate",
        }
    ]


def test_a_repeat_is_still_a_whole_reply_error_when_its_verdict_is_invalid():
    # dedup comes after validation: a malformed row is a bad response wherever it sits,
    # exactly as before
    rows = _DUP_ROWS[:1] + [{"trait_key": "spadix", "verdict": "banana", "rationale": ""}]
    with pytest.raises(ValueError, match=r"^invalid verdict: 'banana'$"):
        _check(rows)


def test_dgen_fidelity_counts_a_repeated_trait_once():
    # one of two rubric traits is correct: 1/2, not the 2/3 the repeated row made it
    assert fidelity(_check(_DUP_ROWS)) == (0.5, 1, 2)
    # positive control: the same verdicts with no repeat
    assert fidelity(_check(_DUP_ROWS[:2])) == (0.5, 1, 2)


@pytest.fixture
def db():
    session = new_db()
    try:
        yield session
    finally:
        close_db(session)


def test_dgen_promotes_a_round_whose_reply_repeated_a_trait(db, tmp_path):
    t = task(db, cat(db, "aroid-cat"))
    rubric = TraitRubric(task_id=t.id, taxon="Amorphophallus titanum", traits_json="[]")
    run = DGenRun(model_id="m")
    db.add_all([rubric, run])
    db.flush()
    it = DGenIteration(run_id=run.id, taxon="Amorphophallus titanum", round=0, status="ok")
    db.add(it)
    db.flush()
    src = tmp_path / "r0.glb"
    src.write_bytes(b"GLB")

    oid = ingest_best(
        db,
        model_id="m",
        task_id=t.id,
        glb_src=src,
        best_score={"trait_results": _check(_DUP_ROWS)},
        best_iter=it,
        asset_dir=str(tmp_path / "assets"),
    )
    db.flush()  # the unique constraint fired here on the repeated spadix row

    rows = db.query(TraitVerdict).filter_by(output_id=oid).order_by(TraitVerdict.id).all()
    assert [(r.trait_key, r.verdict, r.rationale, r.judge_model) for r in rows] == [
        ("spadix", "present_correct", "first", JUDGE_MODEL),
        ("leaf_shape", "absent", "no leaves", JUDGE_MODEL),
    ]


# ---- 2. an off-taxon token after the rubric's own taxon name ------------------------------


def test_an_off_taxon_token_after_the_rubrics_own_taxon_name_is_still_refused():
    base = {"key": "arabidopsis_flower", "taxon": "Arabidopsis thaliana"}
    assert (
        traits.judgeable_reason({**base, "expected": "blue petals as in commelina"})
        == "wrong-taxon/domain token"
    )
    # both tokens in the expected value, own name first
    assert (
        traits.judgeable_reason(
            {
                "key": "petal_color",
                "taxon": "Arabidopsis thaliana",
                "expected": "white like arabidopsis, not cannabis green",
            }
        )
        == "wrong-taxon/domain token"
    )
    # the other order was already refused
    assert (
        traits.judgeable_reason(
            {
                "key": "commelina_flower",
                "taxon": "Arabidopsis thaliana",
                "expected": "arabidopsis petals",
            }
        )
        == "wrong-taxon/domain token"
    )


def test_the_rubrics_own_taxon_token_alone_is_still_exempt():
    base = {"key": "arabidopsis_flower", "taxon": "Arabidopsis thaliana"}
    assert traits.judgeable_reason({**base, "expected": "white cruciform petals"}) is None
    # the same token repeated is still only the rubric's own taxon
    assert traits.judgeable_reason({**base, "expected": "arabidopsis-type rosette"}) is None
    # and a later pattern is still reached after the exemption
    assert traits.judgeable_reason({**base, "expected": "complex architecture"}) == (
        "vague/population"
    )
