# tests/test_admissibility_coverage_input.py
"""assert_rubric_coverage must check every predicate against the SAME ids, whatever iterable they
arrive in.

It used to rebuild `set(output_ids)` once per predicate, inside the loop. A list or a set survives
that; a one-shot iterator (a generator expression, `map(...)`, a cursor) does not: the first
predicate consumed it and every later predicate was asked about no ids at all, so an output the
second predicate never evaluated passed the release check silently — the fail-open the function
exists to prevent.
"""

from __future__ import annotations

import uuid

import pytest

from app import admissibility
from app.database import SessionLocal, init_db
from app.models import Admissibility, Category, Generator, ModelOutput, Task, TraitRubric

# A taxon the organ inventory covers, so completeness applies to outputs on this task.
COVERED_TAXON = "Solanum lycopersicum"
RUBRIC = ["structural", "completeness"]


def setup_module(_m):
    init_db()


def _structurally_admitted_output(db) -> int:
    """A non-gold output with an admitting structural verdict and NO completeness row, on a task
    completeness applies to: covered by the first predicate, a gap for the second."""
    c = Category(slug=f"ci-{uuid.uuid4().hex[:8]}", name="c")
    db.add(c)
    db.flush()
    t = Task(title=f"ci-{uuid.uuid4().hex[:8]}", prompt="p", category_id=c.id)
    db.add(t)
    db.flush()
    db.add(TraitRubric(task_id=t.id, taxon=COVERED_TAXON))
    g = Generator(slug=f"ci-{uuid.uuid4().hex}", name="g", kind="model", paradigm="p")
    db.add(g)
    db.flush()
    o = ModelOutput(task_id=t.id, generator_id=g.id, asset_path="x.glb", asset_format="glb")
    db.add(o)
    db.flush()
    db.add(Admissibility(output_id=o.id, predicate="structural", admit=True, version="v"))
    db.commit()
    return o.id


def test_a_one_shot_iterator_is_checked_against_every_predicate():
    with SessionLocal() as db:
        oid = _structurally_admitted_output(db)
        with pytest.raises(admissibility.UnevaluatedOutputs) as exc:
            admissibility.assert_rubric_coverage(db, (i for i in [oid]), rubric=RUBRIC)
        msg = str(exc.value)
        assert f"completeness: 1 output(s) [{oid}]" in msg
        assert "structural:" not in msg, "structural evaluated it; only completeness is missing"


def test_a_set_of_the_same_ids_raises_the_same_way():
    """Positive control: the set form, which every caller passes today, names the same gap, so the
    iterator test above is comparing like with like."""
    with SessionLocal() as db:
        oid = _structurally_admitted_output(db)
        with pytest.raises(admissibility.UnevaluatedOutputs) as exc:
            admissibility.assert_rubric_coverage(db, {oid}, rubric=RUBRIC)
        assert f"completeness: 1 output(s) [{oid}]" in str(exc.value)


def test_a_fully_evaluated_iterator_still_passes():
    """Positive control: an iterator of ids every predicate evaluated is not refused."""
    with SessionLocal() as db:
        oid = _structurally_admitted_output(db)
        # structural only: this output carries an admitting structural verdict.
        assert admissibility.assert_rubric_coverage(db, iter([oid]), rubric=["structural"]) is None
