"""Regression tests from the 2026-12-15 correctness review of `app/completeness.py`.

1. `score_outputs` wrote every output's row into the caller's one transaction with no flush, so a
   row that could not be written (its output deleted after the work list was built fails the
   foreign key) only failed at the caller's commit: the batch reported every output scored, and
   the commit raised and lost every row in it, each one a paid VLM call. The same defect was fixed
   in `semantic.evaluate_outputs` on 2026-12-11; this is its twin.
2. `recon_reliability_flags` documents a flag at `gap >= gap_threshold`, but compared the float
   difference of two float means, so a gap that is exactly the threshold in the scores' own terms
   (text 0.7, recon 0.3, threshold 0.4) came out as 0.39999999999999997 and was not flagged.
3. Taxa whose gaps tie were ordered by set iteration, which follows the per-process string hash,
   so the order of tied rows changed between processes (web workers, export runs).

Each fault sits beside a positive control. Private in-memory databases; the VLM is a stand-in.
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.completeness import recon_reliability_flags, score_outputs
from app.judge import JUDGE_MODEL
from app.models import Base, Category, Completeness, Generator, ModelOutput, Task, TraitRubric

PINE = "Pinus sylvestris"  # required: vegetative_axis, foliage; optional: reproductive_cone
_ALL = {
    "organs_present": [
        {"key": "vegetative_axis", "status": "present"},
        {"key": "foliage", "status": "present"},
    ],
    "note": "a whole pine",
}


@pytest.fixture
def db():
    """Foreign keys enforced and autoflush off, as `app.database` configures every session."""
    engine = create_engine("sqlite://")

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _outputs(db, n) -> list[int]:
    cat = Category(slug="c", name="C")
    gen = Generator(slug="g", name="G", paradigm="")
    db.add_all([cat, gen])
    db.flush()
    task = Task(category_id=cat.id, title="t", prompt="p")
    db.add(task)
    db.flush()
    ids = []
    for i in range(n):
        o = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"{i}.glb")
        db.add(o)
        db.flush()
        ids.append(o.id)
    db.commit()
    return ids


class _Client:
    """Answers every call with `answer` as the record_completeness input; counts the calls."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        answer = self.answer

        class _Block:
            type = "tool_use"
            name = "record_completeness"
            input = answer

        class _Resp:
            content = [_Block()]

        return _Resp()


def _rows(db) -> dict[int, tuple]:
    db.expire_all()
    return {
        r.output_id: (r.category, r.score, json.loads(r.checklist_json), r.scorer_version)
        for r in db.query(Completeness).all()
    }


# --- 1. score_outputs: a row that cannot be written fails its own output only -----------------


def test_an_output_deleted_after_enumeration_fails_alone_and_the_rest_commit(db):
    a, b, c = _outputs(db, 3)
    work = [{"output_id": oid, "taxon": PINE} for oid in (a, b, c)]
    # b is withdrawn between building the work list and scoring it.
    db.query(ModelOutput).filter_by(id=b).delete()
    db.commit()
    client = _Client(_ALL)

    summary = score_outputs(
        db, work, client=client, sheet_for=lambda oid: b"png", scorer_version="v"
    )
    db.commit()  # the caller's commit: raised IntegrityError and lost a and c before the fix

    assert summary["scored"] == 2
    assert summary["errors"] == 1
    assert summary["skipped_no_inventory"] == 0
    assert [f["output_id"] for f in summary["failures"]] == [b]
    assert "FOREIGN KEY" in summary["failures"][0]["error"]
    assert client.calls == 3  # each output's VLM call was made; none is re-paid
    row = ("complete", 1.0, _ALL, "v")
    assert _rows(db) == {a: row, c: row}


def test_a_clean_batch_still_writes_every_row_and_the_caller_still_commits(db):
    """Positive control: nothing deleted, every output scored and committed."""
    a, b = _outputs(db, 2)
    work = [{"output_id": oid, "taxon": PINE} for oid in (a, b)]

    summary = score_outputs(
        db, work, client=_Client(_ALL), sheet_for=lambda oid: b"png", scorer_version="v"
    )
    db.commit()

    assert summary == {"scored": 2, "skipped_no_inventory": 0, "errors": 0, "failures": []}
    row = ("complete", 1.0, _ALL, "v")
    assert _rows(db) == {a: row, b: row}


def test_a_rescore_overwrites_the_existing_row_in_place(db):
    """Positive control: the savepoint keeps the upsert an update, not a second insert."""
    (a,) = _outputs(db, 1)
    db.add(Completeness(output_id=a, category="fragment", score=0.0, checklist_json="{}"))
    db.commit()

    summary = score_outputs(
        db,
        [{"output_id": a, "taxon": PINE}],
        client=_Client(_ALL),
        sheet_for=lambda oid: b"png",
        scorer_version="v2",
    )
    db.commit()

    assert summary["scored"] == 1 and summary["errors"] == 0
    assert db.query(Completeness).count() == 1
    r = db.query(Completeness).one()
    assert (r.category, r.score, r.judge_model, r.scorer_version) == (
        "complete",
        1.0,
        JUDGE_MODEL,
        "v2",
    )


# --- 2 & 3. recon_reliability_flags: the documented >= boundary, and a stable tie order -------


def _world(db, scores: dict[str, dict[str, list[float]]]):
    """One task per taxon; one output + completeness row per score, under each paradigm."""
    cat = Category(slug="c", name="C")
    db.add(cat)
    db.flush()
    gens = {}
    for pgm in ("image_recon", "text_native"):
        g = Generator(slug=f"g-{pgm}", name="G", paradigm=pgm)
        db.add(g)
        db.flush()
        gens[pgm] = g.id
    for taxon, by_pgm in scores.items():
        t = Task(category_id=cat.id, title=taxon, prompt="p")
        db.add(t)
        db.flush()
        db.add(TraitRubric(task_id=t.id, taxon=taxon))
        for pgm, values in by_pgm.items():
            for s in values:
                o = ModelOutput(task_id=t.id, generator_id=gens[pgm], asset_path="x.glb")
                db.add(o)
                db.flush()
                db.add(Completeness(output_id=o.id, category="x", score=s))
    db.commit()


def test_a_gap_equal_to_the_threshold_in_non_dyadic_means_is_flagged(db):
    # Plant scores are 0, 0.5 or 1. Text: 3.5/5 = 0.7; recon: 1.5/5 = 0.3; the gap is 0.4.
    _world(
        db,
        {
            "Glycine max": {
                "text_native": [1.0, 1.0, 1.0, 0.5, 0.0],
                "image_recon": [0.5, 0.5, 0.5, 0.0, 0.0],
            }
        },
    )
    (row,) = recon_reliability_flags(db)  # default threshold 0.4
    assert row["recon_mean"] == pytest.approx(0.3)
    assert row["text_mean"] == pytest.approx(0.7)
    assert row["gap"] == pytest.approx(0.4)
    assert row["flag"] is True


def test_a_gap_below_the_threshold_is_still_not_flagged(db):
    """Positive control: the boundary absorbs float error only, not a real shortfall."""
    # Text 3.5/5 = 0.7; recon 2/5 = 0.4; the gap is 0.3, a whole score step under 0.4.
    _world(
        db,
        {
            "Glycine max": {
                "text_native": [1.0, 1.0, 1.0, 0.5, 0.0],
                "image_recon": [0.5, 0.5, 0.5, 0.5, 0.0],
            }
        },
    )
    (row,) = recon_reliability_flags(db)
    assert row["gap"] == pytest.approx(0.3)
    assert row["flag"] is False
    # And a threshold a hair over an exact gap still refuses it.
    (row,) = recon_reliability_flags(db, gap_threshold=0.3 + 1e-6)
    assert row["flag"] is False


def test_taxa_whose_gaps_tie_are_ordered_by_name(db):
    # Twelve taxa with the same gap: set iteration would leave them in hash order, which is
    # sorted by name for one seed in 12! — so an unordered result fails this test.
    names = [f"Taxon {chr(ord('A') + i)}" for i in range(12)]
    _world(db, {n: {"text_native": [1.0], "image_recon": [0.5]} for n in reversed(names)})
    rows = recon_reliability_flags(db)
    assert [r["taxon"] for r in rows] == names
    assert all(r["gap"] == 0.5 and r["flag"] for r in rows)


def test_the_gap_order_still_leads_and_the_name_only_breaks_ties(db):
    """Positive control: a larger gap still sorts first whatever its name."""
    _world(
        db,
        {
            "A small": {"text_native": [1.0], "image_recon": [0.75]},
            "Z large": {"text_native": [1.0], "image_recon": [0.0]},
            "M small": {"text_native": [1.0], "image_recon": [0.75]},
        },
    )
    assert [r["taxon"] for r in recon_reliability_flags(db)] == ["Z large", "A small", "M small"]


def test_gaps_tied_in_the_scores_own_terms_are_ordered_by_name(db):
    # Both gaps are exactly 0.4, but 0.7 - 0.3 is 0.39999999999999997 and 0.9 - 0.5 is
    # 0.4000000000000001 as floats; the tie is broken by name, not by that float error.
    _world(
        db,
        {
            "Alpha": {
                "text_native": [1.0, 1.0, 1.0, 0.5, 0.0],
                "image_recon": [0.5, 0.5, 0.5, 0.0, 0.0],
            },
            "Zea": {"text_native": [1.0, 0.8], "image_recon": [0.5]},
        },
    )
    rows = recon_reliability_flags(db)
    assert [r["taxon"] for r in rows] == ["Alpha", "Zea"]
    assert [r["flag"] for r in rows] == [True, True]
