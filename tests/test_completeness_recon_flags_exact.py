"""`completeness.recon_reliability_flags`, pinned to exact values (nightly mutation survivors,
#195).

test_recon_reliability.py reads a flag, a mean and a count off two taxa in the suite's shared
database, and an ordering of two names. This compares the whole returned list on a private
in-memory database, with each row the function must leave out (an unscored row, a hidden output,
a row whose output is gone, an output of a task with no rubric, a paradigm outside the vote pool,
a taxon scored in only one paradigm) built so that counting it would change a mean, a count, or
add a row. Scores are multiples of 1/8 so every mean and gap is exact; no two gaps tie, so the
sort fixes the order. No foreign-key pragma is set, as on a database another tool wrote, so a
completeness row can outlive its output.
"""

from __future__ import annotations

import datetime as dt

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.completeness import recon_reliability_flags
from app.models import Base, Category, Completeness, Generator, ModelOutput, Task, TraitRubric


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = Session(engine)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


class _World:
    def __init__(self, db):
        self.db = db
        cat = Category(slug="c", name="C")
        db.add(cat)
        db.flush()
        self.cat_id = cat.id
        self.gens = {}
        for pgm in ("image_recon", "text_native", "procedural_llm", ""):
            g = Generator(slug=f"g-{pgm or 'none'}", name="G", paradigm=pgm)
            db.add(g)
            db.flush()
            self.gens[pgm] = g.id

    def task(self, taxon) -> int:
        t = Task(category_id=self.cat_id, title="t", prompt="p")
        self.db.add(t)
        self.db.flush()
        if taxon is not None:
            self.db.add(TraitRubric(task_id=t.id, taxon=taxon))
        return t.id

    def scored(self, tid, pgm, score, *, hidden=False) -> int:
        o = ModelOutput(task_id=tid, generator_id=self.gens[pgm], asset_path="x.glb")
        if hidden:
            o.hidden_at = dt.datetime(2026, 7, 5)
        self.db.add(o)
        self.db.flush()
        self.db.add(Completeness(output_id=o.id, category="x", score=score))
        self.db.flush()
        return o.id


def _seed(db):
    w = _World(db)
    alpha = w.task("Alpha")
    w.scored(alpha, "image_recon", 0.0)
    w.scored(alpha, "image_recon", 0.5)
    w.scored(alpha, "image_recon", None)  # unscored: left out
    w.scored(alpha, "image_recon", 1.0, hidden=True)  # withdrawn: left out
    w.scored(alpha, "text_native", 1.0)
    w.scored(alpha, "procedural_llm", 0.0)  # in the vote pool, but neither side of the gap
    w.scored(alpha, "", 0.0)  # no paradigm: left out
    beta = w.task("Beta")
    w.scored(beta, "image_recon", 0.5)
    w.scored(beta, "text_native", 0.875)
    w.scored(beta, "text_native", 0.875)
    gamma = w.task("Gamma")  # recon BETTER than text: a negative gap, last in the order
    w.scored(gamma, "image_recon", 1.0)
    w.scored(gamma, "text_native", 0.5)
    only_recon = w.task("Delta")
    w.scored(only_recon, "image_recon", 0.0)
    only_text = w.task("Epsilon")
    w.scored(only_text, "text_native", 1.0)
    no_rubric = w.task(None)  # both paradigms, but no taxon to file them under
    w.scored(no_rubric, "image_recon", 0.0)
    w.scored(no_rubric, "text_native", 1.0)
    # a completeness row whose output row is gone
    db.add(Completeness(output_id=99999, category="x", score=0.0))
    db.commit()


def _flag(taxon, recon, n_recon, text, n_text, gap, flag):
    return {
        "taxon": taxon,
        "recon_mean": recon,
        "n_recon": n_recon,
        "text_mean": text,
        "n_text": n_text,
        "gap": gap,
        "flag": flag,
    }


def test_flags_at_the_default_threshold(db):
    _seed(db)
    assert recon_reliability_flags(db) == [
        _flag("Alpha", 0.25, 2, 1.0, 1, 0.75, True),
        _flag("Beta", 0.5, 1, 0.875, 2, 0.375, False),  # 0.375 < 0.4
        _flag("Gamma", 1.0, 1, 0.5, 1, -0.5, False),
    ]


def test_a_gap_equal_to_the_threshold_is_flagged(db):
    _seed(db)
    flags = recon_reliability_flags(db, gap_threshold=0.375)
    assert [(f["taxon"], f["flag"]) for f in flags] == [
        ("Alpha", True),
        ("Beta", True),
        ("Gamma", False),
    ]
    flags = recon_reliability_flags(db, gap_threshold=0.75)
    assert [(f["taxon"], f["flag"]) for f in flags] == [
        ("Alpha", True),
        ("Beta", False),
        ("Gamma", False),
    ]


def test_a_gap_just_over_the_default_is_flagged(db):
    w = _World(db)
    t = w.task("Zeta")
    w.scored(t, "image_recon", 0.5)
    w.scored(t, "text_native", 0.9375)  # gap 0.4375, over 0.4
    db.commit()
    assert recon_reliability_flags(db) == [_flag("Zeta", 0.5, 1, 0.9375, 1, 0.4375, True)]


def test_an_empty_database_has_no_flags(db):
    assert recon_reliability_flags(db) == []
