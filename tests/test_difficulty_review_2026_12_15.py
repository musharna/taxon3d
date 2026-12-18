"""Regression tests from the 2026-12-15 correctness review of `app/difficulty.py`.

Each test below was seen failing on the unfixed module, and each sits beside a positive control
showing the valid path still gives what it gave before:

* `set_task_difficulty(commit=False)` twice for one task looked the row up with a query that
  cannot see a pending row (SessionLocal is autoflush=False), so it added a second row and the
  flush died on the task_id UNIQUE constraint instead of upserting.
* `materialize_task_difficulty` raised on the first task whose title yields no species slug,
  so one bad title stopped every other task from being materialized; it now records that task
  in `skipped` (slug "") and logs it, as it already did for a task with no TaxonDifficulty row.
* `paradigm_tier_scorecard` emitted rows only for registered paradigms and 'unspecified', so
  every output of a generator tagged with an unregistered paradigm vanished from the grid.
* `tier_scorecard` / `paradigm_tier_scorecard` emitted only the canonical tiers and
  'untiered', so every output of a task whose stored tier is anything else vanished.
* `_mean` summed before dividing: two finite chamfers near the float max averaged to `inf`, and
  the mean of three equal values could come out above all three.

A private in-memory database per test, so the database holds only what the test made.
"""

from __future__ import annotations

import logging

import pytest
from sqlalchemy import select

from app.difficulty import (
    _mean,
    materialize_task_difficulty,
    paradigm_tier_scorecard,
    set_task_difficulty,
    tier_scorecard,
)
from app.models import Category, Generator, ModelOutput, Task, TaskDifficulty, TaxonDifficulty
from tests._service_db import close_db, new_db


@pytest.fixture
def db():
    session = new_db()
    session.autoflush = False  # as app.database.SessionLocal
    try:
        yield session
    finally:
        close_db(session)


def _cat(db) -> Category:
    cat = Category(slug="c", name="C")
    db.add(cat)
    db.flush()
    return cat


def _task(db, cat, title="Rosa — t") -> Task:
    t = Task(category_id=cat.id, title=title, prompt="p")
    db.add(t)
    db.flush()
    return t


def _stored(db) -> list[tuple[int, str, str]]:
    db.expire_all()
    rows = db.execute(select(TaskDifficulty).order_by(TaskDifficulty.task_id)).scalars()
    return [(r.task_id, r.tier, r.rationale) for r in rows]


# ---------------------------------------------------------------- set_task_difficulty upsert


def test_two_uncommitted_assignments_to_one_task_upsert_one_row(db):
    t = _task(db, _cat(db))
    db.commit()
    first = set_task_difficulty(db, t.id, "easy", "first", commit=False)
    second = set_task_difficulty(db, t.id, "hard", "second", commit=False)
    assert second is first
    db.commit()
    assert _stored(db) == [(t.id, "hard", "second")]


def test_uncommitted_assignments_to_two_tasks_store_both(db):
    cat = _cat(db)
    a, b = _task(db, cat), _task(db, cat, "Zea mays — t")
    db.commit()
    set_task_difficulty(db, a.id, "easy", "a", commit=False)
    set_task_difficulty(db, b.id, "moderate", "b", commit=False)
    db.commit()
    assert _stored(db) == [(a.id, "easy", "a"), (b.id, "moderate", "b")]


# ------------------------------------------------------ materialize: one bad title is scoped


def test_a_slugless_title_is_skipped_and_the_rest_are_materialized(db, caplog):
    cat = _cat(db)
    bad = _task(db, cat, "  — nothing before the dash")
    good = _task(db, cat, "Rosa — t")
    db.add(TaxonDifficulty(species_slug="rosa", tier="hard"))
    db.commit()
    with caplog.at_level(logging.ERROR, logger="app.difficulty"):
        res = materialize_task_difficulty(db)
    assert res == {"materialized": 1, "skipped": [(bad.id, "")], "taxa": 1}
    assert _stored(db) == [(good.id, "hard", "taxon rosa: hard (see TaxonDifficulty)")]
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (
            logging.ERROR,
            f"task {bad.id} title yields no species slug: '  — nothing before the dash'",
        )
    ]


def test_materialize_with_only_good_titles_logs_nothing(db, caplog):
    cat = _cat(db)
    good = _task(db, cat, "Rosa — t")
    db.add(TaxonDifficulty(species_slug="rosa", tier="easy"))
    db.commit()
    with caplog.at_level(logging.DEBUG, logger="app.difficulty"):
        res = materialize_task_difficulty(db)
    assert res == {"materialized": 1, "skipped": [], "taxa": 1}
    assert _stored(db) == [(good.id, "easy", "taxon rosa: easy (see TaxonDifficulty)")]
    assert caplog.records == []


# ------------------------------------------- scorecards keep outputs under unexpected keys


def _row(n_outputs: int) -> dict:
    return {
        "n_outputs": n_outputs,
        "n_scored": 0,
        "mean_chamfer": None,
        "mean_fscore": None,
        "mean_structural": None,
        "species_pass_rate": None,
        "completeness_n": 0,
        "mean_completeness": None,
        "pct_complete": None,
    }


def _prow(pgm: str, display: str, n_outputs: int) -> dict:
    return {"paradigm": pgm, "paradigm_display": display, **_row(n_outputs)}


def _outputs(db, task, gen, n):
    for i in range(n):
        db.add(ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"{gen.slug}{i}"))


def test_an_unregistered_paradigm_gets_its_own_row_after_the_registered_ones(db):
    cat = _cat(db)
    t = _task(db, cat)
    weird_z = Generator(slug="z", name="Z", paradigm="zz_holography")
    weird_a = Generator(slug="a", name="A", paradigm="aa_origami")
    recon = Generator(slug="r", name="R", paradigm="image_recon")
    bare = Generator(slug="b", name="B", paradigm="")
    db.add_all([weird_z, weird_a, recon, bare])
    db.flush()
    _outputs(db, t, weird_z, 1)
    _outputs(db, t, weird_a, 2)
    _outputs(db, t, recon, 3)
    _outputs(db, t, bare, 4)
    db.commit()
    assert paradigm_tier_scorecard(db) == [
        {"tier": "easy", "rows": []},
        {"tier": "moderate", "rows": []},
        {"tier": "hard", "rows": []},
        {
            "tier": "untiered",
            "rows": [
                _prow("image_recon", "Image→3D reconstruction", 3),
                _prow("aa_origami", "aa_origami", 2),
                _prow("zz_holography", "zz_holography", 1),
                _prow("unspecified", "unspecified", 4),
            ],
        },
    ]


def test_registered_paradigms_alone_keep_the_canonical_grid(db):
    cat = _cat(db)
    t = _task(db, cat)
    proc = Generator(slug="p", name="P", paradigm="procedural_llm")
    recon = Generator(slug="r", name="R", paradigm="image_recon")
    db.add_all([proc, recon])
    db.flush()
    _outputs(db, t, proc, 1)
    _outputs(db, t, recon, 2)
    db.add(TaskDifficulty(task_id=t.id, tier="moderate"))
    db.commit()
    assert paradigm_tier_scorecard(db) == [
        {"tier": "easy", "rows": []},
        {
            "tier": "moderate",
            "rows": [
                _prow("image_recon", "Image→3D reconstruction", 2),
                _prow("procedural_llm", "LLM procedural (code-gen)", 1),
            ],
        },
        {"tier": "hard", "rows": []},
        {"tier": "untiered", "rows": []},
    ]


def _odd_tier_world(db):
    cat = _cat(db)
    t_odd_b = _task(db, cat, "Rosa — b")
    t_odd_a = _task(db, cat, "Rosa — a")
    t_hard = _task(db, cat, "Rosa — h")
    g = Generator(slug="g", name="Gen", paradigm="image_recon")
    db.add(g)
    db.flush()
    # stored past set_task_difficulty's check, as a database another tool wrote can hold
    db.add_all(
        [
            TaskDifficulty(task_id=t_odd_b.id, tier="extreme"),
            TaskDifficulty(task_id=t_odd_a.id, tier="Hard"),
            TaskDifficulty(task_id=t_hard.id, tier="hard"),
        ]
    )
    _outputs(db, t_odd_b, g, 1)
    _outputs(db, t_odd_a, g, 2)
    _outputs(db, t_hard, g, 3)
    db.commit()


def test_a_non_canonical_tier_gets_its_own_block_after_untiered(db):
    _odd_tier_world(db)
    gen = lambda n: {"generator": "Gen", **_row(n)}  # noqa: E731
    assert tier_scorecard(db) == [
        {"tier": "easy", "rows": []},
        {"tier": "moderate", "rows": []},
        {"tier": "hard", "rows": [gen(3)]},
        {"tier": "untiered", "rows": []},
        {"tier": "Hard", "rows": [gen(2)]},
        {"tier": "extreme", "rows": [gen(1)]},
    ]
    recon = lambda n: _prow("image_recon", "Image→3D reconstruction", n)  # noqa: E731
    assert paradigm_tier_scorecard(db) == [
        {"tier": "easy", "rows": []},
        {"tier": "moderate", "rows": []},
        {"tier": "hard", "rows": [recon(3)]},
        {"tier": "untiered", "rows": []},
        {"tier": "Hard", "rows": [recon(2)]},
        {"tier": "extreme", "rows": [recon(1)]},
    ]


def test_canonical_tiers_alone_give_exactly_four_blocks(db):
    cat = _cat(db)
    t = _task(db, cat)
    g = Generator(slug="g", name="Gen", paradigm="image_recon")
    db.add(g)
    db.flush()
    _outputs(db, t, g, 1)
    db.add(TaskDifficulty(task_id=t.id, tier="easy"))
    db.commit()
    assert [b["tier"] for b in tier_scorecard(db)] == ["easy", "moderate", "hard", "untiered"]
    assert [b["tier"] for b in paradigm_tier_scorecard(db)] == [
        "easy",
        "moderate",
        "hard",
        "untiered",
    ]


# --------------------------------------------------------------------------------- _mean


def test_the_mean_of_two_huge_finite_values_is_finite():
    assert _mean([1e308, 1e308]) == 1e308
    assert _mean([1.5e308, 1.7e308]) == 1.6e308


def test_the_mean_of_equal_values_is_that_value():
    assert _mean([0.1, 0.1, 0.1]) == 0.1


def test_mean_controls():
    assert _mean([]) is None
    assert _mean([0.25, 0.75]) == 0.5
    assert _mean([1.0, 2.0, 4.0]) == 7.0 / 3.0
    assert type(_mean([1, 2])) is float
