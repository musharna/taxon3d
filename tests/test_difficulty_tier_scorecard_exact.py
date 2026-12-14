"""`difficulty.tier_scorecard`, pinned to exact values (nightly mutation survivors, #195).

The existing tests read the generator grid from the shared database, so they pick rows out
of it and never compare the whole card, never scope it to a category, and never meet an
output whose generator row is gone (the `#<id>` label). Here a private in-memory database
holds only what the test made, and the whole card is compared with a literal.
"""

from __future__ import annotations

import pytest

from app.difficulty import tier_scorecard
from app.models import Category, Generator, Metric, ModelOutput, Task, TaskDifficulty
from tests._service_db import close_db, fk_off, new_db

GONE = 999  # a generator id with no Generator row


@pytest.fixture
def db():
    session = new_db()
    try:
        yield session
    finally:
        close_db(session)


def _row(generator, n_outputs, n_scored=0, chamfer=None, fscore=None, pass_rate=None):
    return {
        "generator": generator,
        "n_outputs": n_outputs,
        "n_scored": n_scored,
        "mean_chamfer": chamfer,
        "mean_fscore": fscore,
        "mean_structural": None,
        "species_pass_rate": pass_rate,
        "completeness_n": 0,
        "mean_completeness": None,
        "pct_complete": None,
    }


def _world(db):
    cat_a = Category(slug="a", name="A")
    cat_b = Category(slug="b", name="B")
    g_zeta = Generator(slug="zeta", name="Zeta")
    g_alpha = Generator(slug="alpha", name="Alpha")
    db.add_all([cat_a, cat_b, g_zeta, g_alpha])
    db.flush()
    t_hard = Task(category_id=cat_a.id, title="hard", prompt="p")
    t_none = Task(category_id=cat_a.id, title="untiered", prompt="p")
    t_easy = Task(category_id=cat_b.id, title="easy", prompt="p")
    db.add_all([t_hard, t_none, t_easy])
    db.flush()
    db.add_all(
        [
            TaskDifficulty(task_id=t_hard.id, tier="hard"),
            TaskDifficulty(task_id=t_easy.id, tier="easy"),
        ]
    )
    o1 = ModelOutput(task_id=t_hard.id, generator_id=g_zeta.id, asset_path="1.glb")
    o2 = ModelOutput(task_id=t_hard.id, generator_id=g_alpha.id, asset_path="2.glb")
    o3 = ModelOutput(task_id=t_none.id, generator_id=g_zeta.id, asset_path="3.glb")
    o4 = ModelOutput(task_id=t_easy.id, generator_id=g_alpha.id, asset_path="4.glb")
    db.add_all([o1, o2, o3, o4])
    db.flush()
    db.add_all(
        [
            Metric(output_id=o1.id, chamfer=0.25, fscore=0.5, species_verdict="PASS"),
            Metric(output_id=o2.id, chamfer=0.75, fscore=1.0, species_verdict="FAIL"),
            Metric(output_id=o4.id, chamfer=0.5, fscore=0.25, species_verdict="PASS"),
        ]
    )
    fk_off(db)  # an output whose generator row is gone, as a database another tool wrote
    db.add(ModelOutput(task_id=t_hard.id, generator_id=GONE, asset_path="5.glb"))
    db.commit()
    return cat_a, cat_b


HARD_ROWS = [
    _row(f"#{GONE}", 1),  # no Generator row: labelled by id, sorted first
    _row("Alpha", 1, 1, 0.75, 1.0, 0.0),
    _row("Zeta", 1, 1, 0.25, 0.5, 1.0),
]
UNTIERED_ROWS = [_row("Zeta", 1)]


def test_whole_card_in_tier_order_with_rows_sorted_by_generator(db):
    _world(db)
    assert tier_scorecard(db) == [
        {"tier": "easy", "rows": [_row("Alpha", 1, 1, 0.5, 0.25, 1.0)]},
        {"tier": "moderate", "rows": []},
        {"tier": "hard", "rows": HARD_ROWS},
        {"tier": "untiered", "rows": UNTIERED_ROWS},
    ]


def test_category_scope_drops_the_other_category_outputs(db):
    cat_a, cat_b = _world(db)
    assert tier_scorecard(db, category_ids={cat_a.id}) == [
        {"tier": "easy", "rows": []},
        {"tier": "moderate", "rows": []},
        {"tier": "hard", "rows": HARD_ROWS},
        {"tier": "untiered", "rows": UNTIERED_ROWS},
    ]
    assert tier_scorecard(db, category_ids={cat_b.id}) == [
        {"tier": "easy", "rows": [_row("Alpha", 1, 1, 0.5, 0.25, 1.0)]},
        {"tier": "moderate", "rows": []},
        {"tier": "hard", "rows": []},
        {"tier": "untiered", "rows": []},
    ]


def test_an_empty_database_gives_four_empty_tiers(db):
    assert tier_scorecard(db) == [
        {"tier": "easy", "rows": []},
        {"tier": "moderate", "rows": []},
        {"tier": "hard", "rows": []},
        {"tier": "untiered", "rows": []},
    ]
