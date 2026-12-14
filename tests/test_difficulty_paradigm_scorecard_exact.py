"""`difficulty.paradigm_tier_scorecard`, pinned to exact values (nightly mutation survivors,
#195).

test_paradigm_tier_scorecard.py picks rows out of the shared database's grid: it never
compares the whole card, never scopes it to a category, never reads the 'unspecified' row's
display label, and never meets an output whose generator row is gone (which must land in
'unspecified' with the empty-paradigm generators). Here a private in-memory database holds
only what the test made, and the whole card is compared with a literal.
"""

from __future__ import annotations

import pytest

from app.difficulty import paradigm_tier_scorecard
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


def _row(pgm, display, n_outputs, n_scored=0, chamfer=None, fscore=None, pass_rate=None):
    return {
        "paradigm": pgm,
        "paradigm_display": display,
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
    # made in the reverse of the canonical paradigm order, so row order comes from PARADIGMS
    g_bare = Generator(slug="bare", name="Bare", paradigm="")
    g_proc = Generator(slug="proc", name="Proc", paradigm="procedural_llm")
    g_recon = Generator(slug="recon", name="Recon", paradigm="image_recon")
    db.add_all([cat_a, cat_b, g_bare, g_proc, g_recon])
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
    o_bare = ModelOutput(task_id=t_hard.id, generator_id=g_bare.id, asset_path="1.glb")
    o_proc = ModelOutput(task_id=t_hard.id, generator_id=g_proc.id, asset_path="2.glb")
    o_recon = ModelOutput(task_id=t_hard.id, generator_id=g_recon.id, asset_path="3.glb")
    o_none = ModelOutput(task_id=t_none.id, generator_id=g_recon.id, asset_path="4.glb")
    o_easy = ModelOutput(task_id=t_easy.id, generator_id=g_proc.id, asset_path="5.glb")
    db.add_all([o_bare, o_proc, o_recon, o_none, o_easy])
    db.flush()
    db.add_all(
        [
            Metric(output_id=o_recon.id, chamfer=0.25, fscore=0.5, species_verdict="PASS"),
            Metric(output_id=o_proc.id, chamfer=0.75, fscore=1.0, species_verdict="FAIL"),
            Metric(output_id=o_easy.id, chamfer=0.5, fscore=0.25, species_verdict="PASS"),
        ]
    )
    fk_off(db)  # an output whose generator row is gone, as a database another tool wrote
    db.add(ModelOutput(task_id=t_hard.id, generator_id=GONE, asset_path="6.glb"))
    db.commit()
    return cat_a, cat_b


HARD_ROWS = [
    _row("image_recon", "Image→3D reconstruction", 1, 1, 0.25, 0.5, 1.0),
    _row("procedural_llm", "LLM procedural (code-gen)", 1, 1, 0.75, 1.0, 0.0),
    # the empty-paradigm generator AND the output whose generator is gone
    _row("unspecified", "unspecified", 2),
]
UNTIERED_ROWS = [_row("image_recon", "Image→3D reconstruction", 1)]
EASY_ROWS = [_row("procedural_llm", "LLM procedural (code-gen)", 1, 1, 0.5, 0.25, 1.0)]


def test_whole_card_in_tier_then_paradigm_order(db):
    _world(db)
    assert paradigm_tier_scorecard(db) == [
        {"tier": "easy", "rows": EASY_ROWS},
        {"tier": "moderate", "rows": []},
        {"tier": "hard", "rows": HARD_ROWS},
        {"tier": "untiered", "rows": UNTIERED_ROWS},
    ]


def test_category_scope_drops_the_other_category_outputs(db):
    cat_a, cat_b = _world(db)
    assert paradigm_tier_scorecard(db, category_ids={cat_a.id}) == [
        {"tier": "easy", "rows": []},
        {"tier": "moderate", "rows": []},
        {"tier": "hard", "rows": HARD_ROWS},
        {"tier": "untiered", "rows": UNTIERED_ROWS},
    ]
    assert paradigm_tier_scorecard(db, category_ids={cat_b.id}) == [
        {"tier": "easy", "rows": EASY_ROWS},
        {"tier": "moderate", "rows": []},
        {"tier": "hard", "rows": []},
        {"tier": "untiered", "rows": []},
    ]


def test_an_empty_database_gives_four_empty_tiers(db):
    assert paradigm_tier_scorecard(db) == [
        {"tier": "easy", "rows": []},
        {"tier": "moderate", "rows": []},
        {"tier": "hard", "rows": []},
        {"tier": "untiered", "rows": []},
    ]
