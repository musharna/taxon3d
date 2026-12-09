"""Exact values for `app.dataset.dataset_composition`, the numbers on the /dataset page.

Until these tests the function was reached only by page tests that checked /dataset renders,
and 163 of its 226 mutants survived the nightly mutation run (#195): no test read a number it
returns. Every assertion here compares the whole returned value, or a whole bar, to literals.

Each test gets a private in-memory database. The suite's shared database holds rows other
modules commit, and `category_ids=None` counts every row there is, so an exact count on it could
not tell a right answer from a wrong one.
"""

from __future__ import annotations

import datetime as dt
import itertools

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import dataset
from app.models import Base, Category, Generator, ModelOutput, ReconTask, Task, TaskDifficulty

_ids = itertools.count(1)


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


def _task(db, category, *, active=True, tier=None, species=None):
    task = Task(category_id=category.id, title=f"task-{next(_ids)}", prompt="p", active=active)
    db.add(task)
    db.flush()
    if tier is not None:
        db.add(TaskDifficulty(task_id=task.id, tier=tier))
    if species is not None:
        db.add(ReconTask(task_id=task.id, species_slug=species))
    db.flush()
    return task


def _outputs(db, gen, task, *sources, hidden=False, gold=False):
    for source in sources:
        db.add(
            ModelOutput(
                task_id=task.id,
                generator_id=gen.id,
                asset_path=f"out-{next(_ids)}.glb",
                source=source,
                hidden_at=dt.datetime(2026, 1, 1) if hidden else None,
                is_gold=gold,
            )
        )
    db.flush()


def _corpus(db):
    """Five active tasks across the three kingdoms, plus one withdrawn and one decoy output.

    | task   | category         | tier     | reference scan | visible output sources        |
    |--------|------------------|----------|----------------|-------------------------------|
    | rose   | plants           | easy     | rosa-canina    | api:tripo x2                  |
    | rose2  | plants           | hard     | rosa-canina    | bio3d-arena                   |
    | synth  | synthetic-plants | moderate | -              | procedural:lpy x3             |
    | bolete | fungi            | moderate | boletus-edulis | api:tripo x2, procedural:lpy  |
    | beetle | animals          | -        | -              | api:fal x2                    |

    rose also has a hidden output and bolete a gold one, each with a source no visible output
    has, so counting either would change n_outputs, provenance_types and by_provenance.
    """
    cats = {
        slug: Category(slug=slug, name=slug)
        for slug in ("plants", "synthetic-plants", "fungi", "animals")
    }
    gen = Generator(slug="gen", name="Gen")
    db.add_all([*cats.values(), gen])
    db.flush()
    rose = _task(db, cats["plants"], tier="easy", species="rosa-canina")
    _outputs(db, gen, rose, "api:tripo", "api:tripo")
    _outputs(db, gen, rose, "found:sketchfab", hidden=True)
    # A second task on the same species: one reference specimen, not two.
    rose2 = _task(db, cats["plants"], tier="hard", species="rosa-canina")
    _outputs(db, gen, rose2, "bio3d-arena")
    synth = _task(db, cats["synthetic-plants"], tier="moderate")
    _outputs(db, gen, synth, "procedural:lpy", "procedural:lpy", "procedural:lpy")
    bolete = _task(db, cats["fungi"], tier="moderate", species="boletus-edulis")
    _outputs(db, gen, bolete, "api:tripo", "api:tripo", "procedural:lpy")
    _outputs(db, gen, bolete, "commissioned", gold=True)
    beetle = _task(db, cats["animals"])
    _outputs(db, gen, beetle, "api:fal", "api:fal")
    return cats, gen


def _scopes(cats):
    """The category ids each kingdom's page passes (kingdoms.category_ids_for_kingdom)."""
    return {
        "plants": {cats["plants"].id, cats["synthetic-plants"].id},
        "fungi": {cats["fungi"].id},
        "animals": {cats["animals"].id},
    }


def _bars(*triples):
    return [{"key": k, "count": c, "pct": p} for k, c, p in triples]


def _prov(*rows):
    return [
        {"key": k, "label": lab, "count": c, "pct": p, "color": col} for k, lab, c, p, col in rows
    ]


ZERO_TIERS = _bars(("easy", 0, 0.0), ("moderate", 0, 0.0), ("hard", 0, 0.0))

# The corpus above with no kingdom chosen. Visible outputs: plants 6 (rose 2, rose2 1, synth 3),
# fungi 3, animals 2. Tiered: easy 2, moderate 6 (synth 3 + bolete 3), hard 1; beetle has no tier.
ALL_KINGDOMS = {
    "ref_specimens": 2,
    "kingdoms_represented": 3,
    "n_outputs": 11,
    "provenance_types": 4,
    "by_kingdom": _bars(("plants", 6, 54.5), ("fungi", 3, 27.3), ("animals", 2, 18.2)),
    "by_tier": _bars(("easy", 2, 22.2), ("moderate", 6, 66.7), ("hard", 1, 11.1)),
    "by_provenance": _prov(
        ("api", "API", 6, 54.5, "var(--accent)"),
        ("procedural", "Procedural", 4, 36.4, "var(--accent2)"),
        ("bio3d-arena", "Bio3D Arena", 1, 9.1, "var(--win)"),
    ),
}


def test_all_kingdoms_counts_every_visible_output_of_every_kingdom(db):
    _corpus(db)

    assert dataset.dataset_composition(db, None) == ALL_KINGDOMS


def test_each_kingdom_scope_counts_only_its_own_active_tasks(db):
    """The kingdom scopes, with a retired plant task whose output is visible.

    The retired task has a visible output with a source no live task has and a `hard` tier, so
    counting it would show in plants' n_outputs, provenance_types, by_tier and by_provenance.
    Fungi has exactly one task, so a join that matched each tier or scan row to the OTHER tasks
    in scope instead of its own would find none there.
    """
    cats, gen = _corpus(db)
    retired = _task(db, cats["plants"], active=False, tier="hard")
    _outputs(db, gen, retired, "procedural:helios")
    scopes = _scopes(cats)

    assert dataset.dataset_composition(db, scopes["plants"]) == {
        "ref_specimens": 1,
        "kingdoms_represented": 1,
        "n_outputs": 6,
        "provenance_types": 3,
        "by_kingdom": _bars(("plants", 6, 100.0), ("fungi", 0, 0.0), ("animals", 0, 0.0)),
        "by_tier": _bars(("easy", 2, 33.3), ("moderate", 3, 50.0), ("hard", 1, 16.7)),
        "by_provenance": _prov(
            ("procedural", "Procedural", 3, 50.0, "var(--accent)"),
            ("api", "API", 2, 33.3, "var(--accent2)"),
            ("bio3d-arena", "Bio3D Arena", 1, 16.7, "var(--win)"),
        ),
    }
    assert dataset.dataset_composition(db, scopes["fungi"]) == {
        "ref_specimens": 1,
        "kingdoms_represented": 1,
        "n_outputs": 3,
        "provenance_types": 2,
        "by_kingdom": _bars(("plants", 0, 0.0), ("fungi", 3, 100.0), ("animals", 0, 0.0)),
        "by_tier": _bars(("easy", 0, 0.0), ("moderate", 3, 100.0), ("hard", 0, 0.0)),
        "by_provenance": _prov(
            ("api", "API", 2, 66.7, "var(--accent)"),
            ("procedural", "Procedural", 1, 33.3, "var(--accent2)"),
        ),
    }
    # No tier and no reference scan: zero specimens, and every tier bar 0 at 0.0%.
    assert dataset.dataset_composition(db, scopes["animals"]) == {
        "ref_specimens": 0,
        "kingdoms_represented": 1,
        "n_outputs": 2,
        "provenance_types": 1,
        "by_kingdom": _bars(("plants", 0, 0.0), ("fungi", 0, 0.0), ("animals", 2, 100.0)),
        "by_tier": ZERO_TIERS,
        "by_provenance": _prov(("api", "API", 2, 100.0, "var(--accent)")),
    }


def test_all_kingdoms_leaves_out_retired_tasks_as_each_kingdom_does(db):
    """Regression: with no kingdom chosen, outputs were not limited to active tasks.

    `category_ids=None` skipped the filter that limits outputs to the selected (active) tasks,
    so a retired task's outputs counted in n_outputs, provenance_types, by_tier and
    by_provenance but not in by_kingdom, whose legend then summed to less than the "N model
    outputs" header above it, and in no kingdom's own view. On the unfixed code this corpus
    gave n_outputs 12 while by_kingdom and the three kingdom views each summed to 11.
    """
    cats, gen = _corpus(db)
    retired = _task(db, cats["plants"], active=False, tier="hard")
    _outputs(db, gen, retired, "procedural:helios")

    every = dataset.dataset_composition(db, None)

    # The retired task changes nothing, and the live tasks' 11 outputs all still count.
    assert every == ALL_KINGDOMS
    assert sum(seg["count"] for seg in every["by_kingdom"]) == every["n_outputs"]
    per_kingdom = [
        dataset.dataset_composition(db, ids)["n_outputs"] for ids in _scopes(cats).values()
    ]
    assert per_kingdom == [6, 3, 2]
    assert sum(per_kingdom) == every["n_outputs"]

    # Positive control: the same output counts once its task is active again.
    retired.active = True
    db.flush()
    assert dataset.dataset_composition(db, None)["n_outputs"] == 12


def test_provenance_buckets_by_prefix_with_labels_order_and_colours(db):
    """by_provenance groups `source` by the text before its FIRST ':', most outputs first.

    Every bucket has a different count, so the order is fixed whatever order the rows come
    back in. Seven buckets take the six palette colours and then wrap to the first. Labels:
    api/mri/ct are acronyms; any other key has '-' and '_' made spaces and is title-cased. An
    empty source and an empty prefix (':orphan') both fall into one 'unknown' bucket.
    `provenance_types` counts distinct whole sources (11 here), not buckets.
    """
    cats = {"plants": Category(slug="plants", name="plants")}
    gen = Generator(slug="gen", name="Gen")
    db.add_all([*cats.values(), gen])
    db.flush()
    task = _task(db, cats["plants"])
    _outputs(db, gen, task, *["api:tripo"] * 4, "api:fal", *["api:text:claude-opus"] * 2)
    _outputs(db, gen, task, *["procedural:lpy"] * 3, *["procedural:helios"] * 3)
    _outputs(db, gen, task, *["bio3d-arena"] * 5)
    _outputs(db, gen, task, *["mri:brain-atlas"] * 4)
    _outputs(db, gen, task, *["lab_scan:herbarium"] * 3)
    _outputs(db, gen, task, "", ":orphan")
    _outputs(db, gen, task, "ct:skull")

    comp = dataset.dataset_composition(db, None)

    assert comp["n_outputs"] == 28
    assert comp["provenance_types"] == 11
    assert comp["by_provenance"] == _prov(
        ("api", "API", 7, 25.0, "var(--accent)"),
        ("procedural", "Procedural", 6, 21.4, "var(--accent2)"),
        ("bio3d-arena", "Bio3D Arena", 5, 17.9, "var(--win)"),
        ("mri", "MRI", 4, 14.3, "var(--amber)"),
        ("lab_scan", "Lab Scan", 3, 10.7, "var(--bad)"),
        ("unknown", "Unknown", 2, 7.1, "var(--faint)"),
        ("ct", "CT", 1, 3.6, "var(--accent)"),
    )


def test_an_empty_instance_shows_zeros_until_its_first_output(db):
    """A fresh instance: every count 0 and every percentage 0.0, not a division by zero.
    Its first output then fills each bar at 100%, the positive control."""
    assert dataset.dataset_composition(db, None) == {
        "ref_specimens": 0,
        "kingdoms_represented": 0,
        "n_outputs": 0,
        "provenance_types": 0,
        "by_kingdom": _bars(("plants", 0, 0.0), ("fungi", 0, 0.0), ("animals", 0, 0.0)),
        "by_tier": ZERO_TIERS,
        "by_provenance": [],
    }

    fungi = Category(slug="fungi", name="fungi")
    gen = Generator(slug="gen", name="Gen")
    db.add_all([fungi, gen])
    db.flush()
    _outputs(db, gen, _task(db, fungi, tier="hard", species="amanita-muscaria"), "api:tripo")

    assert dataset.dataset_composition(db, None) == {
        "ref_specimens": 1,
        "kingdoms_represented": 1,
        "n_outputs": 1,
        "provenance_types": 1,
        "by_kingdom": _bars(("plants", 0, 0.0), ("fungi", 1, 100.0), ("animals", 0, 0.0)),
        "by_tier": _bars(("easy", 0, 0.0), ("moderate", 0, 0.0), ("hard", 1, 100.0)),
        "by_provenance": _prov(("api", "API", 1, 100.0, "var(--accent)")),
    }
