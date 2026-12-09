"""Exact values for `app.spotlight.build_spotlight`, the data behind /spotlight/<slug>.

Before these tests the function was reached by tests that each read one or two fields of one
card (`cls`, `label`, `render`, a flag kind) or checked that the page rendered, and 66 of its 175
mutants survived the nightly mutation run (#195): the gold-decoy filter, the critique lookup, the
label rule, every URL on a card, the caveat, most of the provenance block and the "?" fallbacks
could all change with no test failing. Every assertion here compares whole returned values to
literals.

Each test gets a private in-memory database (as tests/test_dataset_composition.py does), its own
SPOTLIGHTS registry, and a storage backend whose URL prefix nothing else produces. A URL in the
result therefore has to come from `url_for` on the right path: a raw path, or `url_for(None)`
(which this backend turns into ".../None"), cannot pass for one.
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import spotlight
from app.models import Base, Category, Critique, Generator, Metric, ModelOutput, Task
from app.storage import LocalStorageBackend

CDN = "https://cdn.test/assets"

WITH_REFERENCE = {
    "slug": "testus",
    "kingdom": "plants",
    "task_title": "Testus plantus — single-image → 3D reconstruction",
    "emoji": "\U0001f331",
    "lineage": "Plantae › Testales › Testaceae › Testus",
    "common": "Test plant",
    "featured": True,
    "order": 0,
    "blurb": "How image→3D models handle a test plant.",
    "reference_image": "reference/testus_ref.jpg",
    "reference_credit": "Photo: A. Photographer / Wikimedia Commons, CC-BY-SA-4.0",
}
# Like the arabidopsis and barley-mri entries: no reference photo and no reference_credit key.
NO_REFERENCE = {
    "slug": "nudus",
    "kingdom": "plants",
    "task_title": "Nudus plantus — single-image → 3D reconstruction",
    "emoji": "\U0001f33e",
    "lineage": "Plantae › Nudales › Nudaceae › Nudus",
    "common": "Bare plant",
    "featured": False,
    "order": 1,
    "blurb": "A subject with no curated photo.",
    "reference_image": None,
}
NO_REFERENCE_EMPTY_PAGE = {
    "slug": "nudus",
    "title": "Nudus plantus — single-image → 3D reconstruction",
    "blurb": "A subject with no curated photo.",
    "featured": False,
    "reference_image": None,
    "reference_credit": None,
    "models": [],
}
UNSCORED_METRICS = {
    "chamfer": None,
    "fscore": None,
    "coverage": None,
    "tau": None,
    "gt_band_lo": None,
    "gt_band_hi": None,
    "within_variation": None,
}


@pytest.fixture(autouse=True)
def registry(monkeypatch, tmp_path):
    monkeypatch.setattr(spotlight, "SPOTLIGHTS", [WITH_REFERENCE, NO_REFERENCE])
    monkeypatch.setattr(spotlight, "get_storage", lambda: LocalStorageBackend(tmp_path, CDN))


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


def _category(db):
    cat = Category(slug="plants", name="Plants")
    db.add(cat)
    db.flush()
    return cat


def _task(db, cat, title):
    task = Task(category_id=cat.id, title=title, prompt="p")
    db.add(task)
    db.flush()
    return task


def _generators(db, *pairs):
    gens = {slug: Generator(slug=slug, name=name) for slug, name in pairs}
    db.add_all(gens.values())
    db.flush()
    return gens


def _output(db, task, gen_id, asset_path, **fields):
    out = ModelOutput(task_id=task.id, generator_id=gen_id, asset_path=asset_path, **fields)
    db.add(out)
    db.flush()
    return out


def _sorted(page):
    """The page with its cards in id order. build_spotlight keeps the database's row order, which
    no ORDER BY fixes, so no assertion here depends on it."""
    return {**page, "models": sorted(page["models"], key=lambda m: m["id"])}


def test_the_whole_page_for_a_subject_with_every_kind_of_card(db):
    """WITH_REFERENCE's task with four listed outputs, and two rows the page must leave out.

    | card     | source      | title       | meta_json                  | metric  | critique |
    |----------|-------------|-------------|----------------------------|---------|----------|
    | recon    | bio3d-arena | recon run 3 | input_image, depiction     | in band | rendered |
    | fruit    | objaverse   | Ripe fruit  | depiction, caveat          | outside | failed   |
    | scan     | plant3d     | scanA       | depiction, dataset, points | -       | -        |
    | untitled | sketchfab   | (empty)     | "" (the empty string)      | -       | -        |

    Left out: a gold decoy on this task, and an output of another task. Both are inserted before
    the listed outputs, so a query that lost either filter meets them first, and the other task's
    output carries the first metric and critique rows, so a lookup by the wrong output id finds
    them.
    """
    cat = _category(db)
    other = _task(db, cat, "Another subject")
    task = _task(db, cat, WITH_REFERENCE["task_title"])
    gens = _generators(
        db,
        ("own-recon", "Own Recon"),
        ("objaverse", "Objaverse"),
        ("scan:plant3d", "Plant3D (Salk)"),
        ("sketchfab", "Sketchfab"),
    )
    elsewhere = _output(
        db, other, gens["own-recon"].id, "outputs/elsewhere.glb", title="other subject's run"
    )
    gold = _output(
        db, task, gens["own-recon"].id, "outputs/gold.glb", title="gold decoy", is_gold=True
    )
    recon = _output(
        db,
        task,
        gens["own-recon"].id,
        "outputs/recon.glb",
        title="recon run 3",
        meta_json=json.dumps(
            {"input_image": "reference/testus_input.jpg", "depiction": "whole_plant"}
        ),
    )
    fruit = _output(
        db,
        task,
        gens["objaverse"].id,
        "outputs/fruit.gltf",
        title="Ripe fruit",
        asset_format="gltf",
        meta_json=json.dumps({"depiction": "fruit", "caveat": "fruit only, no plant"}),
        source="objaverse",
        license="CC-BY-4.0",
        attribution="Fruit Modeller (Objaverse)",
        external_url="https://objaverse.example/fruit",
    )
    scan = _output(
        db,
        task,
        gens["scan:plant3d"].id,
        "outputs/scan.glb",
        title="scanA",
        meta_json=json.dumps(
            {"depiction": "whole_plant", "dataset": "plant3d", "render": "points"}
        ),
        source="plant3d",
        license="CC-BY 4.0",
        attribution="Plant3D (Salk)",
        external_url="https://plant3d.example/scanA",
    )
    untitled = _output(
        db,
        task,
        gens["sketchfab"].id,
        "outputs/untitled.glb",
        title="",
        meta_json="",
        source="sketchfab",
        license="CC-BY-4.0",
        attribution="Someone on Sketchfab",
    )
    db.add_all(
        [
            Metric(
                output_id=elsewhere.id,
                chamfer=0.5,
                fscore=0.1,
                coverage=0.1,
                tau=0.03,
                gt_band_lo=0.2,
                gt_band_hi=0.3,
                species_verdict="FAIL",
            ),
            Metric(
                output_id=recon.id,
                chamfer=0.12,
                fscore=0.81,
                coverage=0.92,
                tau=0.01,
                gt_band_lo=0.1,
                gt_band_hi=0.14,
                species_verdict="PASS",
            ),
            Metric(
                output_id=fruit.id,
                chamfer=0.31,
                fscore=0.27,
                coverage=0.44,
                tau=0.02,
                gt_band_lo=0.11,
                gt_band_hi=0.15,
                species_verdict="FAIL",
            ),
            Critique(
                output_id=elsewhere.id,
                render_path="spotlight/elsewhere.png",
                critic_note="the other subject's note",
            ),
            Critique(
                output_id=recon.id,
                render_path="spotlight/recon.png",
                critic_note="Leaf count right; stem too thick.",
            ),
            # A capture that failed: the row exists, with no render and no note.
            Critique(output_id=fruit.id, render_path=None, status="error"),
        ]
    )
    db.flush()

    assert _sorted(spotlight.build_spotlight(db, "testus")) == {
        "slug": "testus",
        "title": "Testus plantus — single-image → 3D reconstruction",
        "blurb": "How image→3D models handle a test plant.",
        "featured": True,
        "reference_image": f"{CDN}/reference/testus_ref.jpg",
        "reference_credit": "Photo: A. Photographer / Wikimedia Commons, CC-BY-SA-4.0",
        "models": [
            {
                "id": recon.id,
                "generator": "own-recon",
                "generator_name": "Own Recon",
                "cls": "ai",
                "dataset": None,
                "render": "mesh",
                "found": False,
                # Our own output: labelled by its generator, not by its title.
                "label": "Own Recon",
                "depiction": "whole_plant",
                "input_image_url": f"{CDN}/reference/testus_input.jpg",
                "caveat": None,
                "format": "glb",
                "asset_url": f"{CDN}/outputs/recon.glb",
                "thumbnail_url": f"{CDN}/spotlight/recon.png",
                "metrics": {
                    "chamfer": 0.12,
                    "fscore": 0.81,
                    "coverage": 0.92,
                    "tau": 0.01,
                    "gt_band_lo": 0.1,
                    "gt_band_hi": 0.14,
                    "within_variation": "PASS",
                },
                "flags": [("ok", "within natural variation")],
                "critic_note": "Leaf count right; stem too thick.",
                "provenance": {
                    "source": "bio3d-arena",
                    "license": None,
                    "attribution": None,
                    "external_url": None,
                },
            },
            {
                "id": fruit.id,
                "generator": "objaverse",
                "generator_name": "Objaverse",
                "cls": "found",
                "dataset": None,
                "render": "mesh",
                "found": True,
                # A found object with a title: labelled by its object name, not "Objaverse".
                "label": "Ripe fruit",
                "depiction": "fruit",
                "input_image_url": None,
                "caveat": "fruit only, no plant",
                "format": "gltf",
                "asset_url": f"{CDN}/outputs/fruit.gltf",
                "thumbnail_url": None,
                "metrics": {
                    "chamfer": 0.31,
                    "fscore": 0.27,
                    "coverage": 0.44,
                    "tau": 0.02,
                    "gt_band_lo": 0.11,
                    "gt_band_hi": 0.15,
                    "within_variation": "FAIL",
                },
                "flags": [
                    ("shape", "outside natural variation"),
                    ("coverage", "missing geometry"),
                    ("surface", "low F-score@τ"),
                ],
                "critic_note": "",
                "provenance": {
                    "source": "objaverse",
                    "license": "CC-BY-4.0",
                    "attribution": "Fruit Modeller (Objaverse)",
                    "external_url": "https://objaverse.example/fruit",
                },
            },
            {
                "id": scan.id,
                "generator": "scan:plant3d",
                "generator_name": "Plant3D (Salk)",
                "cls": "scan",
                "dataset": "plant3d",
                "render": "points",
                "found": True,
                "label": "scanA",
                "depiction": "whole_plant",
                "input_image_url": None,
                "caveat": None,
                "format": "glb",
                "asset_url": f"{CDN}/outputs/scan.glb",
                "thumbnail_url": None,
                "metrics": UNSCORED_METRICS,
                "flags": [("unscored", "no objective score")],
                "critic_note": "",
                "provenance": {
                    "source": "plant3d",
                    "license": "CC-BY 4.0",
                    "attribution": "Plant3D (Salk)",
                    "external_url": "https://plant3d.example/scanA",
                },
            },
            {
                "id": untitled.id,
                "generator": "sketchfab",
                "generator_name": "Sketchfab",
                "cls": "found",
                "dataset": None,
                "render": "mesh",
                "found": True,
                # A found object with no title falls back to its generator's name.
                "label": "Sketchfab",
                "depiction": None,
                "input_image_url": None,
                "caveat": None,
                "format": "glb",
                "asset_url": f"{CDN}/outputs/untitled.glb",
                "thumbnail_url": None,
                "metrics": UNSCORED_METRICS,
                "flags": [("unscored", "no objective score")],
                "critic_note": "",
                "provenance": {
                    "source": "sketchfab",
                    "license": "CC-BY-4.0",
                    "attribution": "Someone on Sketchfab",
                    "external_url": None,
                },
            },
        ],
    }

    # The two rows are left out for the reasons above, not by an accident of the fixture: once
    # the decoy is not gold and the other output belongs to this task, both are listed.
    gold.is_gold = False
    elsewhere.task_id = task.id
    db.flush()
    listed = [m["id"] for m in spotlight.build_spotlight(db, "testus")["models"]]
    assert sorted(listed) == sorted(o.id for o in (elsewhere, gold, recon, fruit, scan, untitled))


def test_an_unknown_slug_has_no_page_and_a_registered_one_does(db):
    _task(db, _category(db), NO_REFERENCE["task_title"])

    assert spotlight.build_spotlight(db, "no-such-subject") is None
    assert spotlight.build_spotlight(db, "nudus") == NO_REFERENCE_EMPTY_PAGE


def test_a_registered_subject_has_no_page_until_its_own_task_exists(db):
    cat = _category(db)
    _task(db, cat, "Another subject")
    assert spotlight.build_spotlight(db, "nudus") is None

    _task(db, cat, NO_REFERENCE["task_title"])
    assert spotlight.build_spotlight(db, "nudus") == NO_REFERENCE_EMPTY_PAGE


def test_an_output_whose_generator_row_is_gone_shows_question_marks(db):
    """`gen` is None only for an output whose generator row does not exist. The app's engine
    enforces foreign keys (app/database.py), so such a row can only come from before that, or
    from an engine without enforcement, as this private one is. The page must still list it, with
    "?" for the generator, beside a card whose generator is present."""
    task = _task(db, _category(db), WITH_REFERENCE["task_title"])
    gens = _generators(db, ("own-recon", "Own Recon"))
    kept = _output(db, task, gens["own-recon"].id, "outputs/kept.glb", title="kept run")
    orphan = _output(db, task, gens["own-recon"].id + 1, "outputs/orphan.glb", title="orphan run")
    assert db.get(Generator, orphan.generator_id) is None

    def card(out, generator, generator_name, label):
        return {
            "id": out.id,
            "generator": generator,
            "generator_name": generator_name,
            "cls": "ai",
            "dataset": None,
            "render": "mesh",
            "found": False,
            "label": label,
            "depiction": None,
            "input_image_url": None,
            "caveat": None,
            "format": "glb",
            "asset_url": f"{CDN}/{out.asset_path}",
            "thumbnail_url": None,
            "metrics": UNSCORED_METRICS,
            "flags": [("unscored", "no objective score")],
            "critic_note": "",
            "provenance": {
                "source": "bio3d-arena",
                "license": None,
                "attribution": None,
                "external_url": None,
            },
        }

    assert _sorted(spotlight.build_spotlight(db, "testus"))["models"] == [
        card(kept, "own-recon", "Own Recon", "Own Recon"),
        card(orphan, "?", "?", "?"),
    ]
