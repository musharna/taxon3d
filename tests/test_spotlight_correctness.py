"""Correctness review of `app.spotlight` (2026-12-15): one test per reproduced defect, each
beside a positive control that the valid path is unchanged.

- One output whose `meta_json` is not valid JSON, or is valid JSON but not an object, or names
  an `input_image` that is not a path, raised out of `build_spotlight` and 500'd the whole
  /spotlight/<slug> page. It is now that card's failure: the card is listed with a
  `meta_error` naming the output, the page shows it, and it is logged at ERROR.
- `model_counts` counted every task with a subject's title while `build_spotlight` lists one of
  them, so the index's "N models" badge disagreed with the page it links to whenever two tasks
  share a title. Both now resolve the subject to the same task (the oldest).
- `derive_flags` read a NaN chamfer (storable on Postgres) as `("ok", "scored")`.
- The page formatted `gt_band_hi` whenever `gt_band_lo` was set, so a metric with only one side
  of the band (the scorer reads the two keys independently) 500'd the page.

Each test gets a private in-memory database, as tests/test_build_spotlight.py does.
"""

from __future__ import annotations

import json
import logging
import math

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app import config, spotlight
from app.database import get_db, init_db
from app.models import Base, Category, Generator, Metric, ModelOutput, Task
from app.storage import LocalStorageBackend

CDN = "https://cdn.test/assets"
TITLE = "Testus plantus — single-image → 3D reconstruction"
SPOT = {
    "slug": "testus",
    "kingdom": "plants",
    "task_title": TITLE,
    "emoji": "\U0001f331",
    "lineage": "Plantae › Testales",
    "common": "Test plant",
    "featured": True,
    "order": 0,
    "blurb": "A test subject.",
    "reference_image": None,
}
UNSCORED = [("unscored", "no objective score")]


@pytest.fixture(autouse=True)
def registry(monkeypatch, tmp_path):
    monkeypatch.setattr(spotlight, "SPOTLIGHTS", [SPOT])
    monkeypatch.setattr(spotlight, "get_storage", lambda: LocalStorageBackend(tmp_path, CDN))


@pytest.fixture
def db():
    # StaticPool + no thread check: the route tests serve this one connection from
    # TestClient's worker thread.
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    session = Session(engine)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _task(db, title=TITLE):
    cat = db.query(Category).first()
    if cat is None:
        cat = Category(slug="plants", name="Plants")
        db.add(cat)
        db.flush()
    task = Task(category_id=cat.id, title=title, prompt="p")
    db.add(task)
    db.flush()
    return task


def _gen(db, slug="own-recon", name="Own Recon"):
    gen = Generator(slug=slug, name=name)
    db.add(gen)
    db.flush()
    return gen


def _output(db, task, gen, asset_path, **fields):
    out = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=asset_path, **fields)
    db.add(out)
    db.flush()
    return out


def _card(out, **overrides):
    """The card build_spotlight gives one of our own unscored outputs with no critique."""
    card = {
        "id": out.id,
        "generator": "own-recon",
        "generator_name": "Own Recon",
        "cls": "ai",
        "dataset": None,
        "render": "mesh",
        "found": False,
        "label": "Own Recon",
        "depiction": None,
        "input_image_url": None,
        "caveat": None,
        "format": "glb",
        "asset_url": f"{CDN}/{out.asset_path}",
        "thumbnail_url": None,
        "metrics": {
            "chamfer": None,
            "fscore": None,
            "coverage": None,
            "tau": None,
            "gt_band_lo": None,
            "gt_band_hi": None,
            "within_variation": None,
        },
        "flags": UNSCORED,
        "critic_note": "",
        "provenance": {
            "source": "bio3d-arena",
            "license": None,
            "attribution": None,
            "external_url": None,
        },
    }
    card.update(overrides)
    return card


def _by_id(page):
    return {m["id"]: m for m in page["models"]}


# --- an unreadable provenance record is its card's failure, not the page's -----------------

GOOD_META = json.dumps(
    {
        "depiction": "whole_plant",
        "input_image": "reference/testus_input.jpg",
        "caveat": "leaves only",
        "dataset": "plant3d",
        "render": "points",
    }
)
GOOD_CARD_FIELDS = {
    "depiction": "whole_plant",
    "input_image_url": f"{CDN}/reference/testus_input.jpg",
    "caveat": "leaves only",
    "dataset": "plant3d",
    "render": "points",
}

# meta_json value -> the reason the card names (after "output <id>: meta_json <repr> ").
UNREADABLE = {
    "{not json": "is not valid JSON",
    "null": "is not a JSON object",
    "[]": "is not a JSON object",
    '["input_image"]': "is not a JSON object",
    "3": "is not a JSON object",
    '"reference/x.jpg"': "is not a JSON object",
    '{"input_image": 5}': "has an input_image that is not a path",
    '{"input_image": ["reference/x.jpg"]}': "has an input_image that is not a path",
}


@pytest.mark.parametrize("meta_json", list(UNREADABLE))
def test_one_unreadable_meta_json_is_that_cards_error_not_the_pages(db, caplog, meta_json):
    task = _task(db)
    gen = _gen(db)
    good = _output(db, task, gen, "outputs/good.glb", meta_json=GOOD_META)
    bad = _output(db, task, gen, "outputs/bad.glb", meta_json=meta_json)
    empty = _output(db, task, gen, "outputs/empty.glb", meta_json="")

    with caplog.at_level(logging.ERROR, logger="app.spotlight"):
        page = spotlight.build_spotlight(db, "testus")

    error = f"output {bad.id}: meta_json {meta_json!r} {UNREADABLE[meta_json]}"
    cards = _by_id(page)
    assert cards[bad.id]["meta_error"].startswith(error)
    # Nothing read from the unreadable record is shown as if it were provenance.
    assert {k: v for k, v in cards[bad.id].items() if k != "meta_error"} == _card(bad)
    # Positive controls: the rows beside it are served exactly as before.
    assert cards[good.id] == _card(good, **GOOD_CARD_FIELDS)
    assert cards[empty.id] == _card(empty)
    assert [r.getMessage() for r in caplog.records] == [
        f"spotlight testus: {cards[bad.id]['meta_error']}"
    ]


def test_a_readable_meta_json_logs_nothing_and_has_no_error_key(db, caplog):
    task = _task(db)
    gen = _gen(db)
    out = _output(db, task, gen, "outputs/good.glb", meta_json=GOOD_META)
    with caplog.at_level(logging.DEBUG, logger="app.spotlight"):
        page = spotlight.build_spotlight(db, "testus")
    assert page["models"] == [_card(out, **GOOD_CARD_FIELDS)]
    assert caplog.records == []


# --- the index badge counts the task the page lists --------------------------------------


def test_the_badge_counts_the_same_task_the_page_lists_when_two_tasks_share_a_title(db):
    gen = _gen(db)
    first = _task(db)
    second = _task(db)  # a second task with the subject's title (another category, a re-seed)
    for i in range(2):
        _output(db, first, gen, f"outputs/first-{i}.glb")
    for i in range(3):
        _output(db, second, gen, f"outputs/second-{i}.glb")

    page = spotlight.build_spotlight(db, "testus")
    assert sorted(m["asset_url"] for m in page["models"]) == [
        f"{CDN}/outputs/first-0.glb",
        f"{CDN}/outputs/first-1.glb",
    ]
    assert spotlight.model_counts(db) == {"testus": len(page["models"])} == {"testus": 2}


def test_the_badge_is_absent_when_the_listed_task_has_no_outputs_even_if_its_twin_has(db):
    gen = _gen(db)
    _task(db)  # the oldest task with the title: the one the page lists, and it is empty
    twin = _task(db)
    _output(db, twin, gen, "outputs/twin.glb")

    assert spotlight.build_spotlight(db, "testus")["models"] == []
    assert spotlight.model_counts(db) == {}


def test_a_single_task_per_title_is_counted_as_before(db):
    gen = _gen(db)
    task = _task(db)
    other = _task(db, "Another subject")
    for i in range(3):
        _output(db, task, gen, f"outputs/t-{i}.glb")
    _output(db, task, gen, "outputs/gold.glb", is_gold=True)
    _output(db, other, gen, "outputs/other.glb")
    assert spotlight.model_counts(db) == {"testus": 3}
    assert len(spotlight.build_spotlight(db, "testus")["models"]) == 3


# --- a NaN chamfer is not a score -----------------------------------------------------------


def _metric(**fields):
    base = dict(
        output_id=1,
        status="ok",
        chamfer=0.12,
        gt_band_lo=0.10,
        gt_band_hi=0.14,
        coverage=0.9,
        fscore=0.9,
    )
    base.update(fields)
    return Metric(**base)


def test_a_nan_chamfer_is_unscored_not_ok():
    assert derive(chamfer=math.nan) == UNSCORED
    assert derive(chamfer=math.nan, gt_band_lo=None, gt_band_hi=None) == UNSCORED
    # positive controls: finite chamfers keep their band verdicts
    assert derive(chamfer=0.12) == [("ok", "within natural variation")]
    assert derive(chamfer=0.2) == [("shape", "outside natural variation")]
    assert derive(chamfer=0.12, gt_band_lo=None, gt_band_hi=None) == [("ok", "scored")]


def derive(**fields):
    return spotlight.derive_flags(_metric(**fields))


# --- the rendered page --------------------------------------------------------------------


@pytest.fixture
def client(db, monkeypatch):
    from app.main import app

    init_db()  # the middleware's own session uses the shared test database
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)

    def _private_db():
        yield db

    app.dependency_overrides[get_db] = _private_db
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_a_metric_with_only_one_side_of_the_band_renders(db, client):
    task = _task(db)
    gen = _gen(db)
    half = _output(db, task, gen, "outputs/half.glb")
    full = _output(db, task, gen, "outputs/full.glb")
    db.add_all(
        [
            Metric(output_id=half.id, status="ok", chamfer=0.12, gt_band_lo=0.10),
            Metric(output_id=full.id, status="ok", chamfer=0.12, gt_band_lo=0.10, gt_band_hi=0.14),
        ]
    )
    db.flush()

    page = client.get("/spotlight/testus")
    assert page.status_code == 200
    # positive control: a whole band is still printed
    assert "0.10–?" in page.text
    assert "0.10–0.14" in page.text


def test_an_unreadable_card_is_named_on_the_page_beside_a_good_one(db, client):
    task = _task(db)
    gen = _gen(db)
    _output(db, task, gen, "outputs/good.glb", meta_json=GOOD_META)
    bad = _output(db, task, gen, "outputs/bad.glb", meta_json="{not json")

    page = client.get("/spotlight/testus")
    assert page.status_code == 200
    assert f"output {bad.id}: meta_json &#39;{{not json&#39; is not valid JSON" in page.text
    # positive control: the good card's provenance is on the page
    assert "leaves only" in page.text
    assert f"{CDN}/reference/testus_input.jpg" in page.text
