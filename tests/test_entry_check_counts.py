"""/coverage states how many outputs each method lost at the entry check.

The public database cannot answer that: the export drops failed outputs, so counting there
always gives 0. The numbers come from scripts/entry_check_counts.py, run on the study database.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid

import pytest
from fastapi.testclient import TestClient

from app import paradigms, service
from app.database import SessionLocal
from app.main import app
from app.models import Admissibility, Category, Completeness, Generator, ModelOutput, Task
from scripts.entry_check_counts import GROUP_PHOTOS, entry_check_counts
from tests.factories import cascade_delete, mark_evaluated

PREFIX = "entrycheck"


@pytest.fixture(autouse=True)
def _only_my_rows():
    yield
    with SessionLocal() as db:
        cascade_delete(db, ModelOutput, ModelOutput.asset_path.like(f"{PREFIX}/%"))
        cascade_delete(db, Task, Task.title.like(f"{PREFIX}-%"))
        cascade_delete(db, Generator, Generator.slug.like(f"{PREFIX}-%"))
        cascade_delete(db, Category, Category.slug.like(f"{PREFIX}-%"))


def _outputs(db, specs):
    """One output per spec: (admitted, hidden, gold, input photo)."""
    tag = uuid.uuid4().hex[:8]
    cat = Category(slug=f"{PREFIX}-{tag}", name="C")
    db.add(cat)
    db.flush()
    task = Task(category_id=cat.id, title=f"{PREFIX}-{tag}", prompt="p")
    gen = Generator(slug=f"{PREFIX}-{tag}", name="g", kind="model", paradigm="image_recon")
    db.add_all([task, gen])
    db.flush()
    for admitted, hidden, gold, photo in specs:
        o = ModelOutput(
            task_id=task.id,
            generator_id=gen.id,
            asset_path=f"{PREFIX}/{uuid.uuid4().hex}.glb",
            asset_format="glb",
            is_gold=gold,
            hidden_at=dt.datetime(2026, 8, 1) if hidden else None,
            meta_json=json.dumps({"input_image": photo}) if photo else None,
        )
        db.add(o)
        db.flush()
        mark_evaluated(db, o)
        if not admitted:
            db.query(Admissibility).filter_by(output_id=o.id, predicate="structural").update(
                {"admit": False}
            )
        # Hidden rows are checked last, so a date that counts them comes out too late.
        db.query(Admissibility).filter_by(output_id=o.id).update(
            {"computed": dt.datetime(2026, 9 if hidden else 7, 1)}
        )
    db.commit()
    return {gen.slug}, {task.title}


def test_counts_failures_among_the_outputs_that_were_up_for_publication():
    group = sorted(GROUP_PHOTOS)[0]
    with SessionLocal() as db:
        slugs, titles = _outputs(
            db,
            [
                (True, False, False, None),
                (True, False, False, group),
                (False, False, False, group),
                (False, False, False, "reference/other.jpg"),
                (False, True, False, group),  # hidden by an administrator: not counted
                (False, False, True, None),  # calibration row: not counted
            ],
        )
        got = entry_check_counts(db, slugs, titles)
        assert got["as_of"] == "2026-07-01"  # the hidden row's later check does not count
        assert got["methods"] == {
            "image_recon": {
                "entered": 4,
                "failed": 2,
                "group_photo_entered": 2,
                "group_photo_failed": 1,
            }
        }
        # Completeness verdicts live in their own table and are part of the check.
        counted = db.query(ModelOutput).filter(ModelOutput.asset_path.like(f"{PREFIX}/%")).first()
        db.add(
            Completeness(
                output_id=counted.id, category="complete", computed=dt.datetime(2026, 7, 9)
            )
        )
        db.commit()
        assert entry_check_counts(db, slugs, titles)["as_of"] == "2026-07-09"
        # A method or subject the public site does not carry is not part of its numbers.
        assert entry_check_counts(db, set(), titles)["methods"] == {}
        assert entry_check_counts(db, slugs, set())["methods"] == {}


def test_the_shipped_counts_are_consistent():
    methods = service.ENTRY_CHECK["methods"]
    dt.date.fromisoformat(service.ENTRY_CHECK["as_of"])
    assert set(methods) == {"agentic", "image_recon", "procedural_llm", "text_native"}
    for n in methods.values():
        assert 0 <= n["failed"] <= n["entered"]
        assert 0 <= n["group_photo_failed"] <= min(n["failed"], n["group_photo_entered"])
    # Only a method that is given a photo can fail because of one.
    assert [p for p, n in methods.items() if n["group_photo_entered"]] == ["image_recon"]


def test_the_page_shows_every_method_with_its_failures():
    client = TestClient(app)
    text = " ".join(re.sub(r"<[^>]+>", " ", client.get("/coverage").text).split())
    for paradigm, n in service.ENTRY_CHECK["methods"].items():
        name = paradigms.DISPLAY_NAMES[paradigm]
        share = round(100 * n["failed"] / n["entered"])
        assert f"{name} {n['failed']} of {n['entered']} ({share}%)" in text
    recon = service.ENTRY_CHECK["methods"]["image_recon"]
    assert f"{recon['group_photo_failed']} of the {recon['failed']}" in text
    assert "No independent human audit has been done yet" in text
    assert client.get("/api/coverage.json").json()["entry_check"] == service.ENTRY_CHECK
