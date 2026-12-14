# tests/test_trait_pages.py
from __future__ import annotations

import re
import uuid
from contextlib import contextmanager

import pytest

from fastapi.testclient import TestClient
from app.database import SessionLocal
from app.main import app
from app.models import TraitRubric

client = TestClient(app)


def test_trait_json_endpoints_shape():
    r = client.get("/api/trait_scores.json")
    assert r.status_code == 200
    data = r.json()
    assert "generators" in data and isinstance(data["generators"], list)
    r2 = client.get("/api/traits.json")
    assert r2.status_code == 200
    assert "rubrics" in r2.json()


def test_trait_scorecard_route_handles_missing_output():
    # unknown output → 404, not 500
    assert client.get("/trait/99999999").status_code == 404


@contextmanager
def _rubric(traits_json: str):
    """A task with one output, a rubric holding `traits_json`, and one verdict on trait `a`. The
    rubric and verdict are removed afterwards: the suite shares one database and
    /api/traits.json reads every rubric in it."""
    from app.database import SessionLocal
    from app.models import Category, Generator, ModelOutput, Task, TraitRubric, TraitVerdict

    tag = uuid.uuid4().hex[:8]
    with SessionLocal() as db:
        cat = Category(slug=f"tp-{tag}", name="C")
        db.add(cat)
        db.flush()
        task = Task(category_id=cat.id, title=f"tp-{tag}", prompt="p")
        gen = Generator(slug=f"tp-{tag}", name="G")
        db.add_all([task, gen])
        db.flush()
        out = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path="x.glb")
        rubric = TraitRubric(task_id=task.id, taxon=f"Taxon {tag}", traits_json=traits_json)
        db.add_all([out, rubric])
        db.flush()
        verdict = TraitVerdict(
            output_id=out.id,
            rubric_id=rubric.id,
            trait_key="a",
            trait_class="color",
            verdict="present_correct",
        )
        db.add(verdict)
        db.commit()
        ids = (out.id, rubric.id, verdict.id)
    try:
        yield ids
    finally:
        with SessionLocal() as db:
            db.delete(db.get(TraitVerdict, ids[2]))
            db.flush()  # the verdict references the rubric
            db.delete(db.get(TraitRubric, ids[1]))
            db.commit()


BAD_TRAITS = pytest.mark.parametrize(
    ("bad", "says"),
    [
        ('[{"key": "a", "expected": "red"', "not valid JSON"),
        # Valid JSON that is not a list: iterating a dict gave its keys (str has no .get), and
        # a number raised TypeError, neither naming the rubric.
        ('{"key": "a"}', "traits_json is a dict, not a list"),
        ("5", "traits_json is a int, not a list"),
    ],
)


@BAD_TRAITS
def test_trait_scorecard_raises_on_a_rubric_that_does_not_parse(bad, says):
    """`except JSONDecodeError: pass` rendered every verdict as "expected —, citation —", as if
    the rubric had no such traits; the corrupt row was never named."""
    with _rubric(bad) as (output_id, rubric_id, _):
        with pytest.raises(ValueError, match=rf"trait rubric {rubric_id} .*{says}"):
            client.get(f"/trait/{output_id}")


def test_trait_scorecard_shows_the_rubric_entry_for_each_verdict():
    """Positive control for the test above: a readable rubric's entry is joined to the verdict."""
    traits = '[{"key": "a", "expected": "deep crimson", "citation": "Flora Europaea"}]'
    with _rubric(traits) as (output_id, _, _):
        r = client.get(f"/trait/{output_id}")
    assert r.status_code == 200
    assert "deep crimson" in r.text and "Flora Europaea" in r.text


@BAD_TRAITS
def test_traits_json_names_a_rubric_that_does_not_parse_and_serves_the_rest(caplog, bad, says):
    """`except JSONDecodeError: traits = []` served a corrupt rubric as one with no traits.
    Raising instead failed the whole endpoint over one rubric. That rubric's entry now carries
    no traits and an error naming it, logged at ERROR; the others are served as before."""
    good_traits = '[{"key": "b", "expected": "green"}]'
    with _rubric(good_traits) as (_, good_id, _), _rubric(bad) as (_, bad_id, _):
        with caplog.at_level("ERROR", logger="app.routes.research"):
            r = client.get("/api/traits.json")
        assert r.status_code == 200
        with SessionLocal() as db:
            bad_task = db.get(TraitRubric, bad_id).task_id
            good_task = db.get(TraitRubric, good_id).task_id
        by_task = {e["task_id"]: e for e in r.json()["rubrics"]}
        assert by_task[bad_task]["traits"] is None
        assert re.match(rf"trait rubric {bad_id} .*{says}", by_task[bad_task]["error"])
        assert by_task[good_task]["traits"] == [{"key": "b", "expected": "green"}]
        assert "error" not in by_task[good_task]
    assert any(
        rec.levelname == "ERROR" and f"trait rubric {bad_id}" in rec.getMessage()
        for rec in caplog.records
    )
