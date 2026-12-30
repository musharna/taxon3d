"""/coverage publishes how many of a generator's outputs a voter can actually be shown.

The page used to assert "the arena has no deprecation mechanism" and name only reference scans
and untextured outputs as held out, while an administrator hide kept a quarter of the image->3D
corpus out of the pool. These tests hold the published number to the pool's own predicate.
"""

from __future__ import annotations

import datetime as dt
import uuid

from fastapi.testclient import TestClient

from app import service
from app.database import SessionLocal
from app.main import app
from app.models import Category, Generator, ModelOutput, Task
from tests.factories import mark_evaluated

client = TestClient(app)


def setup_module(_module):
    from app.seed import seed_all

    seed_all(force=True)


def _generator_with_outputs(db, n: int, hide: int):
    """One generator with `n` outputs, `hide` of them hidden by an administrator."""
    cat = Category(slug=f"cw-{uuid.uuid4().hex[:8]}", name="C")
    db.add(cat)
    db.flush()
    t = Task(category_id=cat.id, title=f"cw-{uuid.uuid4().hex[:8]}", prompt="p")
    db.add(t)
    db.flush()
    g = Generator(slug=f"cw-{uuid.uuid4().hex}", name="g", kind="model", paradigm="image_recon")
    db.add(g)
    db.flush()
    outs = []
    for i in range(n):
        o = ModelOutput(
            task_id=t.id,
            generator_id=g.id,
            asset_path=f"cw-{uuid.uuid4().hex}.glb",
            asset_format="glb",
            hidden_at=dt.datetime(2026, 8, 1) if i < hide else None,
        )
        db.add(o)
        db.flush()
        outs.append(o)
    # The gate fails closed on an output nothing has evaluated, as in production; a fixture
    # that expects its outputs in the pool has to say they were looked at.
    mark_evaluated(db, *outs)
    db.commit()
    return g, outs


def _row_for(rows, name):
    return next(r for r in rows if r["generator"] == name)


def test_votable_counts_what_the_pool_would_serve_not_what_was_produced():
    with SessionLocal() as db:
        g, outs = _generator_with_outputs(db, n=5, hide=2)
        rows = service.coverage_summary(db)["generators"]
        row = _row_for(rows, service.generator_display_names(db).get(g.id, g.name))

        # The number is the pool's own answer, recomputed here through the same predicate.
        not_votable = service.vote_pool_predicate(db)
        assert row["votable"] == sum(1 for o in outs if not not_votable(o)) == 3
        # ...and it is NOT the produced total, which is what the page used to show alone.
        assert row["outputs"] == 5
        assert row["votable"] != row["outputs"]


def test_a_generator_with_nothing_hidden_reads_the_same_either_way():
    """Positive control: without a hide the two numbers agree, so a failure above means the
    hide was counted, not that `votable` is simply wrong everywhere."""
    with SessionLocal() as db:
        g, outs = _generator_with_outputs(db, n=4, hide=0)
        rows = service.coverage_summary(db)["generators"]
        row = _row_for(rows, service.generator_display_names(db).get(g.id, g.name))
        assert row["votable"] == row["outputs"] == 4


def test_the_page_names_the_hide_instead_of_denying_one_exists():
    with SessionLocal() as db:
        _generator_with_outputs(db, n=3, hide=1)
        hidden = service.coverage_summary(db)["withheld"]["hidden"]
    assert hidden >= 1

    body = client.get("/coverage").text
    # The claim the data contradicts is gone...
    assert "no deprecation mechanism" not in body
    assert "not removed to flatter the board" not in body
    # ...replaced by the count itself, and by what the site cannot tell the reader.
    assert f"{hidden} output" in body
    assert "hidden" in body and "stores no reason" in body
    # The surviving true claim stays: a cast vote still counts.
    assert "never taken back" in body


def test_the_json_carries_the_same_two_numbers():
    data = client.get("/api/coverage.json").json()
    assert "withheld" in data and "hidden" in data["withheld"]
    for g in data["generators"]:
        assert "votable" in g and g["votable"] <= g["outputs"]
