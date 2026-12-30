"""/coverage publishes how many of a generator's outputs a voter can actually be shown.

The page used to assert "the arena has no deprecation mechanism" and name only reference scans
and untextured outputs as held out, while an administrator hide kept a quarter of the image->3D
corpus out of the pool. These tests hold the published number to the pool's own predicate.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid

import pytest
from fastapi.testclient import TestClient

from app import service
from app.database import SessionLocal
from app.main import app
from app.models import Category, Generator, ModelOutput, Task
from tests.factories import cascade_delete, mark_evaluated

client = TestClient(app)

#: Every row this module writes carries it, so cleanup needs no bookkeeping.
PREFIX = "covwithheld"


@pytest.fixture(autouse=True)
def _only_my_rows():
    """Remove this module's rows after each test.

    Nothing here re-seeds: `seed_all(force=True)` rebuilds the shared corpus and renumbers its
    outputs, which leaves tests/test_cprime_export.py looking for a turntable render under an
    id that now belongs to something else. These fixtures bring their own rows instead.

    These fixtures commit to the suite's shared database, and /coverage is not the only reader
    of it: tests/test_cprime_export.py samples the same outputs and needs a rendered turntable
    for each one it draws, so an output left behind here fails a test three modules away with
    a missing asset. Prefixes, not ids, so a test that raised mid-build still cleans up."""
    yield
    with SessionLocal() as db:
        cascade_delete(db, ModelOutput, ModelOutput.asset_path.like(f"{PREFIX}/%"))
        cascade_delete(db, Task, Task.title.like(f"{PREFIX}-%"))
        cascade_delete(db, Generator, Generator.slug.like(f"{PREFIX}-%"))
        cascade_delete(db, Category, Category.slug.like(f"{PREFIX}-%"))


def _generator_with_outputs(db, n: int, hide: int):
    """One generator with `n` outputs, `hide` of them hidden by an administrator."""
    cat = Category(slug=f"{PREFIX}-{uuid.uuid4().hex[:8]}", name="C")
    db.add(cat)
    db.flush()
    t = Task(category_id=cat.id, title=f"{PREFIX}-{uuid.uuid4().hex[:8]}", prompt="p")
    db.add(t)
    db.flush()
    g = Generator(
        slug=f"{PREFIX}-{uuid.uuid4().hex}", name="g", kind="model", paradigm="image_recon"
    )
    db.add(g)
    db.flush()
    outs = []
    for i in range(n):
        o = ModelOutput(
            task_id=t.id,
            generator_id=g.id,
            asset_path=f"{PREFIX}/{uuid.uuid4().hex}.glb",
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


def test_the_page_lists_each_exclusion_the_pool_applied_with_its_count():
    with SessionLocal() as db:
        _generator_with_outputs(db, n=3, hide=1)
        withheld = service.coverage_summary(db)["withheld"]
        hidden, counts = withheld["hidden"], withheld["counts"]
    assert hidden >= 1 and "hidden" in counts

    body = client.get("/coverage").text
    # The claim the data contradicts is gone...
    assert "no deprecation mechanism" not in body
    assert "not removed to flatter the board" not in body
    # ...replaced by the count itself, and by what is known about the hides.
    assert str(hidden) in body
    assert "an administrator has hidden" in body and "No reason is stored with a hide" in body
    # every reason the pool actually fired is named, not just the hide
    for key, count in counts.items():
        assert service.VOTE_POOL_EXCLUSIONS[key] in body, key
        assert str(count) in body
    # A hide keeps its votes; an output that failed the entry check took its votes with it, so
    # the page may not claim that no vote is ever dropped.
    assert "Hiding an output does not remove its votes" in body
    assert "never taken back" not in body


def test_hides_that_follow_a_photo_change_are_counted_from_the_outputs():
    """The page says how many hidden outputs came from a photo the subject no longer uses. That
    number once sat in the template as "26 of the 33", beside a live count of the same hides."""

    def replaced(db):
        return service.coverage_summary(db)["withheld"]["hidden_replaced_photo"]

    with SessionLocal() as db:
        before = replaced(db)
        _, outs = _generator_with_outputs(db, n=5, hide=3)
        old, same, none, *votable = outs
        old.meta_json = json.dumps({"input_image": "reference/old.jpg"})
        same.meta_json = json.dumps({"input_image": "reference/new.jpg"})
        for o in votable:
            o.meta_json = json.dumps({"input_image": "reference/new.jpg"})
        db.commit()
        assert replaced(db) == before + 1  # `same` kept its photo; `none` never had one
        body = " ".join(client.get("/coverage").text.split())
        assert f"but {before + 1} of them were made from an input photo" in body

        # With no votable output left, nothing shows that the photo was replaced.
        for o in votable:
            o.hidden_at = dt.datetime(2026, 8, 1)
        db.commit()
        assert replaced(db) == before


def test_every_branch_the_pool_can_fire_has_public_wording():
    """The first cut of this page named three exclusions while the predicate had six. A list
    written beside the closure is free to fall behind it, so the page renders the mapping and
    this test holds the mapping to the closure's own branches."""
    import inspect

    src = inspect.getsource(service.vote_pool_exclusion)
    returned = set(re.findall(r'return "([a-z_]+)"', src))
    assert returned, "no branches found — the closure was rewritten, re-read this test"
    assert returned == set(service.VOTE_POOL_EXCLUSIONS), (
        f"branches with no public wording: {sorted(returned - set(service.VOTE_POOL_EXCLUSIONS))}; "
        f"wording for branches that no longer exist: "
        f"{sorted(set(service.VOTE_POOL_EXCLUSIONS) - returned)}"
    )


def test_a_reason_with_no_wording_is_refused_rather_than_published():
    """Positive control for the check above: the summary raises instead of quietly publishing a
    count it cannot name, so the page can never show fewer exclusions than the pool applied."""
    with SessionLocal() as db:
        _generator_with_outputs(db, n=2, hide=1)
        real = service.VOTE_POOL_EXCLUSIONS
        try:
            service.VOTE_POOL_EXCLUSIONS = {k: v for k, v in real.items() if k != "hidden"}
            with pytest.raises(RuntimeError, match="no description"):
                service.coverage_summary(db)
        finally:
            service.VOTE_POOL_EXCLUSIONS = real
        # ...and with the wording back, the same database renders.
        assert service.coverage_summary(db)["withheld"]["hidden"] >= 1


def test_a_generator_with_nothing_votable_is_not_badged_as_in_the_arena():
    """The IN ARENA tick used to come only from the Mode-A exclusion set (reference scans,
    untextured, app-hidden), which a hidden-out or never-admitted generator is not in — so a
    row could show a tick beside `0 of 1`. That set is shared with the board builders and must
    not be widened here, so the badge reads the row's own count instead."""
    with SessionLocal() as db:
        g, _ = _generator_with_outputs(db, n=2, hide=2)
        rows = service.coverage_summary(db)["generators"]
        row = _row_for(rows, service.generator_display_names(db).get(g.id, g.name))
        assert row["votable"] == 0
        assert row["excluded_from_mode_a"] is False  # the old source of the badge
        assert row["in_arena"] is False  # ...the new one tells the truth

        body = client.get("/coverage").text
        assert "none votable" in body

    with SessionLocal() as db:
        g2, _ = _generator_with_outputs(db, n=2, hide=0)  # positive control
        rows = service.coverage_summary(db)["generators"]
        assert _row_for(rows, service.generator_display_names(db).get(g2.id, g2.name))["in_arena"]


def test_the_json_carries_the_same_two_numbers():
    data = client.get("/api/coverage.json").json()
    assert "withheld" in data and "hidden" in data["withheld"]
    assert set(data["withheld"]["counts"]) <= set(data["withheld"]["descriptions"])
    for g in data["generators"]:
        assert "votable" in g and g["votable"] <= g["outputs"]
