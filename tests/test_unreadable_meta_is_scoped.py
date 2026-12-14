"""One output whose meta_json does not parse is that output's failure, not every page's.

`sourcing.is_untextured_output` raises on an unreadable meta_json (it used to read it as "not
flagged"). Read inside a pass over every output, that raise 500'd every Mode-A leaderboard and
the arena's vote pool site-wide over a single bad row. In those passes the failure is now
scoped to the row: logged at ERROR naming the output, the output left out (never served to a
voter), and the rest of the page computed as before.
"""

from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from app.database import SessionLocal, init_db
from app.main import app
from app.models import Category, Generator, ModelOutput, Task
from app.routes.vote import _vote_pool_predicate
from tests.factories import overall_criterion

BAD_META = '{"untextured": tru'


def setup_module(_m):
    init_db()


def _bad_output(db) -> ModelOutput:
    r = uuid.uuid4().hex[:10]
    c = Category(slug=f"c-unread-{r}", name="Plants")
    g = Generator(slug=f"g-unread-{r}", name=f"G unread {r}", kind="model")
    db.add_all([c, g])
    db.flush()
    t = Task(category_id=c.id, title=f"t-unread-{r}", prompt="p")
    db.add(t)
    db.flush()
    o = ModelOutput(
        task_id=t.id,
        generator_id=g.id,
        asset_path=f"seed/{r}.glb",
        asset_format="glb",
        source="bio3d-arena",
        meta_json=BAD_META,
    )
    db.add(o)
    db.flush()
    return o


def _logged(caplog, output_id) -> bool:
    return any(
        r.levelname == "ERROR"
        and f"output {output_id}: meta_json is not valid JSON" in r.getMessage()
        for r in caplog.records
    )


def test_the_vote_pool_leaves_an_unreadable_output_out_and_logs_it(caplog):
    with SessionLocal() as db:
        bad = _bad_output(db)
        flat = ModelOutput(
            task_id=bad.task_id,
            generator_id=bad.generator_id,
            asset_path="seed/flat.glb",
            asset_format="glb",
            source="bio3d-arena",
            meta_json='{"untextured": true}',
        )
        db.add(flat)
        db.flush()
        excluded = _vote_pool_predicate(db)
        with caplog.at_level("ERROR", logger="app.sourcing"):
            assert excluded(bad) is True  # fail closed: never served to a voter
        assert _logged(caplog, bad.id)
        # Positive control: a readable flagged output is excluded for the reason it always was.
        assert excluded(flat) is True
        db.rollback()


def test_one_unreadable_output_does_not_take_down_the_leaderboard(caplog):
    with SessionLocal() as db:
        overall_criterion(db)  # the board renders rows only once its criterion exists
        bad = _bad_output(db)
        db.commit()
        bad_id = bad.id
    try:
        client = TestClient(app, raise_server_exceptions=False)
        with caplog.at_level("ERROR", logger="app.sourcing"):
            r = client.get("/leaderboard")
            api = client.get("/api/leaderboard")
        assert r.status_code == 200, r.text[:500]
        assert api.status_code == 200, api.text[:500]
        assert _logged(caplog, bad_id)  # the bad row's failure is still visible
    finally:
        with SessionLocal() as db:
            db.get(ModelOutput, bad_id).meta_json = "{}"
            db.commit()


def test_the_semantic_work_list_leaves_an_unreadable_output_out_and_logs_it(caplog):
    """semantic._is_eligible runs over every output to build the judge's queue and the gate's
    applicable set; one bad row raised out of both."""
    import types

    from app import semantic

    bad = types.SimpleNamespace(id=43, is_gold=False, source="bio3d-arena", meta_json="{")
    with caplog.at_level("ERROR", logger="app.sourcing"):
        assert semantic._is_eligible(bad) is False
    assert _logged(caplog, 43)
    ok = types.SimpleNamespace(id=44, is_gold=False, source="bio3d-arena", meta_json="{}")
    assert semantic._is_eligible(ok) is True  # positive control
