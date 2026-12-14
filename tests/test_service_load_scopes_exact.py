"""Exact values for `service.load_scopes`, the per-output scope map scoring and calibration read.

No test compared its whole result, so the judge-model filter, the parse of `parts_json` (an
unreadable one raises) and the keys of each entry could change unseen. Each test here
compares the whole dict on a private in-memory database.
"""

from __future__ import annotations

import pytest

from app import service
from app.models import ModelScope
from tests._service_db import cat, close_db, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _seed(db):
    t = task(db, cat(db, "plants"))
    g = gen(db, "g")
    o1, o2, o3, o4 = (out(db, t, g) for _ in range(4))
    rows = [
        (o1, "judge-a", True, '["foliage", "fruit"]'),
        (o2, "judge-b", False, "[]"),
        (o3, "judge-a", True, "[]"),
        (o1, "judge-b", True, '["flower"]'),
        (o4, "judge-a", True, ""),
    ]
    for o, jm, plant, parts in rows:
        db.add(ModelScope(output_id=o.id, judge_model=jm, is_plant=plant, parts_json=parts))
    db.commit()
    return o1.id, o2.id, o3.id, o4.id


def test_every_model_when_none_is_named_and_the_later_row_wins(db):
    o1, o2, o3, o4 = _seed(db)
    assert service.load_scopes(db) == {
        o1: {"is_plant": True, "visible_parts": ["flower"]},
        o2: {"is_plant": False, "visible_parts": []},
        o3: {"is_plant": True, "visible_parts": []},
        o4: {"is_plant": True, "visible_parts": []},
    }


def test_only_the_named_judge_model(db):
    o1, o2, o3, o4 = _seed(db)
    assert service.load_scopes(db, judge_model="judge-a") == {
        o1: {"is_plant": True, "visible_parts": ["foliage", "fruit"]},
        o3: {"is_plant": True, "visible_parts": []},
        o4: {"is_plant": True, "visible_parts": []},
    }
    assert service.load_scopes(db, judge_model="judge-b") == {
        o1: {"is_plant": True, "visible_parts": ["flower"]},
        o2: {"is_plant": False, "visible_parts": []},
    }
    assert service.load_scopes(db, judge_model="judge-c") == {}


def test_no_scope_pass_is_empty(db):
    assert service.load_scopes(db) == {}


def test_an_unparseable_parts_json_raises_naming_the_output(db):
    """It used to read as no visible parts, so on a plant every trait that needs a part became
    not assessable and dropped out of that output's score without a word."""
    t = task(db, cat(db, "plants"))
    o = out(db, t, gen(db, "g"))
    db.add(ModelScope(output_id=o.id, judge_model="j", is_plant=True, parts_json='["fruit"'))
    db.commit()
    with pytest.raises(
        ValueError, match=rf"output {o.id}: ModelScope.parts_json .* not valid JSON"
    ):
        service.load_scopes(db)
