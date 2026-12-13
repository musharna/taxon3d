"""Exact values for `service._output_asset_formats`, the one-query {output: asset_format} map.

It was reached only through boards on a shared database, so the early `{}` for no comparisons,
which column is read as the value and the filter to the referenced outputs could change unseen.
These compare the whole map, and count the statements an empty input runs.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
from sqlalchemy import event

from app import service
from tests._service_db import cat, close_db, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _pair(a, b):
    return (NS(), NS(output_a_id=a, output_b_id=b))


def test_maps_each_referenced_output_to_its_format(db):
    t = task(db, cat(db, "plants"))
    g1, g2, g3 = gen(db, "g1"), gen(db, "g2"), gen(db, "g3")
    o1 = out(db, t, g2, asset_format="ply")
    o2 = out(db, t, g3, asset_format="pdb")
    o3 = out(db, t, g1)
    out(db, t, g1, asset_format="nii")  # referenced by no comparison
    assert service._output_asset_formats(db, [_pair(o1.id, o2.id), _pair(o3.id, 999)]) == {
        o1.id: "ply",
        o2.id: "pdb",
        o3.id: "glb",
    }


def test_no_comparisons_is_an_empty_map_with_no_query(db):
    statements = []
    event.listen(db.get_bind(), "before_cursor_execute", lambda *a: statements.append(a[2]))
    assert service._output_asset_formats(db, []) == {}
    assert statements == []
