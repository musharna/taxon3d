"""Exact values for `service._players_for_scope`, the generators a scope's board lists.

Reached only through boards on a shared database, its gold filter, category and category-set
scopes (the set winning, an empty set meaning none), the Mode-A exclusion and the sorted,
de-duplicated order could change unseen. Each test compares the whole list.
"""

from __future__ import annotations

import pytest

from app import service
from tests._service_db import cat, close_db, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_scopes_gold_and_exclusion(db, monkeypatch):
    k1, k2, k3 = cat(db, "plants"), cat(db, "fungi"), cat(db, "animals")
    t1, t2, t3 = task(db, k1), task(db, k2), task(db, k3)
    g = [gen(db, f"g{i}") for i in range(6)]
    out(db, t1, g[3])
    out(db, t1, g[3])
    out(db, t1, g[1])
    out(db, t2, g[2])
    out(db, t3, g[0])
    out(db, t3, g[4], is_gold=True)
    out(db, t2, g[5])
    seen = []
    monkeypatch.setattr(
        service, "mode_a_excluded_generator_ids", lambda d: seen.append(d) or {g[5].id}
    )
    ids = [x.id for x in g]
    assert service._players_for_scope(db) == [ids[0], ids[1], ids[2], ids[3]]
    assert service._players_for_scope(db, k1.id) == [ids[1], ids[3]]
    assert service._players_for_scope(db, category_id=k2.id) == [ids[2]]
    assert service._players_for_scope(db, category_ids={k2.id, k3.id}) == [ids[0], ids[2]]
    assert service._players_for_scope(db, k1.id, category_ids={k3.id}) == [ids[0]]
    assert service._players_for_scope(db, k1.id, category_ids=set()) == []
    assert seen == [db] * 6
