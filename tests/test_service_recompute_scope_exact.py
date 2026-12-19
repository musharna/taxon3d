"""Exact values for `service.recompute_scope`, which caches one scope's Bradley-Terry fit in
`Rating`.

Its tests went through `/admin/recompute` and read a score or two off the shared database, so
what the scope steps and the fit are asked for, the player set (the scope's players plus anyone
in a match, sorted), the fallback to `ranking.BT_BASE` for a player the fit left out, the
`int()` of `n_games`, the untouched Elo of an existing row, the commit flag and the counts
returned could change unseen. The scope steps and the fit are recorders and every Rating row is
compared whole.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import config, ranking, service
from app.models import Rating
from tests._service_boards import stub_scope
from tests._service_db import FakeBT, cat, close_db, crit, gen, new_db, record_bt


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _ratings(db):
    return sorted(
        (
            r.generator_id,
            r.criterion_id,
            r.category_id,
            r.elo,
            r.bt_score,
            r.bt_lower,
            r.bt_upper,
            r.n_games,
        )
        for r in db.execute(select(Rating)).scalars()
    )


def _seed(db):
    c = crit(db, "overall")
    other = crit(db, "realism")
    plants = cat(db, "plants")
    gs = [gen(db, f"g{i}") for i in range(1, 6)]
    db.commit()
    return c, other, plants, gs


def test_every_rating_row_the_call_log_and_the_counts(db, monkeypatch):
    c, other, plants, (g1, g2, g3, g4, g5) = _seed(db)
    # An existing row for g1 in this scope keeps its Elo; one in another scope is untouched.
    db.add(Rating(generator_id=g1.id, criterion_id=c.id, category_id=plants.id, elo=1234.0))
    db.add(Rating(generator_id=g5.id, criterion_id=other.id, category_id=plants.id, bt_score=7.0))
    db.commit()
    monkeypatch.setattr(config, "BT_BOOTSTRAP", 11)
    monkeypatch.setattr(ranking, "BT_BASE", 1500.0)
    log = stub_scope(
        monkeypatch,
        players=[g3.id, g1.id],
        matches=[(g1.id, g2.id), (g2.id, g4.id), (g2.id, g1.id)],
        groups=[9, -2, 9],
        ties=[True, False, True],
    )
    bt = record_bt(
        monkeypatch,
        FakeBT(
            scores={g1.id: 1100.5, g3.id: 990.25},
            lower={g1.id: 1090.25, g2.id: 880.0},
            upper={g1.id: 1110.75, g4.id: 1201.0},
            n_games={g1.id: 2.0, g2.id: 3, g4.id: 1.0},
        ),
    )

    assert service.recompute_scope(db, c, plants.id) == {"matches": 3, "players": 4}

    assert log == [
        ("matches", db, c.id, plants.id, True, False, None),
        ("players", db, plants.id, None),
    ]
    assert bt == [
        (
            [g1.id, g2.id, g3.id, g4.id],
            [(g1.id, g2.id), (g2.id, g4.id), (g2.id, g1.id)],
            {"bootstrap": 11, "groups": [9, -2, 9], "ties": [True, False, True]},
        )
    ]
    db.rollback()  # the default commit=True made the rows durable
    assert _ratings(db) == [
        (g1.id, c.id, plants.id, 1234.0, 1100.5, 1090.25, 1110.75, 2),
        (g2.id, c.id, plants.id, 1000.0, 1500.0, 880.0, 1500.0, 3),
        (g3.id, c.id, plants.id, 1000.0, 990.25, 1500.0, 1500.0, 0),
        (g4.id, c.id, plants.id, 1000.0, 1500.0, 1500.0, 1201.0, 1),
        (g5.id, other.id, plants.id, 1000.0, 7.0, 1000.0, 1000.0, 0),
    ]
    assert [type(r.n_games) for r in db.execute(select(Rating)).scalars()] == [int] * 5


def test_the_global_scope_is_category_none(db, monkeypatch):
    c, other, plants, (g1, *_rest) = _seed(db)
    log = stub_scope(monkeypatch, players=[g1.id], matches=[])
    record_bt(monkeypatch, FakeBT(scores={g1.id: 1001.0}, n_games={g1.id: 0}))
    assert service.recompute_scope(db, c, None) == {"matches": 0, "players": 1}
    assert log == [("matches", db, c.id, None, True, False, None), ("players", db, None, None)]
    assert [
        (r.generator_id, r.category_id, r.bt_score) for r in db.execute(select(Rating)).scalars()
    ] == [(g1.id, None, 1001.0)]


def test_commit_false_leaves_the_transaction_open(db, monkeypatch):
    c, other, plants, (g1, *_rest) = _seed(db)
    stub_scope(monkeypatch, players=[g1.id], matches=[])
    record_bt(monkeypatch, FakeBT(n_games={g1.id: 1}))
    assert service.recompute_scope(db, c, plants.id, commit=False) == {"matches": 0, "players": 1}
    assert len(_ratings(db)) == 1
    db.rollback()
    assert _ratings(db) == []
