"""Exact values for `service.recompute_kingdom_scope`, which caches a kingdom's fit in
`KingdomRating`.

Its tests read a row count or one score after `/admin/recompute`, so what the scope steps and
the fit are asked for, which rows the delete clears (this kingdom and criterion only), the
`n_games > 0` rule after `int()` (half a game is none), the `ranking.BT_BASE` fallbacks, the
default `commit=False` and the counts returned could change unseen. The scope steps and the fit
are recorders and every KingdomRating row is compared whole.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import config, ranking, service
from app.models import KingdomRating
from tests._service_boards import stub_scope
from tests._service_db import FakeBT, close_db, crit, gen, new_db, record_bt


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _rows(db):
    return sorted(
        (r.kingdom, r.criterion_id, r.generator_id, r.bt_score, r.bt_lower, r.bt_upper, r.n_games)
        for r in db.execute(select(KingdomRating)).scalars()
    )


def _seed(db):
    c = crit(db, "overall")
    other = crit(db, "realism")
    gs = [gen(db, f"g{i}") for i in range(1, 6)]
    db.commit()
    g1 = gs[0]
    for kingdom, cid in (("plants", c.id), ("fungi", c.id), ("plants", other.id)):
        db.add(KingdomRating(generator_id=g1.id, kingdom=kingdom, criterion_id=cid, bt_score=5.0))
    db.commit()
    return c, other, gs


def test_replaces_this_scope_and_returns_the_counts(db, monkeypatch):
    c, other, (g1, g2, g3, g4, g5) = _seed(db)
    monkeypatch.setattr(config, "BT_BOOTSTRAP", 9)
    monkeypatch.setattr(ranking, "BT_BASE", 1500.0)
    log = stub_scope(
        monkeypatch,
        players=[g1.id, g3.id, g2.id, g4.id, g5.id],  # a skipped player between two kept
        matches=[(g1.id, g2.id), (g2.id, g1.id)],
        groups=[1, 1],
        ties=[True, True],
    )
    bt = record_bt(
        monkeypatch,
        FakeBT(
            scores={g1.id: 1100.5},
            lower={g2.id: 880.25},
            upper={g1.id: 1110.75},
            n_games={g1.id: 2.0, g2.id: 1, g3.id: 0, g5.id: 0.5},
        ),
    )

    assert service.recompute_kingdom_scope(db, c, "plants", {4, 5}, commit=True) == {
        "matches": 2,
        "players": 2,
    }
    assert log == [
        ("players", db, None, {4, 5}),
        ("matches", db, c.id, None, True, False, {4, 5}),
    ]
    assert bt == [
        (
            [g1.id, g3.id, g2.id, g4.id, g5.id],
            [(g1.id, g2.id), (g2.id, g1.id)],
            {"bootstrap": 9, "groups": [1, 1], "ties": [True, True]},
        )
    ]
    db.rollback()  # commit=True made it durable
    assert _rows(db) == [
        ("fungi", c.id, g1.id, 5.0, 1000.0, 1000.0, 0),
        ("plants", c.id, g1.id, 1100.5, 1500.0, 1110.75, 2),
        ("plants", c.id, g2.id, 1500.0, 880.25, 1500.0, 1),
        ("plants", other.id, g1.id, 5.0, 1000.0, 1000.0, 0),
    ]


def test_commit_defaults_to_false(db, monkeypatch):
    c, other, (g1, *_rest) = _seed(db)
    stub_scope(monkeypatch, players=[g1.id], matches=[])
    record_bt(monkeypatch, FakeBT(scores={g1.id: 1234.0}, n_games={g1.id: 1}))
    assert service.recompute_kingdom_scope(db, c, "plants", None) == {"matches": 0, "players": 1}
    assert ("plants", c.id, g1.id, 1234.0, 1000.0, 1000.0, 1) in _rows(db)
    db.rollback()
    assert ("plants", c.id, g1.id, 5.0, 1000.0, 1000.0, 0) in _rows(db)
    assert len(_rows(db)) == 3
