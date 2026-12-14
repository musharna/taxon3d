"""Exact values for `service.cached_kingdom_leaderboard_rows`, the kingdom board read from cache.

Its tests read a row count after `/admin/recompute`, so the scope filter (kingdom AND
criterion), the `None` a miss returns (the caller's signal to fit on the fly) as opposed to
`[]`, the skip of a row whose generator is gone, the display-name fallback, every key of a row
and the 1-decimal rounding could change unseen. Each test compares the whole result.
"""

from __future__ import annotations

import pytest

from app import service
from app.models import KingdomRating
from tests._service_db import close_db, crit, fk_off, gen, new_db


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _names(monkeypatch, names):
    seen = []

    def fake(db):
        seen.append(db)
        return dict(names)

    monkeypatch.setattr(service, "generator_display_names", fake)
    return seen


def _kr(db, gid, kingdom, cid, score, lo, hi, n):
    db.add(
        KingdomRating(
            generator_id=gid,
            kingdom=kingdom,
            criterion_id=cid,
            bt_score=score,
            bt_lower=lo,
            bt_upper=hi,
            n_games=n,
        )
    )
    db.flush()


def test_the_whole_cached_board(db, monkeypatch):
    c = crit(db, "overall")
    other = crit(db, "realism")
    g1 = gen(db, "alpha", "Alpha", paradigm="image_recon", kind="model")
    g2 = gen(db, "beta", "BETA", paradigm="text_native", kind="baseline")
    db.commit()
    fk_off(db)
    _kr(db, g1.id, "plants", c.id, 1012.345, 1000.04, 1024.94, 3)
    _kr(db, 999, "plants", c.id, 1.0, 1.0, 1.0, 1)  # generator deleted since the recompute
    _kr(db, g2.id, "plants", c.id, 987.65, 970.06, 1001.0, 1)
    _kr(db, g2.id, "fungi", c.id, 5.0, 5.0, 5.0, 9)
    _kr(db, g2.id, "plants", other.id, 6.0, 6.0, 6.0, 9)
    db.commit()
    seen = _names(monkeypatch, {g1.id: "Alpha label"})

    assert service.cached_kingdom_leaderboard_rows(db, "overall", "plants") == [
        {
            "generator": "Alpha label",
            "kind": "model",
            "paradigm": "image_recon",
            "generator_id": g1.id,
            "slug": "alpha",
            "bt_score": 1012.3,
            "bt_lower": 1000.0,
            "bt_upper": 1024.9,
            "n_games": 3,
        },
        {
            "generator": "BETA",
            "kind": "baseline",
            "paradigm": "text_native",
            "generator_id": g2.id,
            "slug": "beta",
            "bt_score": 987.6,
            "bt_lower": 970.1,
            "bt_upper": 1001.0,
            "n_games": 1,
        },
    ]
    assert seen == [db]


def test_a_miss_is_none_beside_a_hit(db, monkeypatch):
    c = crit(db, "overall")
    g1 = gen(db, "alpha")
    db.commit()
    _kr(db, g1.id, "fungi", c.id, 1.0, 1.0, 1.0, 1)
    db.commit()
    _names(monkeypatch, {})
    assert service.cached_kingdom_leaderboard_rows(db, "overall", "plants") is None
    assert service.cached_kingdom_leaderboard_rows(db, "no-such-criterion", "fungi") is None
    assert [
        r["generator_id"] for r in service.cached_kingdom_leaderboard_rows(db, "overall", "fungi")
    ] == [g1.id]


def test_rows_whose_generators_are_all_gone_are_an_empty_board(db, monkeypatch):
    c = crit(db, "overall")
    db.commit()
    fk_off(db)
    _kr(db, 999, "plants", c.id, 1.0, 1.0, 1.0, 1)
    db.commit()
    _names(monkeypatch, {})
    assert service.cached_kingdom_leaderboard_rows(db, "overall", "plants") == []
