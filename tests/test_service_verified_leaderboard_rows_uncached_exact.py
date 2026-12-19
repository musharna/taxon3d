"""Exact values for `service._verified_leaderboard_rows_uncached`, the verified board's fit.

Its tests went through `/leaderboard?scope=verified` and read a row or two, so what the scope
steps and the fit are asked for (the category a slug resolves to, `verified_only=True`, the
bootstrap count, the ballot groups), the inclusion rule (`n_games > 0`), every key of a row and
each fallback for a generator with no display name or no row could change unseen. The scope
steps, the fit and `finalize_rows` are recorders here; each test compares the whole call log and
the whole board.
"""

from __future__ import annotations

import pytest

from app import config, service
from tests._service_boards import stub_scope
from tests._service_db import FakeBT, cat, close_db, crit, gen, new_db, record_bt


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _finalize_recorder(monkeypatch):
    seen = []

    def fake(rows):
        seen.append([dict(r) for r in rows])
        return [{"finalized": len(rows)}]

    monkeypatch.setattr(service, "finalize_rows", fake)
    return seen


def _seed(db):
    crit(db, "realism")
    c = crit(db, "overall")
    plants = cat(db, "plants")
    g1 = gen(db, "alpha", "Alpha", paradigm="image_recon", kind="model")
    g2 = gen(db, "beta", "BETA", paradigm="text_native", kind="baseline")
    g3 = gen(db, "gamma")
    g4 = gen(db, "delta")
    db.commit()
    return c, plants, g1, g2, g3, g4


def test_the_whole_board_and_every_call(db, monkeypatch):
    c, plants, g1, g2, g3, g4 = _seed(db)
    monkeypatch.setattr(config, "BT_BOOTSTRAP", 17)
    log = stub_scope(
        monkeypatch,
        players=[g1.id, g2.id, g3.id, g4.id, 999],
        matches=[(g1.id, g2.id), (g2.id, 999)],
        groups=[-1, 4],
        ties=[False, False],
        names={g1.id: "Alpha label"},
    )
    bt = record_bt(
        monkeypatch,
        FakeBT(
            scores={g1.id: 1012.345, g2.id: 987.65},
            lower={g1.id: 1000.04, g2.id: 970.06},
            upper={g1.id: 1024.94, g2.id: 1001.0},
            n_games={g1.id: 3.0, g2.id: 1, g3.id: 0, 999: 2.0},
        ),
    )
    seen = _finalize_recorder(monkeypatch)

    result = service._verified_leaderboard_rows_uncached(db, "overall", "plants", category_ids=None)

    assert result == [{"finalized": 3}]
    assert log == [
        ("players", db, plants.id, None),
        ("matches", db, c.id, plants.id, True, True, None),
        ("names", db),
    ]
    assert bt == [
        (
            [g1.id, g2.id, g3.id, g4.id, 999],
            [(g1.id, g2.id), (g2.id, 999)],
            {"bootstrap": 17, "groups": [-1, 4], "ties": [False, False]},
        )
    ]
    assert seen == [
        [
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
            {
                "generator": "999",
                "kind": "model",
                "paradigm": None,
                "generator_id": 999,
                "slug": "999",
                "bt_score": 0.0,
                "bt_lower": 0.0,
                "bt_upper": 0.0,
                "n_games": 2,
            },
        ]
    ]
    assert [type(r["n_games"]) for r in seen[0]] == [int, int, int]


@pytest.mark.parametrize("category", ["all", "no-such-category"])
def test_all_and_an_unknown_category_are_the_global_scope(db, monkeypatch, category):
    c, plants, g1, *_ = _seed(db)
    cat(db, "all")  # "all" is the global scope even beside a category of that slug
    log = stub_scope(monkeypatch, players=[g1.id], matches=[])
    record_bt(monkeypatch, FakeBT(n_games={g1.id: 1}))
    _finalize_recorder(monkeypatch)
    assert service._verified_leaderboard_rows_uncached(
        db, "overall", category, category_ids=None
    ) == [{"finalized": 1}]
    assert log[:2] == [
        ("players", db, None, None),
        ("matches", db, c.id, None, True, True, None),
    ]


def test_a_kingdom_set_is_passed_beside_the_category(db, monkeypatch):
    c, plants, g1, *_ = _seed(db)
    log = stub_scope(monkeypatch, players=[g1.id], matches=[])
    record_bt(monkeypatch, FakeBT(n_games={g1.id: 1}))
    _finalize_recorder(monkeypatch)
    service._verified_leaderboard_rows_uncached(db, "overall", "plants", category_ids={7, 8})
    assert log[:2] == [
        ("players", db, plants.id, {7, 8}),
        ("matches", db, c.id, plants.id, True, True, {7, 8}),
    ]


def test_no_verified_game_is_an_empty_board_beside_one_game(db, monkeypatch):
    c, plants, g1, g2, *_ = _seed(db)
    stub_scope(monkeypatch, players=[g1.id, g2.id], matches=[])
    record_bt(monkeypatch, FakeBT(n_games={g1.id: 0}))
    seen = _finalize_recorder(monkeypatch)
    assert (
        service._verified_leaderboard_rows_uncached(db, "overall", "all", category_ids=None) == []
    )
    assert seen == []
    record_bt(monkeypatch, FakeBT(n_games={g2.id: 1}))
    assert service._verified_leaderboard_rows_uncached(db, "overall", "all", category_ids=None) == [
        {"finalized": 1}
    ]


def test_an_unknown_criterion_is_an_empty_board_and_fits_nothing(db, monkeypatch):
    c, plants, g1, *_ = _seed(db)
    log = stub_scope(monkeypatch, players=[g1.id], matches=[])
    bt = record_bt(monkeypatch, FakeBT(n_games={g1.id: 1}))
    _finalize_recorder(monkeypatch)
    assert service._verified_leaderboard_rows_uncached(db, "nope", "all", category_ids=None) == []
    assert log == [] and bt == []
    assert service._verified_leaderboard_rows_uncached(db, "realism", "all", category_ids=None) == [
        {"finalized": 1}
    ]
