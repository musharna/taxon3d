"""Exact values for `service.kingdom_leaderboard_rows`, the on-the-fly board for a kingdom.

Its tests rendered a kingdom page and read a row, so what the scope steps and the fit are asked
for (the kingdom's category set, no category id, the bootstrap count, the ballot groups), the
`n_games > 0` rule, every key of a row, each fallback for a generator with no display name or no
row, and the `n_games` count taken from the fit could change unseen. The scope steps and the fit are
recorders; each test compares the whole call log and the whole board.
"""

from __future__ import annotations

import pytest

from app import config, service
from tests._service_boards import stub_scope
from tests._service_db import FakeBT, close_db, crit, gen, new_db, record_bt


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def test_the_whole_board_and_every_call(db, monkeypatch):
    crit(db, "realism")
    c = crit(db, "overall")
    g1 = gen(db, "alpha", "Alpha", paradigm="image_recon", kind="model")
    g2 = gen(db, "beta", "BETA", paradigm="text_native", kind="baseline")
    g3 = gen(db, "gamma")
    g4 = gen(db, "delta")
    db.commit()
    monkeypatch.setattr(config, "BT_BOOTSTRAP", 13)
    log = stub_scope(
        monkeypatch,
        players=[g1.id, g2.id, g3.id, g4.id, 999],
        matches=[(g1.id, g2.id)],
        groups=[5],
        ties=[False],
        names={g1.id: "Alpha label"},
    )
    bt = record_bt(
        monkeypatch,
        FakeBT(
            scores={g1.id: 1012.345, g2.id: 987.65},
            lower={g1.id: 1000.04, g2.id: 970.06},
            upper={g1.id: 1024.94, g2.id: 1001.0},
            n_games={g1.id: 3.0, g2.id: 1, g3.id: 0, 999: 2.5},
        ),
    )

    rows = service.kingdom_leaderboard_rows(db, "overall", {3, 4})

    assert log == [
        ("players", db, None, {3, 4}),
        ("matches", db, c.id, None, True, False, {3, 4}),
        ("names", db),
    ]
    assert bt == [
        (
            [g1.id, g2.id, g3.id, g4.id, 999],
            [(g1.id, g2.id)],
            {"bootstrap": 13, "groups": [5], "ties": [False]},
        )
    ]
    assert rows == [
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
            "n_games": 2,  # a count, truncated as recompute_kingdom_scope caches it
        },
    ]


def test_an_unknown_criterion_is_an_empty_board_and_fits_nothing(db, monkeypatch):
    crit(db, "overall")
    g1 = gen(db, "alpha")
    db.commit()
    log = stub_scope(monkeypatch, players=[g1.id], matches=[])
    bt = record_bt(monkeypatch, FakeBT(n_games={g1.id: 1}))
    assert service.kingdom_leaderboard_rows(db, "nope", None) == []
    assert log == [] and bt == []
    assert [r["generator_id"] for r in service.kingdom_leaderboard_rows(db, "overall", None)] == [
        g1.id
    ]


def test_no_game_is_an_empty_board(db, monkeypatch):
    crit(db, "overall")
    g1 = gen(db, "alpha")
    db.commit()
    stub_scope(monkeypatch, players=[g1.id], matches=[])
    record_bt(monkeypatch, FakeBT(n_games={g1.id: 0}))
    assert service.kingdom_leaderboard_rows(db, "overall", set()) == []
