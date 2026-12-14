"""Exact values for `service.head_to_head_record`, the per-opponent table on a model's page.

Its tests read a game count or two off a shared database, so the tie convention (one game, half
a win), which side of a row is the generator, the self-match skip, `win_pct`, each of the three
sort keys and the criterion and kingdom forwarded to `_scope_rows` could change unseen. Here
`_scope_rows` is a recorder returning rows chosen so that every sort key decides an order, and
the whole table is compared.
"""

from __future__ import annotations

import pytest

from app import service
from tests._service_db import close_db, crit, new_db

ME = 1
ROWS = [
    (1, 1, "a", 0),  # self, first: skipping it must not end the tally
    (1, 2, "a", 0),  # win vs 2
    (2, 1, "b", 0),  # win vs 2
    (2, 1, "a", 0),  # loss vs 2
    (1, 2, "tie", 0),  # tie vs 2
    (3, 1, "a", 0),  # loss vs 3
    (3, 1, "b", 0),  # win vs 3 (b won, and 1 is b)
    (3, 1, "a", 0),  # second loss vs 3
    (1, 3, "tie", 0),  # tie vs 3
    (4, 1, "tie", 0),  # tie vs 4: one game at 0.5
    (1, 6, "a", 0),  # win vs 6
    (5, 1, "b", 0),  # win vs 5
    (2, 3, "a", 0),  # not ME
    (1, 1, "a", 0),  # self
    (1, 1, "tie", 0),  # self tie
    (1, 7, "bad", 0),  # not a decided comparison
]


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _record(monkeypatch, rows=ROWS):
    calls = []

    def fake(db, criterion_id, category_id=None, **kw):
        calls.append((db, criterion_id, category_id, kw))
        return list(rows)

    monkeypatch.setattr(service, "_scope_rows", fake)
    return calls


def _row(opp, wins, losses, ties, pct):
    return {
        "opponent_id": opp,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "games": wins + losses + ties,
        "win_pct": pct,
    }


def test_the_whole_table_in_order(db, monkeypatch):
    crit(db, "overall")
    c = crit(db, "shape")
    calls = _record(monkeypatch)
    assert service.head_to_head_record(db, ME, "shape", category_ids={9, 8}) == [
        _row(2, 2, 1, 1, 0.625),
        _row(3, 1, 2, 1, 0.375),
        _row(5, 1, 0, 0, 1.0),
        _row(6, 1, 0, 0, 1.0),
        _row(4, 0, 0, 1, 0.5),
    ]
    assert calls == [(db, c.id, None, {"category_ids": {8, 9}})]


def test_the_default_criterion_is_overall(db, monkeypatch):
    c = crit(db, "overall")
    crit(db, "shape")
    calls = _record(monkeypatch, rows=[(1, 2, "a", 0)])
    assert service.head_to_head_record(db, ME) == [_row(2, 1, 0, 0, 1.0)]
    assert calls == [(db, c.id, None, {"category_ids": None})]


def test_an_unknown_criterion_is_an_empty_table_beside_a_known_one(db, monkeypatch):
    crit(db, "overall")
    calls = _record(monkeypatch, rows=[(2, 1, "a", 0)])
    assert service.head_to_head_record(db, ME, "no-such") == []
    assert calls == []
    assert service.head_to_head_record(db, ME, "overall") == [_row(2, 0, 1, 0, 0.0)]


def test_a_generator_with_no_games(db, monkeypatch):
    crit(db, "overall")
    _record(monkeypatch, rows=[(2, 3, "a", 0), (1, 1, "a", 0)])
    assert service.head_to_head_record(db, ME) == []
