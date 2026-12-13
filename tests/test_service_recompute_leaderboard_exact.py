"""Exact values for `service.recompute_leaderboard`, the single-criterion global recompute.

Its tests read `status` from the shared database's run, so the default criterion, the global
scope (`category_id=None`) it asks for and the whole dict it returns could change unseen.
`recompute_scope` is a recorder here.
"""

from __future__ import annotations

import pytest

from app import service
from tests._service_db import close_db, crit, new_db


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _scope_recorder(monkeypatch):
    calls = []

    def fake(db, criterion, category_id, commit=True):
        calls.append((db, criterion.slug, category_id, commit))
        return {"matches": 7, "players": 3}

    monkeypatch.setattr(service, "recompute_scope", fake)
    return calls


def test_defaults_to_overall_and_returns_the_scope_counts(db, monkeypatch):
    crit(db, "realism")
    crit(db, "overall")
    db.commit()
    calls = _scope_recorder(monkeypatch)
    assert service.recompute_leaderboard(db) == {"status": "ok", "matches": 7, "players": 3}
    assert calls == [(db, "overall", None, True)]


def test_an_unknown_criterion_is_reported_beside_a_known_one(db, monkeypatch):
    crit(db, "realism")
    db.commit()
    calls = _scope_recorder(monkeypatch)
    assert service.recompute_leaderboard(db, "nope") == {"status": "no-such-criterion"}
    assert calls == []
    assert service.recompute_leaderboard(db, "realism") == {
        "status": "ok",
        "matches": 7,
        "players": 3,
    }
    assert calls == [(db, "realism", None, True)]
