"""Recorders for the steps the `app.service` leaderboard builders call (#195).

Each one replaces a step with a stand-in that logs its arguments and returns a chosen value, so
a test can compare the whole call log and the whole board with literals. The steps themselves
are pinned in their own `tests/test_service_*_exact.py` files.
"""

from __future__ import annotations

from app import service


def stub_scope(monkeypatch, *, players, matches, groups=None, ties=None, names=None):
    log = []

    def fake_players(db, category_id=None, *, category_ids=None):
        log.append(("players", db, category_id, category_ids))
        return list(players)

    def fake_matches(
        db,
        criterion_id,
        category_id=None,
        include_ties=True,
        verified_only=False,
        *,
        category_ids=None,
    ):
        log.append(
            ("matches", db, criterion_id, category_id, include_ties, verified_only, category_ids)
        )
        return list(matches), list(groups if groups is not None else [])

    def fake_bt_matches(*args, **kwargs):
        # The board builders take the tie flags (`_bt_matches_for_scope`); same log entry.
        m, g = fake_matches(*args, **kwargs)
        return m, g, list(ties if ties is not None else [])

    def fake_names(db):
        log.append(("names", db))
        return dict(names or {})

    monkeypatch.setattr(service, "_players_for_scope", fake_players)
    monkeypatch.setattr(service, "_matches_for_scope", fake_matches)
    monkeypatch.setattr(service, "_bt_matches_for_scope", fake_bt_matches)
    monkeypatch.setattr(service, "generator_display_names", fake_names)
    return log
