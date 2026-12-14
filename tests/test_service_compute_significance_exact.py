"""Exact values for `service.compute_significance`, the /significance page and its API.

Its tests checked the matrix's shape and that probabilities lay in [0, 1], so the scope handed
to the match and player scans, the rated-only player set (and the unrated count beside it), the
bootstrap and groups handed to the fit, the BT_BASE default and rounding of each score, the
`sig_above_next` threshold (read off the unrounded probability), the 0.5 for a pair the fit
left out, the 1.0 diagonal and every key of the payload could change unseen. The scans and the
fit are recorders returning chosen values; the whole payload is compared with a literal.
"""

from __future__ import annotations

import pytest

from app import config, ranking, service
from tests._service_db import close_db, crit, gen, new_db


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(config, "BT_BOOTSTRAP", 17)
    session = new_db()
    yield session
    close_db(session)


def _stubs(monkeypatch, session):
    log = []

    def fake_matches(
        db,
        criterion_id,
        category_id=None,
        include_ties=True,
        verified_only=False,
        *,
        category_ids=None,
    ):
        assert db is session
        log.append(
            ("matches", criterion_id, category_id, include_ties, verified_only, category_ids)
        )
        return [(1, 2), (9, 2), (1, 9)], [7, 8, 7]

    def fake_players(db, category_id=None, *, category_ids=None):
        assert db is session
        log.append(("players", category_id, category_ids))
        return [2, 4, 5]

    def fake_sig(players, matches, **kwargs):
        log.append(("fit", list(players), list(matches), kwargs))
        return ranking.SignificanceResult(
            order=[9, 1, 2],
            scores={9: 1020.06, 1: 1000.04},
            p_better={
                (9, 1): 0.95,
                (1, 9): 0.05,
                (9, 2): 0.97349,
                (2, 9): 0.02651,
                (1, 2): 0.9496,
            },
            p_beats_next={9: 0.95, 1: 0.9496, 2: None},
        )

    monkeypatch.setattr(service, "_matches_for_scope", fake_matches)
    monkeypatch.setattr(service, "_players_for_scope", fake_players)
    monkeypatch.setattr(ranking, "significance_matrix", fake_sig)
    return log


_PAYLOAD = {
    "status": "ok",
    "criterion": "overall",
    "n_matches": 3,
    "labels": ["9", "One", "Two"],
    "ranked": [
        {"generator": "9", "score": 1020.1, "p_beats_next": 0.95, "sig_above_next": True},
        {"generator": "One", "score": 1000.0, "p_beats_next": 0.95, "sig_above_next": False},
        {"generator": "Two", "score": 1000.0, "p_beats_next": None, "sig_above_next": False},
    ],
    "matrix": [[1.0, 0.95, 0.973], [0.05, 1.0, 0.95], [0.027, 0.5, 1.0]],
    "n_unrated": 2,
    "n_total": 5,
}


def _gens(db):
    gen(db, "g1", "One")
    gen(db, "g2", "Two")
    c = crit(db, "overall")
    db.commit()
    return c


def test_the_whole_payload_for_the_rated_players(db, monkeypatch):
    c = _gens(db)
    log = _stubs(monkeypatch, db)
    assert service.compute_significance(db) == _PAYLOAD
    assert log == [
        ("matches", c.id, None, True, False, None),
        ("players", None, None),
        ("fit", [1, 2, 9], [(1, 2), (9, 2), (1, 9)], {"bootstrap": 17, "groups": [7, 8, 7]}),
    ]


def test_every_player_when_not_rated_only_and_the_scope_passed_through(db, monkeypatch):
    c = _gens(db)
    log = _stubs(monkeypatch, db)
    got = service.compute_significance(db, "overall", 3, category_ids={11, 12}, rated_only=False)
    assert got == _PAYLOAD
    assert log == [
        ("matches", c.id, 3, True, False, {11, 12}),
        ("players", 3, {11, 12}),
        ("fit", [1, 2, 4, 5, 9], [(1, 2), (9, 2), (1, 9)], {"bootstrap": 17, "groups": [7, 8, 7]}),
    ]


def test_an_unknown_criterion_is_refused_beside_a_known_one(db, monkeypatch):
    _gens(db)
    log = _stubs(monkeypatch, db)
    assert service.compute_significance(db, "nope") == {"status": "no-such-criterion"}
    assert log == []
    assert service.compute_significance(db, "overall")["status"] == "ok"
