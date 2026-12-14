"""Exact values for `service._judge_model_for_scope`, the judge model stamped on a cached rating.

No test read it: the recompute tests used one model throughout, so the criterion and view it
counts, the modal choice (and its tie-break, the first model seen) and the configured default
for a scope with no votes could change unseen.
"""

from __future__ import annotations

import pytest

from app import judge, service
from tests._service_db import cat, close_db, crit, gen, judge_vote, new_db, out, task


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(judge, "JUDGE_MODEL", "default-judge")
    session = new_db()
    yield session
    close_db(session)


def _outputs(db):
    t = task(db, cat(db, "plants"))
    return out(db, t, gen(db, "g1")), out(db, t, gen(db, "g2"))


def test_the_modal_model_of_the_scope_only(db):
    a, b = _outputs(db)
    c, other = crit(db, "overall"), crit(db, "shape")
    for m in ("m1", "m2", "m1", "m2", "m2"):
        judge_vote(db, a, b, c, "a", model=m)
    for _ in range(4):
        judge_vote(db, a, b, other, "a", model="m1")
        judge_vote(db, a, b, c, "a", model="m1", view="single")
    db.commit()
    assert service._judge_model_for_scope(db, c.id, "multi4") == "m2"
    assert service._judge_model_for_scope(db, c.id, "single") == "m1"
    assert service._judge_model_for_scope(db, other.id, "multi4") == "m1"


def test_the_most_votes_wins_not_the_last_name(db):
    a, b = _outputs(db)
    c = crit(db, "overall")
    for m in ("zeta", "alpha", "alpha"):
        judge_vote(db, a, b, c, "a", model=m)
    db.commit()
    assert service._judge_model_for_scope(db, c.id, "multi4") == "alpha"


def test_a_tie_goes_to_the_first_model_seen(db):
    a, b = _outputs(db)
    c = crit(db, "overall")
    for m in ("m2", "m1", "m1", "m2"):
        judge_vote(db, a, b, c, "a", model=m)
    db.commit()
    assert service._judge_model_for_scope(db, c.id, "multi4") == "m2"


def test_a_scope_without_votes_falls_back_to_the_configured_judge(db):
    a, b = _outputs(db)
    c = crit(db, "overall")
    judge_vote(db, a, b, c, "a", model="m1", view="single")
    db.commit()
    assert service._judge_model_for_scope(db, c.id, "multi4") == "default-judge"
    assert service._judge_model_for_scope(db, c.id, "single") == "m1"
