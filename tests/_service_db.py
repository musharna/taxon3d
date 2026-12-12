"""A private in-memory database and row builders for the `app.service` exact-value tests (#195).

The suite's shared database holds rows every other module commits, so a test reading a whole
board, a whole tally or a whole list from it reads whatever ran before; under mutmut, whose
forked workers share that one file, parallel tests write into each other's reads. Every
`tests/test_service_*_exact.py` file builds its rows here instead, so a returned value can be
compared whole with a literal.

Foreign keys are enforced as on the app's engine; `fk_off(db)` turns them off for a test that
must store a dangling row, as a database another tool wrote can hold.
"""

from __future__ import annotations

import datetime as dt
import itertools

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session

from app.models import (
    Base,
    Category,
    Comparison,
    Criterion,
    Generator,
    JudgeVote,
    ModelOutput,
    Task,
    Vote,
    VoterSession,
)

T0 = dt.datetime(2026, 1, 1, 12, 0, 0)

_seq = itertools.count(1)


def new_db() -> Session:
    engine = create_engine("sqlite://")

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    return Session(engine)


def close_db(db: Session) -> None:
    engine = db.get_bind()
    db.close()
    engine.dispose()


def fk_off(db: Session) -> None:
    db.commit()
    db.execute(text("PRAGMA foreign_keys=OFF"))


def cat(db, slug: str, name: str | None = None) -> Category:
    c = Category(slug=slug, name=name or slug.title())
    db.add(c)
    db.flush()
    return c


def task(db, category: Category, title: str | None = None, *, active: bool = True) -> Task:
    t = Task(
        category_id=category.id, title=title or f"task-{next(_seq)}", prompt="p", active=active
    )
    db.add(t)
    db.flush()
    return t


def gen(
    db, slug: str, name: str | None = None, *, paradigm: str | None = "image_recon", kind="model"
) -> Generator:
    g = Generator(slug=slug, name=name or slug.upper(), paradigm=paradigm, kind=kind)
    db.add(g)
    db.flush()
    return g


def out(db, t: Task, g: Generator, **kw) -> ModelOutput:
    kw.setdefault("asset_path", f"o/{next(_seq)}.glb")
    o = ModelOutput(task_id=t.id, generator_id=g.id, **kw)
    db.add(o)
    db.flush()
    return o


def crit(db, slug: str = "overall") -> Criterion:
    c = Criterion(slug=slug, name=slug.title())
    db.add(c)
    db.flush()
    return c


def voter(db, sid: str, **kw) -> VoterSession:
    s = VoterSession(session_id=sid, **kw)
    db.add(s)
    db.flush()
    return s


def vote(
    db,
    a: ModelOutput,
    b: ModelOutput,
    c: Criterion,
    winner: str,
    *,
    session: str = "s1",
    created: dt.datetime | None = None,
    ballot_id: int | None = None,
    is_gold: bool = False,
    task_id: int | None = None,
) -> Vote:
    comp = Comparison(
        task_id=task_id if task_id is not None else a.task_id,
        output_a_id=a.id,
        output_b_id=b.id,
        criterion_id=c.id,
        session_id=session,
        ballot_id=ballot_id,
        is_gold=is_gold,
    )
    db.add(comp)
    db.flush()
    v = Vote(comparison_id=comp.id, winner=winner, session_id=session, created=created or T0)
    db.add(v)
    db.flush()
    return v


def judge_vote(
    db,
    a: ModelOutput,
    b: ModelOutput,
    c: Criterion,
    winner: str,
    *,
    view: str = "multi4",
    model: str = "judge-x",
    task_id: int | None = None,
) -> JudgeVote:
    jv = JudgeVote(
        task_id=task_id if task_id is not None else a.task_id,
        output_a_id=a.id,
        output_b_id=b.id,
        criterion_id=c.id,
        winner=winner,
        view_condition=view,
        judge_model=model,
        swap_group=f"g{next(_seq)}",
    )
    db.add(jv)
    db.flush()
    return jv


class FakeBT:
    """What `ranking.bradley_terry` returns, with chosen numbers."""

    def __init__(self, scores=None, lower=None, upper=None, n_games=None):
        self.scores = scores or {}
        self.lower = lower or {}
        self.upper = upper or {}
        self.n_games = n_games or {}


def record_bt(monkeypatch, result: FakeBT):
    """Replace `ranking.bradley_terry` with a recorder returning `result`; returns the call log."""
    from app import ranking

    calls = []

    def fake(players, matches, **kwargs):
        calls.append((list(players), list(matches), kwargs))
        return result

    monkeypatch.setattr(ranking, "bradley_terry", fake)
    return calls
