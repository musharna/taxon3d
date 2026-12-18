"""Regression tests for scripts/score_structure_batch.py, each seen failing on the unfixed module.

Every test runs on a private file-backed SQLite database (WAL + foreign keys, as the app's own
engine sets them), so a second connection can contend for the write lock exactly as a concurrent
arena request does, and nothing another test module committed is in the tally. No scorer is
live: each test injects a fake `/score_structure` callable.
"""

from __future__ import annotations

import json
import sqlite3

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session

from app import config, structure_service
from app.models import Base, Category, Generator, ModelOutput, OrganMetric, Task

import scripts.score_structure_batch as ssb


def _card(_record):
    return {"species": "zea_mays", "botanical_fidelity": 0.5, "n_attributes": 0, "attributes": {}}


@pytest.fixture
def dbfile(tmp_path):
    path = tmp_path / "ssb.db"
    engine = create_engine(f"sqlite:///{path}", connect_args={"timeout": 30})

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA journal_mode=WAL")
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    yield path, engine
    engine.dispose()


def _outputs(db, specs):
    """specs: list of (source, meta_json). Returns the created outputs' ids in order."""
    cat = Category(slug="ssb-r", name="Plants")
    db.add(cat)
    db.flush()
    task = Task(category_id=cat.id, title="ssb-r", prompt="p")
    gen = Generator(slug="ssb-r", name="R")
    db.add_all([task, gen])
    db.flush()
    outs = []
    for i, (source, meta) in enumerate(specs):
        o = ModelOutput(
            task_id=task.id,
            generator_id=gen.id,
            asset_path=f"ssb-r/{i}.glb",
            asset_format="glb",
            source=source,
            meta_json=meta,
        )
        db.add(o)
        db.flush()
        outs.append(o.id)
    db.commit()
    return outs


MAIZE = ("procedural:agrigen", json.dumps({"variant": "maize"}))
CORRUPT = ("procedural:agrigen", "{not json")


def _rows(engine):
    with Session(engine) as fresh:
        return {m.output_id: m.status for m in fresh.execute(select(OrganMetric)).scalars().all()}


def test_an_interrupted_run_keeps_the_outputs_it_already_scored(dbfile):
    """--only-missing is documented as resumable; with one commit at the end, a Ctrl-C (or a
    killed process) after N outputs had stored none of them, so the resume redid all N."""
    _path, engine = dbfile
    with Session(engine) as db:
        o1, o2, _o3 = _outputs(db, [MAIZE, MAIZE, MAIZE])
        calls = []

        def scorer(record):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return _card(record)

        with pytest.raises(KeyboardInterrupt):
            ssb.run_batch(db, scorer=scorer)
    assert _rows(engine) == {o1: "scored"}


def test_the_write_lock_is_not_held_across_a_scorer_call(dbfile):
    """The service runs the scorer round-trip with no write lock held so a concurrent arena
    write never waits on it. The batch flushed output 1's row and then kept that transaction
    open through every later scorer call, so any other writer got 'database is locked'."""
    path, engine = dbfile
    seen = []
    with Session(engine) as db:
        _outputs(db, [MAIZE, MAIZE])

        def scorer(record):
            other = sqlite3.connect(path, timeout=0.2)
            try:
                other.execute("UPDATE generator SET name = name")
                other.commit()
                seen.append("ok")
            except sqlite3.OperationalError as e:
                seen.append(str(e))
            finally:
                other.close()
            return _card(record)

        ssb.run_batch(db, scorer=scorer)
    assert seen == ["ok", "ok"]


def test_max_caps_scorer_calls_not_unresolvable_records(dbfile):
    """--max is 'cap scorer calls this run'. An output whose organ record cannot be resolved
    (a corrupt meta_json) is stored as an error WITHOUT a scorer call, but used to spend the
    budget: two corrupt outputs ahead of a good one made `--max 1` call the scorer zero times."""
    _path, engine = dbfile
    with Session(engine) as db:
        bad1, bad2, good = _outputs(db, [CORRUPT, CORRUPT, MAIZE])
        calls = []
        res = ssb.run_batch(db, scorer=lambda r: calls.append(1) or _card(r), max_calls=1)
    assert len(calls) == 1
    assert res["errors"] == 2 and res["scored"] == 1
    assert _rows(engine) == {bad1: "error", bad2: "error", good: "scored"}


def test_max_still_stops_at_the_cap(dbfile):
    """Positive control for the cap: three scoreable outputs, --max 2 → two scorer calls."""
    _path, engine = dbfile
    with Session(engine) as db:
        o1, o2, _o3 = _outputs(db, [MAIZE, MAIZE, MAIZE])
        calls = []
        res = ssb.run_batch(db, scorer=lambda r: calls.append(1) or _card(r), max_calls=2)
    assert len(calls) == 2 and res["scored"] == 2
    assert _rows(engine) == {o1: "scored", o2: "scored"}


def test_an_output_that_fails_to_store_does_not_abort_the_batch(dbfile):
    """One output's write failing (here: the output was deleted while its scorer call was in
    flight, so the OrganMetric insert breaks the foreign key) raised out of run_batch and the
    outputs after it were never scored. It is now that output's error, and the run goes on."""
    path, engine = dbfile
    with Session(engine) as db:
        o1, o2, o3 = _outputs(db, [MAIZE, MAIZE, MAIZE])
        calls = []

        def scorer(record):
            calls.append(1)
            if len(calls) == 1:
                other = sqlite3.connect(path, timeout=5)
                other.execute("DELETE FROM model_output WHERE id = ?", (o1,))
                other.commit()
                other.close()
            return _card(record)

        res = ssb.run_batch(db, scorer=scorer)
    assert len(calls) == 3
    assert res["errors"] == 1 and res["scored"] == 2
    assert _rows(engine) == {o2: "scored", o3: "scored"}


def test_disabled_scoring_refuses_before_overwriting_any_row(dbfile, monkeypatch):
    """With an empty BIO3D_RECON_SCORER_URL the live scorer raises ScoringDisabled for every
    output, and the batch stored that as an 'error' row over every existing score: one run on
    a public-config shell turned the whole organ-fidelity column into errors."""
    _path, engine = dbfile
    with Session(engine) as db:
        (o1,) = _outputs(db, [MAIZE])
        db.add(OrganMetric(output_id=o1, status="scored", botanical_fidelity=0.9))
        db.commit()
        monkeypatch.setattr(config, "SCORING_ENABLED", False)
        with pytest.raises(structure_service.ScoringDisabled):
            ssb.run_batch(db)
    assert _rows(engine) == {o1: "scored"}


def test_an_injected_scorer_still_runs_when_live_scoring_is_disabled(dbfile, monkeypatch):
    """Positive control: the refusal is about the DEFAULT live scorer only."""
    _path, engine = dbfile
    monkeypatch.setattr(config, "SCORING_ENABLED", False)
    with Session(engine) as db:
        (o1,) = _outputs(db, [MAIZE])
        res = ssb.run_batch(db, scorer=_card)
    assert res["scored"] == 1 and _rows(engine) == {o1: "scored"}


def _trip(*_a, **_k):
    raise AssertionError("main() opened a database session")


def test_main_refuses_when_scoring_is_disabled(monkeypatch, capsys):
    monkeypatch.setattr(config, "SCORING_ENABLED", False)
    monkeypatch.setattr(config, "DATABASE_URL", "sqlite:////tmp/nowhere.db")
    monkeypatch.setattr(ssb, "SessionLocal", _trip)
    monkeypatch.setattr("sys.argv", ["score_structure_batch", "--apply"])
    assert ssb.main() == 2
    assert "BIO3D_RECON_SCORER_URL" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["-1", "-100"])
def test_main_rejects_a_negative_max(bad, monkeypatch):
    """`--max -1` was accepted and silently scored nothing (the cap check is `>=`)."""
    monkeypatch.setattr(config, "DATABASE_URL", "sqlite:////tmp/nowhere.db")
    monkeypatch.setattr(ssb, "SessionLocal", _trip)
    monkeypatch.setattr("sys.argv", ["score_structure_batch", "--apply", "--max", bad])
    with pytest.raises(SystemExit) as e:
        ssb.main()
    assert e.value.code == 2


def test_main_runs_the_batch_and_prints_the_tally(dbfile, monkeypatch, capsys):
    """Positive control for main(): --apply --only-missing --max 0 reaches run_batch with
    those arguments, prints its tally and exits 0."""
    _path, engine = dbfile
    seen = {}

    def fake_run_batch(db, **kw):
        seen.update(kw)
        return {"scored": 0}

    monkeypatch.setattr(config, "SCORING_ENABLED", True)
    monkeypatch.setattr(config, "DATABASE_URL", "sqlite:////tmp/nowhere.db")
    monkeypatch.setattr(ssb, "SessionLocal", lambda: Session(engine))
    monkeypatch.setattr(ssb, "run_batch", fake_run_batch)
    monkeypatch.setattr(
        "sys.argv", ["score_structure_batch", "--apply", "--only-missing", "--max", "0"]
    )
    assert ssb.main() == 0
    assert seen == {"only_missing": True, "max_calls": 0}
    assert "{'scored': 0}" in capsys.readouterr().out


def test_the_live_scorer_is_the_default_when_scoring_is_enabled(dbfile, monkeypatch):
    """No scorer injected + scoring enabled → structure_service's live scorer is called (here
    replaced by a fake; nothing reaches the network)."""
    _path, engine = dbfile
    monkeypatch.setattr(config, "SCORING_ENABLED", True)
    calls = []
    monkeypatch.setattr(
        structure_service, "_default_scorer", lambda r: calls.append(r["species"]) or _card(r)
    )
    with Session(engine) as db:
        (o1,) = _outputs(db, [MAIZE])
        res = ssb.run_batch(db)
    assert calls == ["zea_mays"] and res["scored"] == 1
    assert _rows(engine) == {o1: "scored"}


def test_an_output_deleted_before_its_turn_is_skipped(dbfile):
    """An output deleted after the run listed the ids, before its turn, has nothing to score."""
    path, engine = dbfile
    with Session(engine) as db:
        o1, o2, o3 = _outputs(db, [MAIZE, MAIZE, MAIZE])
        calls = []

        def scorer(record):
            calls.append(1)
            if len(calls) == 1:
                other = sqlite3.connect(path, timeout=5)
                other.execute("DELETE FROM model_output WHERE id = ?", (o2,))
                other.commit()
                other.close()
            return _card(record)

        res = ssb.run_batch(db, scorer=scorer)
    assert len(calls) == 2
    assert res == {"scored": 2, "no_reference": 0, "errors": 0, "skipped": 1, "skipped_existing": 0}
    assert _rows(engine) == {o1: "scored", o3: "scored"}
