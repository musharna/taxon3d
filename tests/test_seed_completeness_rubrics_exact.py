"""`scripts/seed_completeness_rubrics.py`, pinned to exact values.

test_seed_completeness_rubrics.py checks that one covered task is seeded and that a second call
after a commit seeds nothing. These tests cover what it left out:

- A task id given twice, or two calls in one session before the commit. The app's sessions do
  not autoflush (`app.database._session_factory`), so the existence check could not see a row
  added earlier in the same session and wrote a second rubric for the same task.
- An existing rubric whose taxon is not the one in the task title. completeness reads that
  rubric's taxon, so the task is not in scope (or is scored against another inventory), and the
  summary must say so rather than file the task under "existing".
- One id no integer key can hold. SQLite raised OverflowError on it and the whole batch failed;
  it names no task, so it is reported under "missing_task" and the other ids are still seeded.
- main(): a malformed --tasks value is a usage error that exits 2 BEFORE init_db or a session
  touches the database, and the default path seeds every covered task and commits.

A private in-memory database per test, opened with the app's own session options, so the
database holds only what the test made.
"""

from __future__ import annotations

import contextlib

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

import scripts.seed_completeness_rubrics as mod
from app import config
from app.completeness import enumerate_completeness_work
from app.database import _session_factory
from app.models import Base, Category, Generator, ModelOutput, Task, TraitRubric
from scripts.seed_completeness_rubrics import seed_scope_rubrics, taxon_for_task_title

COVERED = "Zea mays"  # has an organ inventory
COVERED_2 = "Pinus sylvestris"
UNCOVERED = "Testus nullus"  # has none


@pytest.fixture
def engine():
    eng = create_engine("sqlite://")
    Base.metadata.create_all(eng)
    try:
        yield eng
    finally:
        eng.dispose()


def _session(engine) -> Session:
    """A session with exactly the options SessionLocal uses (autoflush off, in particular)."""
    return Session(engine, **{k: v for k, v in _session_factory.kw.items() if k != "bind"})


@pytest.fixture
def db(engine):
    s = _session(engine)
    try:
        yield s
    finally:
        s.close()


def _cat(db) -> int:
    cat = db.query(Category).filter_by(slug="c").first()
    if cat is None:
        cat = Category(slug="c", name="C")
        db.add(cat)
        db.flush()
    return cat.id


def _task(db, taxon: str, suffix: str = "single-image → 3D reconstruction") -> int:
    t = Task(category_id=_cat(db), title=f"{taxon} — {suffix}", prompt="p")
    db.add(t)
    db.flush()
    return t.id


def _rubrics(db) -> list[tuple[int, str, str]]:
    return [
        (r.task_id, r.taxon, r.traits_json)
        for r in db.query(TraitRubric).order_by(TraitRubric.id).all()
    ]


def test_the_session_under_test_does_not_autoflush(db):
    # control: the bug below only shows on a session that does not autoflush, as SessionLocal's
    assert db.autoflush is False
    assert _session_factory.kw["autoflush"] is False


# --- duplicate ids / a second call before the commit ------------------------------------------


def test_a_task_id_given_twice_gets_one_rubric(db):
    tid = _task(db, COVERED)
    summary = seed_scope_rubrics(db, [tid, tid])
    db.commit()
    assert _rubrics(db) == [(tid, COVERED, "[]")]
    assert summary == {
        "seeded": [(tid, COVERED)],
        "existing": [],
        "existing_other_taxon": [],
        "skipped_no_inventory": [],
        "missing_task": [],
    }


def test_two_calls_before_the_commit_add_one_rubric(db):
    tid = _task(db, COVERED)
    first = seed_scope_rubrics(db, [tid])
    second = seed_scope_rubrics(db, [tid])
    db.commit()
    assert _rubrics(db) == [(tid, COVERED, "[]")]
    assert first["seeded"] == [(tid, COVERED)]
    assert second["seeded"] == []
    assert second["existing"] == [(tid, COVERED)]


def test_distinct_tasks_are_each_seeded_once_in_first_seen_order(db):
    # positive control for the dedupe: distinct ids are all seeded, repeats do not reorder them
    a = _task(db, COVERED)
    b = _task(db, COVERED_2)
    c = _task(db, COVERED, "botanical plausibility")  # a second task of the same taxon
    summary = seed_scope_rubrics(db, [b, a, b, c, a])
    db.commit()
    assert summary["seeded"] == [(b, COVERED_2), (a, COVERED), (c, COVERED)]
    assert sorted(_rubrics(db)) == sorted(
        [(a, COVERED, "[]"), (b, COVERED_2, "[]"), (c, COVERED, "[]")]
    )


# --- an existing rubric of another taxon ------------------------------------------------------


def test_an_existing_rubric_of_another_taxon_is_reported_and_left_untouched(db):
    tid = _task(db, COVERED)
    # e.g. a Mode-C rubric built for a species the organ inventory does not hold
    db.add(TraitRubric(task_id=tid, taxon=UNCOVERED, traits_json='[{"k": 1}]'))
    db.flush()
    summary = seed_scope_rubrics(db, [tid])
    db.commit()
    assert summary == {
        "seeded": [],
        "existing": [],
        "existing_other_taxon": [(tid, COVERED, UNCOVERED)],
        "skipped_no_inventory": [],
        "missing_task": [],
    }
    assert _rubrics(db) == [(tid, UNCOVERED, '[{"k": 1}]')]  # untouched
    # and that is why it must not read as "existing": completeness cannot reach the task
    gen = Generator(slug="g", name="G", paradigm="image_recon")
    db.add(gen)
    db.flush()
    db.add(ModelOutput(task_id=tid, generator_id=gen.id, asset_path="x.glb"))
    db.flush()
    assert enumerate_completeness_work(db, [tid]) == []


def test_an_existing_rubric_of_another_covered_taxon_is_reported(db):
    tid = _task(db, COVERED)
    db.add(TraitRubric(task_id=tid, taxon=COVERED_2))
    db.flush()
    summary = seed_scope_rubrics(db, [tid])
    assert summary["existing"] == []
    assert summary["existing_other_taxon"] == [(tid, COVERED, COVERED_2)]
    assert summary["seeded"] == []


def test_an_existing_rubric_of_the_title_taxon_is_existing(db):
    # positive control: the ordinary existing case still reads as existing
    tid = _task(db, COVERED)
    db.add(TraitRubric(task_id=tid, taxon=COVERED, traits_json='[{"k": 1}]'))
    db.flush()
    summary = seed_scope_rubrics(db, [tid])
    assert summary["existing"] == [(tid, COVERED)]
    assert summary["existing_other_taxon"] == []
    assert _rubrics(db) == [(tid, COVERED, '[{"k": 1}]')]


# --- an id no integer key can hold ------------------------------------------------------------


@pytest.mark.parametrize("bad", [2**63, -(2**63) - 1, 10**30])
def test_an_id_out_of_integer_range_is_missing_and_the_rest_are_seeded(db, bad):
    before = _task(db, COVERED)
    after = _task(db, COVERED_2)
    summary = seed_scope_rubrics(db, [before, bad, after])
    db.commit()
    assert summary == {
        "seeded": [(before, COVERED), (after, COVERED_2)],
        "existing": [],
        "existing_other_taxon": [],
        "skipped_no_inventory": [],
        "missing_task": [bad],
    }


@pytest.mark.parametrize("edge", [2**63 - 1, -(2**63), 0, -1])
def test_ids_at_the_integer_edges_are_looked_up(db, edge):
    # positive control for the range check: the largest and smallest keys SQLite holds are real
    # keys, so a task stored under one is found and seeded
    t = Task(id=edge, category_id=_cat(db), title=f"{COVERED} — edge", prompt="p")
    db.add(t)
    db.flush()
    summary = seed_scope_rubrics(db, [edge])
    db.commit()
    assert summary["seeded"] == [(edge, COVERED)]
    assert summary["missing_task"] == []


def test_every_skip_reason_in_one_batch(db):
    covered = _task(db, COVERED)
    uncovered = _task(db, UNCOVERED)
    has = _task(db, COVERED_2)
    db.add(TraitRubric(task_id=has, taxon=COVERED_2))
    db.flush()
    summary = seed_scope_rubrics(db, [uncovered, 99_999, has, covered])
    assert summary == {
        "seeded": [(covered, COVERED)],
        "existing": [(has, COVERED_2)],
        "existing_other_taxon": [],
        "skipped_no_inventory": [(uncovered, UNCOVERED)],
        "missing_task": [99_999],
    }


def test_an_empty_list_seeds_nothing(db):
    _task(db, COVERED)
    assert seed_scope_rubrics(db, []) == {
        "seeded": [],
        "existing": [],
        "existing_other_taxon": [],
        "skipped_no_inventory": [],
        "missing_task": [],
    }
    assert _rubrics(db) == []


# --- taxon_for_task_title ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "title,taxon",
    [
        ("Lycoperdon perlatum — single-image → 3D reconstruction", "Lycoperdon perlatum"),
        ("Rosa — single-image → 3D reconstruction", "Rosa"),
        ("Zea mays — botanical plausibility — Some Generator", "Zea mays"),
        ("Zea mays—tight", "Zea mays"),
        ("  Zea mays  — padded", "Zea mays"),
        ("Zea mays", "Zea mays"),  # no dash: the whole title
        ("— leading dash", ""),
        ("", ""),
        ("Zea mays - hyphen, not an em dash", "Zea mays - hyphen, not an em dash"),
    ],
)
def test_taxon_for_task_title(title, taxon):
    assert taxon_for_task_title(title) == taxon


# --- parse_task_ids ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,ids",
    [
        ("3", [3]),
        ("3,1,3", [1, 3]),
        (" 3 , 1 ,", [1, 3]),
        (",", []),
        ("", []),
        ("-1,0", [-1, 0]),
    ],
)
def test_parse_task_ids(value, ids):
    assert mod.parse_task_ids(value) == ids


@pytest.mark.parametrize(
    "value,bad", [("1,x", "x"), ("1.5", "1.5"), ("1;2", "1;2"), (" 2, one ", "one")]
)
def test_parse_task_ids_refuses_a_non_integer(value, bad):
    with pytest.raises(ValueError) as e:
        mod.parse_task_ids(value)
    assert str(e.value) == f"--tasks takes comma-separated integer task ids; {bad!r} is not one"


# --- main() -----------------------------------------------------------------------------------


def _trip(*_a, **_k):
    raise AssertionError("main() touched the database before validating --tasks")


def _run_main(monkeypatch, argv):
    monkeypatch.setattr(config, "DATABASE_URL", "sqlite:////tmp/nowhere.db")
    monkeypatch.setattr("sys.argv", ["seed_completeness_rubrics.py", *argv])
    return mod.main()


@pytest.mark.parametrize("bad", ["1,x", "1.5"])
def test_main_refuses_a_malformed_tasks_value_before_touching_the_db(monkeypatch, capsys, bad):
    monkeypatch.setattr(mod, "init_db", _trip)
    monkeypatch.setattr(mod, "SessionLocal", _trip)
    with pytest.raises(SystemExit) as e:
        _run_main(monkeypatch, ["--apply", "--tasks", bad])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "--tasks takes comma-separated integer task ids" in err


def _wire(monkeypatch, engine):
    """Point main() at the test engine; record init_db calls and commits."""
    calls = {"init_db": 0, "commits": 0}

    def init_db():
        calls["init_db"] += 1

    @contextlib.contextmanager
    def session_local():
        s = _session(engine)
        real_commit = s.commit

        def commit():
            calls["commits"] += 1
            real_commit()

        s.commit = commit
        try:
            yield s
        finally:
            s.close()

    monkeypatch.setattr(mod, "init_db", init_db)
    monkeypatch.setattr(mod, "SessionLocal", session_local)
    return calls


def test_main_seeds_the_listed_tasks(monkeypatch, capsys, engine):
    with _session(engine) as s:
        a = _task(s, COVERED)
        b = _task(s, UNCOVERED)
        _task(s, COVERED_2)  # covered, but not listed: must not be seeded
        s.commit()
    calls = _wire(monkeypatch, engine)
    assert _run_main(monkeypatch, ["--apply", "--tasks", f"{b}, {a},{a},99999"]) == 0
    assert calls == {"init_db": 1, "commits": 1}
    out = capsys.readouterr().out
    assert out.splitlines()[-1] == str(
        {
            "seeded": [(a, COVERED)],
            "existing": [],
            "existing_other_taxon": [],
            "skipped_no_inventory": [(b, UNCOVERED)],
            "missing_task": [99999],
        }
    )
    with _session(engine) as s:
        assert _rubrics(s) == [(a, COVERED, "[]")]


def test_main_default_seeds_every_covered_task(monkeypatch, capsys, engine):
    with _session(engine) as s:
        a = _task(s, COVERED)
        _task(s, UNCOVERED)
        c = _task(s, COVERED_2)
        s.commit()
    calls = _wire(monkeypatch, engine)
    assert _run_main(monkeypatch, ["--apply"]) == 0
    assert calls == {"init_db": 1, "commits": 1}
    out = capsys.readouterr().out.splitlines()[-1]
    assert out == str(
        {
            "seeded": [(a, COVERED), (c, COVERED_2)],
            "existing": [],
            "existing_other_taxon": [],
            "skipped_no_inventory": [],
            "missing_task": [],
        }
    )
    with _session(engine) as s:
        assert sorted(_rubrics(s)) == sorted([(a, COVERED, "[]"), (c, COVERED_2, "[]")])


def test_main_an_empty_tasks_value_keeps_meaning_every_covered_task(monkeypatch, capsys, engine):
    # unchanged behaviour (see the PR's owner-decision note): --tasks "" is the default
    with _session(engine) as s:
        a = _task(s, COVERED)
        s.commit()
    _wire(monkeypatch, engine)
    assert _run_main(monkeypatch, ["--apply", "--tasks", ""]) == 0
    assert "'seeded': [(%d, 'Zea mays')]" % a in capsys.readouterr().out


def test_main_a_tasks_value_of_only_commas_seeds_nothing(monkeypatch, capsys, engine):
    with _session(engine) as s:
        _task(s, COVERED)
        s.commit()
    _wire(monkeypatch, engine)
    assert _run_main(monkeypatch, ["--apply", "--tasks", ","]) == 0
    assert "'seeded': []" in capsys.readouterr().out
    with _session(engine) as s:
        assert _rubrics(s) == []


def test_main_dry_run_exits_2_before_any_session(monkeypatch):
    monkeypatch.setattr(mod, "init_db", _trip)
    monkeypatch.setattr(mod, "SessionLocal", _trip)
    with pytest.raises(SystemExit) as e:
        _run_main(monkeypatch, ["--tasks", "1"])
    assert e.value.code == 2
