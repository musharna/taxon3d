"""Property tests for scripts/commission_arena.py's invariants (derandomized, as in
tests/test_property_fuzz.py).

- parse_roster gives distinct, stripped, non-empty ids in first-named order, and is a fixpoint.
- the count arguments accept exactly the ints at or above their floor.
- taxon_tasks_for keeps exactly the tasks whose taxon contains the crop, in order.
- plan() counts each open, in-scope cell once, however the roster repeats a model.
- plan()'s calls_needed is the number of cells run_batch actually attempts: "what the run will
  cost" is checked against the run, on a private in-memory database per example.
"""

from __future__ import annotations

import argparse
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import commission
from app.models import Base, Category, CommissionAttempt, Task, TraitRubric
from app.organ_inventory import ORGAN_INVENTORY
from app.rosters import PROCEDURAL_ROSTER
from scripts import commission_arena


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )


FAST = _settings(300)
SLOW = _settings(40)

# Model ids as a user types them: any text without the separator, padded with spaces sometimes.
model_name = st.text(
    alphabet=st.characters(blacklist_characters=",", blacklist_categories=("Cs",)), max_size=12
)
MODELS = ["m1", "m2", "m3", "vendor/m-4"]
TAXA = list(ORGAN_INVENTORY)


# ---------------------------------------------------------------------------------------------
# parse_roster
# ---------------------------------------------------------------------------------------------


@FAST
@given(st.lists(model_name, max_size=10))
def test_parse_roster_is_the_distinct_stripped_names_in_first_named_order(names):
    text = ",".join(names)
    got = commission_arena.parse_roster(text)
    if not text:
        assert got == list(dict.fromkeys(PROCEDURAL_ROSTER))
        return
    expected = []
    for n in names:
        s = n.strip()
        if s and s not in expected:
            expected.append(s)
    assert got == expected
    assert len(set(got)) == len(got)
    assert all(m and m == m.strip() and "," not in m for m in got)
    # a fixpoint: feeding the parsed roster back gives the same roster (unless it is empty, which
    # is the "use the default" spelling)
    if got:
        assert commission_arena.parse_roster(",".join(got)) == got


def test_parse_roster_defaults():
    assert commission_arena.parse_roster(None) == list(PROCEDURAL_ROSTER)
    assert commission_arena.parse_roster("") == list(PROCEDURAL_ROSTER)
    assert commission_arena.parse_roster(" , ,") == []
    assert commission_arena.parse_roster(" a ,b,a,,b ") == ["a", "b"]


# ---------------------------------------------------------------------------------------------
# the count argument types
# ---------------------------------------------------------------------------------------------


@FAST
@given(minimum=st.integers(-3, 3), n=st.integers(-(10**12), 10**12))
def test_count_accepts_exactly_the_ints_at_or_above_its_floor(minimum, n):
    parse = commission_arena._count(minimum, "big enough")
    if n >= minimum:
        assert parse(str(n)) == n
    else:
        with pytest.raises(argparse.ArgumentTypeError, match=f"must be big enough, got {n}"):
            parse(str(n))


@pytest.mark.parametrize("bad", ["", "1.5", "ten", "0x10", "1e3"])
def test_count_refuses_text_that_is_not_an_int(bad):
    with pytest.raises(ValueError):
        commission_arena._count(0, "x")(bad)


@pytest.mark.parametrize(
    "argv, field, value",
    [
        (["--timeout", "1"], "timeout", 1),
        (["--max", "0"], "max", 0),
        (["--max-repairs", "0"], "max_repairs", 0),
        (["--max-repairs", " 3 "], "max_repairs", 3),
    ],
)
def test_count_flags_accept_their_floor(argv, field, value, monkeypatch):
    """The parser takes each flag's floor; main() is stopped right after parsing."""
    seen = {}

    def stop(self, args=None, namespace=None):
        ns = real(self, args, namespace)
        seen.update(vars(ns))
        raise SystemExit(0)

    real = argparse.ArgumentParser.parse_args
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop)
    with pytest.raises(SystemExit):
        commission_arena.main(argv)
    assert seen[field] == value


def test_the_type_error_names_the_flag_and_the_value(capsys):
    with pytest.raises(SystemExit) as exc:
        commission_arena.main(["--timeout", "abc"])
    assert exc.value.code == 2
    assert "argument --timeout: invalid int value: 'abc'" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------
# taxon_tasks_for
# ---------------------------------------------------------------------------------------------


@FAST
@given(
    tt=st.lists(st.tuples(st.sampled_from(TAXA), st.integers(1, 50)), max_size=8),
    crop=st.one_of(st.none(), st.just(""), st.text(max_size=4), st.sampled_from(TAXA)),
)
def test_taxon_tasks_for_keeps_exactly_the_matching_tasks_in_order(tt, crop):
    with mock.patch.object(commission, "resolve_taxon_tasks", return_value=list(tt)):
        if not crop:
            assert commission_arena.taxon_tasks_for(None, crop) == tt
            return
        expected = [(s, t) for s, t in tt if crop.lower() in s.lower()]
        if not expected:
            with pytest.raises(SystemExit, match="matched no taxon with a task"):
                commission_arena.taxon_tasks_for(None, crop)
            return
        assert commission_arena.taxon_tasks_for(None, crop) == expected


def test_crop_is_case_insensitive():
    tt = [("Zea mays", 1), ("Rosa", 2), ("Pinus sylvestris", 3)]
    with mock.patch.object(commission, "resolve_taxon_tasks", return_value=tt):
        assert commission_arena.taxon_tasks_for(None, "ZEA") == [("Zea mays", 1)]
        assert commission_arena.taxon_tasks_for(None, "s") == tt


# ---------------------------------------------------------------------------------------------
# plan(): the count
# ---------------------------------------------------------------------------------------------

cells = st.tuples(st.sampled_from(MODELS), st.integers(1, 6))


@FAST
@given(
    roster=st.lists(st.sampled_from(MODELS), max_size=8),
    task_ids=st.lists(st.integers(1, 6), max_size=6, unique=True),
    seen=st.sets(cells, max_size=10),
    pairs=st.one_of(st.none(), st.sets(cells, max_size=10)),
)
def test_plan_counts_each_open_in_scope_cell_once(roster, task_ids, seen, pairs):
    tt = [(TAXA[i % len(TAXA)], tid) for i, tid in enumerate(task_ids)]
    with (
        mock.patch.object(commission, "resolve_taxon_tasks", return_value=tt),
        mock.patch.object(commission, "existing_pairs", return_value=set(seen)) as ex,
    ):
        p = commission_arena.plan(None, roster=roster, protocol="proto-x", pairs=pairs)
    ex.assert_called_once_with(None, "proto-x")
    distinct = set(roster)
    open_cells = {
        (m, tid)
        for m in distinct
        for tid in task_ids
        if (pairs is None or (m, tid) in pairs) and (m, tid) not in seen
    }
    assert p == {"tasks": len(tt), "roster": len(distinct), "calls_needed": len(open_cells)}
    assert 0 <= p["calls_needed"] <= p["roster"] * p["tasks"]
    # repeating the roster costs nothing more
    with (
        mock.patch.object(commission, "resolve_taxon_tasks", return_value=tt),
        mock.patch.object(commission, "existing_pairs", return_value=set(seen)),
    ):
        assert commission_arena.plan(None, roster=roster * 2, protocol="proto-x", pairs=pairs) == p


# ---------------------------------------------------------------------------------------------
# plan() against the run it plans
# ---------------------------------------------------------------------------------------------


def _private_db() -> Session:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    return Session(engine)


@SLOW
@given(
    roster=st.lists(st.sampled_from(MODELS), max_size=6),
    n_taxa=st.integers(0, 3),
    done=st.sets(st.tuples(st.sampled_from(MODELS), st.integers(0, 2)), max_size=6),
    restrict=st.one_of(
        st.none(), st.sets(st.tuples(st.sampled_from(MODELS), st.integers(0, 2)), max_size=6)
    ),
)
def test_plan_is_the_number_of_cells_the_run_attempts(roster, n_taxa, done, restrict):
    """The plan line's count is what run_batch then spends: the cells it hands to the model."""
    db = _private_db()
    try:
        cat = Category(slug="c", name="c")
        db.add(cat)
        db.flush()
        tids = []
        for taxon in TAXA[:n_taxa]:
            t = Task(category_id=cat.id, title=taxon, prompt=taxon)
            db.add(t)
            db.flush()
            db.add(TraitRubric(taxon=taxon, task_id=t.id, traits_json="[]"))
            tids.append(t.id)
        for m, i in done:
            if i < len(tids):
                db.add(
                    CommissionAttempt(
                        task_id=tids[i], model_id=m, status="ok", protocol="p", rounds=1
                    )
                )
        db.commit()
        pairs = None
        if restrict is not None:
            pairs = {(m, tids[i]) for m, i in restrict if i < len(tids)}

        if n_taxa == 0:
            with pytest.raises(SystemExit):
                commission_arena.plan(db, roster=roster, crop="no-such-taxon", protocol="p")
        p = commission_arena.plan(db, roster=roster, protocol="p", pairs=pairs)

        attempted = []
        commission.run_batch(
            db,
            complete_fn=lambda m, prompt: "import bpy",
            run_fn=lambda s, o: {"status": "script_error", "stderr": "boom"},
            roster=commission_arena.parse_roster(",".join(roster)) if roster else [],
            taxon_tasks=commission_arena.taxon_tasks_for(db, None),
            asset_dir="unused",
            max_repairs=0,
            protocol="p",
            pairs=pairs,
            on_progress=lambda done_, total, m, tid, status: attempted.append((m, tid)),
        )
        assert p["calls_needed"] == len(attempted) == len(set(attempted))
    finally:
        engine = db.get_bind()
        db.close()
        engine.dispose()
