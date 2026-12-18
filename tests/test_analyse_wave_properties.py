"""scripts/analyse_wave.py — invariants of the cohort report, checked against an independent oracle.

`analyse` is run on random cohorts written to the isolated test DB and compared with numbers
recomputed here in plain Python from the same specs. The oracle scores abstentions through
`integrity.gold_outcome` itself, because the module's own comment says its BINARY set MUST match
that function; if the two drift, this file fails.

Also covers the CLI entry point (`main`, the `__main__` guard) and `format_report` on table-driven
inputs, so the printed report is exercised beyond the dict it is built from.
"""

from __future__ import annotations

import runpy
import statistics
import sys
import uuid
from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import config, integrity
from app.database import SessionLocal, init_db
from app.models import Comparison, Vote, VoterSession
from scripts import analyse_wave
from tests.factories import a_task_id, make_outputs, overall_criterion

SCRIPT = Path(analyse_wave.__file__)

PROPS = settings(
    max_examples=60,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

_GOLD_REFS: dict[str, int] = {}


def _gold_refs(db) -> dict[str, int]:
    """Foreign keys a gold Comparison needs. make_outputs commits, so build them once per run."""
    if not _GOLD_REFS:
        outs = make_outputs(db, 2)
        _GOLD_REFS.update(
            task_id=a_task_id(db),
            a=outs[0].id,
            b=outs[1].id,
            criterion_id=overall_criterion(db).id,
        )
        db.commit()
    return _GOLD_REFS


# One gold check served to a session: None = served and abandoned unanswered, else the answer.
answers = st.one_of(st.none(), st.sampled_from(["a", "b", "tie", "bad"]))

voter = st.fixed_dictionaries(
    {
        "n_votes": st.one_of(st.none(), st.integers(min_value=-2, max_value=40)),
        "gold_seen": st.one_of(st.none(), st.integers(min_value=0, max_value=4)),
        "gold_passed": st.one_of(st.none(), st.integers(min_value=0, max_value=4)),
        "trust": st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0)),
        "golds": st.lists(answers, max_size=3),
    }
)

cohort_names = st.text(
    alphabet=st.characters(blacklist_categories=("Cs", "Cc")), min_size=1, max_size=30
)


def _write(db, cohort: str, specs: list[dict]) -> None:
    refs = _gold_refs(db)
    for spec in specs:
        sid = uuid.uuid4().hex
        db.add(
            VoterSession(
                session_id=sid,
                cohort=cohort,
                n_votes=spec["n_votes"],
                gold_seen=spec["gold_seen"],
                gold_passed=spec["gold_passed"],
                trust=spec["trust"],
            )
        )
        db.flush()
        for winner in spec["golds"]:
            cmp_ = Comparison(
                task_id=refs["task_id"],
                output_a_id=refs["a"],
                output_b_id=refs["b"],
                criterion_id=refs["criterion_id"],
                session_id=sid,
                is_gold=True,
                gold_expected="a",
            )
            db.add(cmp_)
            db.flush()
            if winner is not None:
                db.add(Vote(comparison_id=cmp_.id, session_id=sid, winner=winner))
        db.flush()


def _oracle(cohort: str, specs: list[dict]) -> dict:
    n = lambda v: v or 0  # noqa: E731 — NULL counters read as zero, as the module documents
    voters = [s for s in specs if n(s["n_votes"]) > 0]
    ballots = [n(s["n_votes"]) for s in voters]
    total = sum(ballots)
    eligible = [s for s in voters if n(s["n_votes"]) >= config.GOLD_DEADLINE]
    measured = [s for s in voters if n(s["gold_seen"]) > 0]
    answered = [w for s in specs for w in s["golds"] if w is not None]
    abstained = [w for w in answered if integrity.gold_outcome(w, "a") is None]
    return {
        "cohort": cohort,
        "sessions": len(specs),
        "voters": len(voters),
        "votes": total,
        "eligible": len(eligible),
        "served": len([s for s in voters if s["golds"]]),
        "served_eligible": len([s for s in eligible if s["golds"]]),
        "measured": len(measured),
        "failed_check": len([s for s in measured if n(s["gold_passed"]) < n(s["gold_seen"])]),
        "gold_answers": len(answered),
        "abstentions": len(abstained),
        "abstention_rate": round(len(abstained) / len(answered), 3) if answered else 0.0,
        "top_voter_share": round(max(ballots) / total, 3) if total else 0.0,
        "top_voter_above_threshold": bool(total) and Fraction(max(ballots), total) > Fraction(1, 5),
        # Current definition: the UPPER median for an even count (see the PR's owner notes).
        "median_votes": statistics.median_high(ballots) if ballots else 0,
        "low_trust": len([s for s in voters if s["trust"] is not None and s["trust"] < 1.0]),
    }


@PROPS
@given(cohort=cohort_names, specs=st.lists(voter, max_size=8))
def test_analyse_matches_an_independent_recount(cohort, specs):
    init_db()
    with SessionLocal() as db:
        cohort = f"pw-{cohort}"
        _write(db, cohort, specs)
        try:
            assert analyse_wave.analyse(db, cohort) == _oracle(cohort, specs)
        finally:
            db.rollback()


@PROPS
@given(specs=st.lists(voter, max_size=6), noise=st.lists(voter, min_size=1, max_size=6))
def test_another_cohort_and_ambient_traffic_never_move_the_numbers(specs, noise):
    init_db()
    with SessionLocal() as db:
        cohort = f"pw-{uuid.uuid4().hex[:12]}"
        _write(db, cohort, specs)
        before = analyse_wave.analyse(db, cohort)
        _write(db, f"pw-other-{uuid.uuid4().hex[:8]}", noise)
        _write(db, None, noise)  # ambient (untagged) sessions
        try:
            assert analyse_wave.analyse(db, cohort) == before
        finally:
            db.rollback()


@PROPS
@given(specs=st.lists(voter, max_size=8))
def test_the_report_is_internally_ordered_and_always_prints(specs):
    """Subset relations the definitions imply, and a report that renders for any cohort."""
    init_db()
    with SessionLocal() as db:
        cohort = f"pw-{uuid.uuid4().hex[:12]}"
        _write(db, cohort, specs)
        try:
            r = analyse_wave.analyse(db, cohort)
        finally:
            db.rollback()
    assert 0 <= r["voters"] <= r["sessions"]
    assert 0 <= r["served_eligible"] <= min(r["served"], r["eligible"])
    assert r["eligible"] <= r["voters"] and r["served"] <= r["voters"]
    assert 0 <= r["failed_check"] <= r["measured"] <= r["voters"]
    assert 0 <= r["abstentions"] <= r["gold_answers"]
    assert 0.0 <= r["abstention_rate"] <= 1.0
    assert 0.0 <= r["top_voter_share"] <= 1.0
    assert r["votes"] >= r["voters"]
    if r["voters"]:
        assert 1 <= r["median_votes"] <= r["votes"]
    else:
        assert r["votes"] == r["median_votes"] == 0
    text = analyse_wave.format_report(r)
    assert text.splitlines()[0].endswith(cohort)
    assert f"{r['served']} of {r['voters']}" in text
    assert ("ABOVE the 20%" in text) is r["top_voter_above_threshold"]


@PROPS
@given(top=st.integers(min_value=1, max_value=200_000), d=st.sampled_from([-1, 0, 1]))
def test_the_threshold_flag_is_exact_at_the_20_percent_boundary(top, d):
    """One voter holds `top` of 5*top - d ballots: just over, exactly at, or just under 1/5.

    Random cohorts rarely land within rounding distance of 0.2, so this builds them there. The
    rest is split five ways, so no other voter can exceed `top`.
    """
    rest = 4 * top - d
    ballots = [top] + [(rest + i) // 5 for i in range(5)]
    init_db()
    with SessionLocal() as db:
        cohort = f"pw-{uuid.uuid4().hex[:12]}"
        for n in ballots:
            db.add(VoterSession(session_id=uuid.uuid4().hex, cohort=cohort, n_votes=n))
        db.flush()
        try:
            r = analyse_wave.analyse(db, cohort)
        finally:
            db.rollback()
    assert r["votes"] == 5 * top - d
    assert r["top_voter_above_threshold"] is (d == 1)
    assert ("ABOVE the 20%" in analyse_wave.format_report(r)) is (d == 1)


def _report(**over) -> dict:
    base = {
        "cohort": "wave-x",
        "sessions": 0,
        "voters": 0,
        "votes": 0,
        "eligible": 0,
        "served": 0,
        "served_eligible": 0,
        "measured": 0,
        "failed_check": 0,
        "gold_answers": 0,
        "abstentions": 0,
        "abstention_rate": 0.0,
        "top_voter_share": 0.0,
        "top_voter_above_threshold": False,
        "median_votes": 0,
        "low_trust": 0,
    }
    base.update(over)
    return base


@pytest.mark.parametrize(
    ("over", "expect", "absent"),
    [
        # No voters: percentages say n/a rather than dividing by zero.
        ({}, ["checks SERVED     : 0 of 0 (n/a)", "checks MEASURED   : 0 of 0 (n/a)"], ["%)  <-"]),
        (
            {"voters": 4, "served": 3, "measured": 1},
            ["3 of 4 (75%)", "1 of 4 (25%)", "LOWER BOUND"],
            ["n/a"],
        ),
        (
            {"gold_answers": 8, "abstentions": 2, "abstention_rate": 0.25},
            ["gold answers      : 8  abstained 2 (25%)"],
            [],
        ),
        (
            {"top_voter_share": 0.2, "top_voter_above_threshold": True},
            ["top voter share   : 20%  -> ABOVE the 20% pre-registered threshold"],
            [],
        ),
        ({"top_voter_share": 0.9, "top_voter_above_threshold": False}, [], ["ABOVE"]),
        ({"cohort": "vague-ü-波"}, ["cohort            : vague-ü-波"], []),
    ],
)
def test_format_report_table(over, expect, absent):
    text = analyse_wave.format_report(_report(**over))
    for line in expect:
        assert line in text
    for frag in absent:
        assert frag not in text


@pytest.mark.parametrize("argv", [["analyse_wave.py"], ["analyse_wave.py", "a", "b"]])
def test_main_without_exactly_one_cohort_prints_usage_and_exits_2(argv, capsys):
    assert analyse_wave.main(argv) == 2
    assert "Usage:" in capsys.readouterr().out


def test_main_prints_the_report_for_the_named_cohort(capsys):
    init_db()
    cohort = f"pw-main-{uuid.uuid4().hex[:8]}"
    with SessionLocal() as db:
        _write(
            db,
            cohort,
            [{"n_votes": 3, "gold_seen": 0, "gold_passed": 0, "trust": 1.0, "golds": []}],
        )
        db.commit()
    try:
        assert analyse_wave.main(["analyse_wave.py", cohort]) == 0
        out = capsys.readouterr().out
        assert f"cohort            : {cohort}" in out
        assert "votes             : 3  median/head 3" in out
    finally:
        with SessionLocal() as db:
            db.query(VoterSession).filter(VoterSession.cohort == cohort).delete()
            db.commit()


def test_running_the_file_as_a_script_exits_with_mains_code(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code == 2
    assert "Usage:" in capsys.readouterr().out
