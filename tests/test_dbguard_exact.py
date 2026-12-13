"""app.dbguard, compared whole (#195 mutation sweep).

The older tests looked for substrings, so the gate's --help text, which stream a refusal
went to, and what a namespace with no --apply or --allow-study attribute does were not
observed. Each refusal here sits beside a call that passes the gate.
"""

from __future__ import annotations

import argparse

import pytest

from app import config, dbguard

APPLY_HELP = (
    "actually write. Without it the script is a DRY RUN: it resolves and prints the "
    "database it WOULD write to, then exits 2 before touching anything"
)
ALLOW_STUDY_HELP = (
    "permit writing to a database whose URL names the study DB (arena-study). "
    "Refused otherwise even with --apply"
)


def test_add_write_target_args_adds_both_flags_with_their_help():
    ap = argparse.ArgumentParser()
    assert dbguard.add_write_target_args(ap) is ap
    added = {
        a.dest: (a.option_strings, a.default, a.help)
        for a in ap._actions
        if a.dest in ("apply", "allow_study")
    }
    assert added == {
        "apply": (["--apply"], False, APPLY_HELP),
        "allow_study": (["--allow-study"], False, ALLOW_STUDY_HELP),
    }


def test_dry_run_message_goes_to_stderr_and_apply_proceeds(monkeypatch, capsys):
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://arena:pw@db.example/arena")
    with pytest.raises(SystemExit) as e:
        dbguard.confirm_write_target(argparse.Namespace(apply=False), purpose="reseed")
    assert e.value.code == 2
    cap = capsys.readouterr()
    assert cap.out == (
        "write target: postgresql://arena:***@db.example/arena\npurpose:      reseed\n"
    )
    assert cap.err == (
        "DRY RUN — nothing written. Re-run with --apply to reseed on "
        "postgresql://arena:***@db.example/arena.\n"
    )
    # Positive control: the same target with --apply returns the unredacted URL, silently
    # on stderr.
    url = dbguard.confirm_write_target(argparse.Namespace(apply=True), purpose="reseed")
    assert url == "postgresql://arena:pw@db.example/arena"
    cap = capsys.readouterr()
    assert cap.out == (
        "write target: postgresql://arena:***@db.example/arena\npurpose:      reseed\n"
    )
    assert cap.err == ""


def test_a_namespace_without_the_flags_is_a_dry_run(monkeypatch, capsys):
    # A script that never called add_write_target_args has no `apply` attribute: refused.
    monkeypatch.setattr(config, "DATABASE_URL", "sqlite:////tmp/copy.db")
    with pytest.raises(SystemExit) as e:
        dbguard.confirm_write_target(argparse.Namespace(), purpose="score")
    assert e.value.code == 2
    assert capsys.readouterr().err == (
        "DRY RUN — nothing written. Re-run with --apply to score on sqlite:////tmp/copy.db.\n"
    )
    # Positive control: `apply` alone (no `allow_study` attribute) passes a non-study URL.
    assert (
        dbguard.confirm_write_target(argparse.Namespace(apply=True), purpose="score")
        == "sqlite:////tmp/copy.db"
    )


def test_study_refusal_without_an_allow_study_attribute(monkeypatch, capsys):
    # `apply` but no `allow_study` attribute at all: the study DB is still refused, and the
    # message goes to stderr in full.
    monkeypatch.setattr(config, "DATABASE_URL", "sqlite:////data/arena-study.db")
    with pytest.raises(SystemExit) as e:
        dbguard.confirm_write_target(argparse.Namespace(apply=True), purpose="score")
    assert e.value.code == 2
    cap = capsys.readouterr()
    assert cap.out == "write target: sqlite:////data/arena-study.db\npurpose:      score\n"
    assert cap.err == (
        "REFUSED: sqlite:////data/arena-study.db is the STUDY database ('arena-study' in "
        "the URL). Run against a copy, or pass --allow-study together with --apply if you "
        "really mean the study DB.\n"
    )
    # Positive control: both flags reach the study DB, with nothing on stderr.
    url = dbguard.confirm_write_target(
        argparse.Namespace(apply=True, allow_study=True), purpose="score"
    )
    assert url == "sqlite:////data/arena-study.db"
    assert capsys.readouterr().err == ""
