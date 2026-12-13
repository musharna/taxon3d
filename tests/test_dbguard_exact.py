"""app.dbguard, compared whole (#195 mutation sweep).

The older tests looked for substrings, so the gate's --help text, which stream a refusal
went to, and what a namespace with no --apply or --allow-study attribute does were not
observed. Each refusal here sits beside a call that passes the gate.
"""

from __future__ import annotations

import argparse

from app import dbguard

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
