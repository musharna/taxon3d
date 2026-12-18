"""scripts/verify_input_subjects.py, driven through main() with every heavy piece replaced.

BioCLIP (species_id), the storage backend and the database session are fakes, so nothing here
needs open_clip, a GPU, S3 or the study DB. `input_verify.scan_and_flag` is a recorder for the
CLI-contract tests; one end-to-end case runs the real scan over a private in-memory database
with only the classifier faked, to show the script's callbacks fit the scan they are passed to.

Pinned here:
* the --apply guard: refuses a non-test DB, and its documented `--i-mean-it` override really
  reaches the sweep (argparse used to reject the flag before the guard could read it);
* the refusal message never prints the DB password;
* --margin rejects values no classification can satisfy (NaN, >1, +inf), which used to flag
  EVERY visible output under --apply;
* an unreadable input photo skips only its row AND is reported, instead of being swallowed
  into a "0 mismatch(es)" all-clear;
* `_taxon_of` agrees with the repo's one em-dash rule (organisms.binomial_of_title).
"""

from __future__ import annotations

import contextlib
import json
import math
import types

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app import database, input_verify, organisms, species_id
from scripts import verify_input_subjects as vis

REAL_DB = "postgresql://arena:s3cr3t-pw@db.internal:5432/arena"
TEST_DB = "sqlite:////tmp/bio3d_test_x/arena.db"


class _Store:
    """A storage backend whose read() answers from a dict; a value that is an exception raises."""

    def __init__(self, files):
        self.files = files
        self.reads = []

    def read(self, rel):
        self.reads.append(rel)
        v = self.files[rel]
        if isinstance(v, BaseException):
            raise v
        return v


@pytest.fixture
def cli(monkeypatch):
    """Run main() with argv and a DB URL; returns (exit_code, scan_calls)."""
    state = types.SimpleNamespace(
        scan_calls=[], loaded=[], store=_Store({}), triage=[], resolved={}
    )

    def fake_scan(db, *, bundle, resolve_png, taxon_of, apply, min_margin):
        state.scan_calls.append(
            dict(db=db, bundle=bundle, taxon_of=taxon_of, apply=apply, min_margin=min_margin)
        )
        for rel in state.store.files:
            state.resolved[rel] = resolve_png(rel)
        return state.triage

    @contextlib.contextmanager
    def fake_session():
        yield "DB"

    monkeypatch.setattr(input_verify, "scan_and_flag", fake_scan)
    monkeypatch.setattr(species_id, "available", lambda: True)
    monkeypatch.setattr(
        species_id, "load_model", lambda name: state.loaded.append(name) or "BUNDLE"
    )
    monkeypatch.setattr(vis, "get_storage", lambda: state.store)
    monkeypatch.setattr(database, "SessionLocal", fake_session)

    def run(argv, *, db_url=TEST_DB):
        monkeypatch.setattr(vis.config, "DATABASE_URL", db_url)
        monkeypatch.setattr("sys.argv", ["verify_input_subjects.py", *argv])
        return vis.main()

    state.run = run
    return state


# ---------------------------------------------------------------- the --apply guard


def test_i_mean_it_override_reaches_the_sweep_on_a_real_db(cli):
    """The refusal tells the operator to 're-run with --i-mean-it'; doing so must work."""
    assert cli.run(["--apply", "--i-mean-it"], db_url=REAL_DB) == 0
    assert [c["apply"] for c in cli.scan_calls] == [True]


def test_i_mean_it_without_apply_is_still_a_dry_run(cli):
    assert cli.run(["--i-mean-it"], db_url=REAL_DB) == 0
    assert [c["apply"] for c in cli.scan_calls] == [False]


def test_apply_on_a_real_db_without_override_refuses_before_any_work(cli, capsys):
    assert cli.run(["--apply"], db_url=REAL_DB) == 2
    assert cli.scan_calls == [] and cli.loaded == []
    assert "--i-mean-it" in capsys.readouterr().err


def test_apply_on_a_test_db_needs_no_override(cli):
    assert cli.run(["--apply"], db_url=TEST_DB) == 0
    assert [c["apply"] for c in cli.scan_calls] == [True]


def test_dry_run_on_a_real_db_is_allowed(cli):
    assert cli.run([], db_url=REAL_DB) == 0
    assert [c["apply"] for c in cli.scan_calls] == [False]


def test_refusal_message_does_not_print_the_db_password(cli, capsys):
    assert cli.run(["--apply"], db_url=REAL_DB) == 2
    err = capsys.readouterr().err
    assert "s3cr3t-pw" not in err
    assert "postgresql://arena:***@db.internal:5432/arena" in err


# ---------------------------------------------------------------- --margin


@pytest.mark.parametrize("bad", ["nan", "NaN", "inf", "+inf", "1.5", "2", "1.0000001", "x", ""])
def test_margin_no_classification_can_meet_is_rejected_before_any_work(cli, bad, capsys):
    """margin = top-1 prob minus runner-up, so it lies in [0, 1]; a floor above 1 (or NaN,
    which compares False with everything) turns every output into a 'mismatch'."""
    with pytest.raises(SystemExit) as e:
        cli.run(["--margin", bad])
    assert e.value.code == 2
    assert cli.scan_calls == [] and cli.loaded == []
    assert "--margin" in capsys.readouterr().err


@pytest.mark.parametrize(
    "good,want", [("0", 0.0), ("0.2", 0.2), ("1", 1.0), ("1.0", 1.0), ("-0.1", -0.1)]
)
def test_margin_in_range_reaches_the_scan(cli, good, want):
    assert cli.run(["--margin", good]) == 0
    assert [c["min_margin"] for c in cli.scan_calls] == [want]


def test_margin_defaults_to_zero(cli):
    assert cli.run([]) == 0
    assert [c["min_margin"] for c in cli.scan_calls] == [0.0]


def test_nan_margin_would_reject_a_perfect_classification(monkeypatch):
    """Why NaN is refused: species_matches fails even a top-1 hit with a 1.0 margin."""
    from app import reference_qa

    monkeypatch.setattr(
        species_id,
        "classify_species",
        lambda b, png, panel: {"top": "Zea mays", "prob": 1.0, "margin": 1.0, "ranked": []},
    )
    hit = dict(claimed_taxon="Zea mays", panel=["Zea mays", "Rosa"])
    assert reference_qa.species_matches(None, b"", **hit, min_margin=0.0)["ok"] is True
    assert reference_qa.species_matches(None, b"", **hit, min_margin=math.nan)["ok"] is False


@given(st.floats(allow_nan=True, allow_infinity=True))
@settings(max_examples=300, deadline=None, derandomize=True)
def test_margin_parser_accepts_exactly_the_satisfiable_floors(x):
    """Property: the parser accepts a value iff a perfect classification (margin 1.0) meets it,
    and returns it unchanged."""
    import argparse

    satisfiable = 1.0 >= x  # False for NaN and +inf
    try:
        got = vis._margin(repr(x))
    except argparse.ArgumentTypeError:
        assert not satisfiable
    else:
        assert satisfiable and got == x


# ---------------------------------------------------------------- unreadable photos


def test_unreadable_photo_skips_only_its_row_and_is_reported(cli, capsys):
    cli.store = _Store(
        {
            "in/denied.png": PermissionError("403 Forbidden"),
            "in/ok.png": b"PNG",
            "in/gone.png": FileNotFoundError("no such key"),
        }
    )
    assert cli.run([]) == 0
    assert cli.resolved == {"in/denied.png": None, "in/ok.png": b"PNG", "in/gone.png": None}
    out, err = capsys.readouterr()
    assert out.startswith("0 input-subject mismatch(es) (dry-run):")
    assert "2 input photo(s) could not be read and were NOT checked" in err
    assert "in/denied.png: PermissionError: 403 Forbidden" in err
    assert "in/gone.png: FileNotFoundError: no such key" in err
    assert "in/ok.png" not in err


def test_all_photos_readable_prints_no_unreadable_note(cli, capsys):
    cli.store = _Store({"in/a.png": b"A", "in/b.png": b"B"})
    assert cli.run([]) == 0
    assert capsys.readouterr().err == ""
    assert cli.store.reads == ["in/a.png", "in/b.png"]


# ---------------------------------------------------------------- environment + output


def test_missing_open_clip_exits_1_before_loading_anything(cli, monkeypatch, capsys):
    monkeypatch.setattr(species_id, "available", lambda: False)
    assert cli.run([]) == 1
    assert cli.loaded == [] and cli.scan_calls == []
    assert "open_clip not installed" in capsys.readouterr().err


def test_bioclip_bundle_and_taxon_rule_are_passed_to_the_scan(cli):
    assert cli.run([]) == 0
    assert cli.loaded == ["bioclip"]
    (call,) = cli.scan_calls
    assert call["bundle"] == "BUNDLE" and call["db"] == "DB"
    assert call["taxon_of"] is vis._taxon_of


@pytest.mark.parametrize("argv,tag", [([], "(dry-run)"), (["--apply"], "(flagged)")])
def test_triage_list_is_printed_one_line_per_row(cli, capsys, argv, tag):
    cli.triage = [
        {
            "output_id": 7,
            "input_image": "in/zea.png",
            "claimed": "Zea mays",
            "reads_as": "Sorghum bicolor",
            "prob": 0.123,
        },
        {
            "output_id": 9,
            "input_image": "in/ünï.png",
            "claimed": "Rosa",
            "reads_as": "Pinus",
            "prob": 0.5,
        },
    ]
    assert cli.run(argv) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"2 input-subject mismatch(es) {tag}:",
        "  output 7: claims 'Zea mays', reads as 'Sorghum bicolor' (p=0.123) — in/zea.png",
        "  output 9: claims 'Rosa', reads as 'Pinus' (p=0.5) — in/ünï.png",
    ]


# ---------------------------------------------------------------- _taxon_of


def _out(title):
    return types.SimpleNamespace(task=types.SimpleNamespace(title=title))


@pytest.mark.parametrize(
    "output,want",
    [
        (_out("Zea mays — single-image → 3D reconstruction"), "Zea mays"),
        (_out("Zea mays"), "Zea mays"),
        (_out("  Rosa  —  a — b"), "Rosa"),
        (_out("Zea mays - hyphen is not the separator"), "Zea mays - hyphen is not the separator"),
        (_out("— nothing before the dash"), None),
        (_out("   "), None),
        (_out(""), None),
        (_out(None), None),
        (types.SimpleNamespace(task=None), None),
        (object(), None),
    ],
)
def test_taxon_of_table(output, want):
    assert vis._taxon_of(output) == want


@given(st.text())
@settings(max_examples=300, deadline=None, derandomize=True)
def test_taxon_of_matches_the_repo_binomial_rule(title):
    """Property: the claim is organisms.binomial_of_title (the repo's one em-dash rule), with
    an empty head read as 'no claim'; a claim is never blank, padded, or contains the dash."""
    got = vis._taxon_of(_out(title))
    want = organisms.binomial_of_title(title)
    if want:
        assert got == want and got == got.strip() and "—" not in got
    else:
        assert got is None


# ---------------------------------------------------------------- end to end over a real scan


def test_end_to_end_apply_flags_only_the_mismatch(monkeypatch, capsys):
    """The real scan_and_flag over a private DB: the script's resolve_png/_taxon_of fit it,
    an unreadable photo skips one row, and --apply writes exactly one advisory flag."""
    from sqlalchemy import select

    from app.models import ModelOutput, OutputFlag
    from tests import _service_db as sdb

    db = sdb.new_db()
    try:
        c = sdb.cat(db, "plants")
        zea = sdb.task(db, c, "Zea mays — recon")
        rosa = sdb.task(db, c, "Rosa — recon")
        g = sdb.gen(db, "g1")
        o_zea = sdb.out(db, zea, g, meta_json=json.dumps({"input_image": "in/zea.png"}))
        o_rosa = sdb.out(db, rosa, g, meta_json=json.dumps({"input_image": "in/rosa.png"}))
        o_bad = sdb.out(db, rosa, g, meta_json=json.dumps({"input_image": "in/denied.png"}))
        db.commit()

        store = _Store(
            {"in/zea.png": b"ZEA", "in/rosa.png": b"ROSA", "in/denied.png": OSError("EIO")}
        )
        reads_as = {b"ZEA": "Sorghum bicolor", b"ROSA": "Rosa"}

        def classify(bundle, png, panel):
            return {"top": reads_as[png], "prob": 0.8, "margin": 0.6, "ranked": []}

        @contextlib.contextmanager
        def session():
            yield db

        monkeypatch.setattr(species_id, "available", lambda: True)
        monkeypatch.setattr(species_id, "load_model", lambda name: "BUNDLE")
        monkeypatch.setattr(species_id, "classify_species", classify)
        monkeypatch.setattr(vis, "get_storage", lambda: store)
        monkeypatch.setattr(database, "SessionLocal", session)
        monkeypatch.setattr(vis.config, "DATABASE_URL", TEST_DB)
        monkeypatch.setattr("sys.argv", ["verify_input_subjects.py", "--apply"])

        assert vis.main() == 0
        out, err = capsys.readouterr()
        assert out.splitlines() == [
            "1 input-subject mismatch(es) (flagged):",
            f"  output {o_zea.id}: claims 'Zea mays', reads as 'Sorghum bicolor' (p=0.8)"
            " — in/zea.png",
        ]
        assert "in/denied.png: OSError: EIO" in err
        flagged = db.execute(select(OutputFlag.output_id, OutputFlag.reason)).all()
        assert flagged == [(o_zea.id, input_verify.INPUT_SUBJECT_REASON)]
        hidden = db.execute(select(ModelOutput.id).where(ModelOutput.hidden_at.is_not(None))).all()
        assert hidden == []  # advisory only
        assert {o_rosa.id, o_bad.id}.isdisjoint({r[0] for r in flagged})
    finally:
        sdb.close_db(db)


def test_running_the_file_as_a_script_exits_with_mains_code(monkeypatch, capsys):
    """`python scripts/verify_input_subjects.py --margin nan` exits 2 via argparse, before any
    model, storage or database is touched (all three are tripwires here)."""
    import runpy

    def trip(*_a, **_k):
        raise AssertionError("reached past argument parsing")

    monkeypatch.setattr(species_id, "load_model", trip)
    monkeypatch.setattr(database, "SessionLocal", trip)
    monkeypatch.setattr("sys.argv", ["verify_input_subjects.py", "--margin", "nan"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(vis.__file__, run_name="__main__")
    assert e.value.code == 2
    assert "--margin" in capsys.readouterr().err
