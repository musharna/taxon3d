# tests/test_cprime_export_edges.py
"""Edge cases of the Study C′ export, each on a private in-memory database so a count can be
compared exactly (the suite's shared DB holds every other module's rows, which is why the older
tests in test_cprime_export.py can only assert `>=`).

Every regression test here was seen failing on the code before its fix, and each sits beside a
positive control that the valid path still classifies or writes as before."""

from __future__ import annotations

import csv
import json
import runpy
import sys
from pathlib import Path

import pytest

from app.admissibility import Verdict
from app.judge_render import contact_sheet_path
from app.models import Admissibility, Category, Completeness, Generator, ModelOutput, Task
from app.models import TraitRubric
from app.structural import upsert_verdict
from scripts.paper import cprime_export, cprime_strata
from scripts.paper.cprime_export import build_populations, export
from tests._service_db import close_db, new_db

OK = Verdict(True, "")
SEM_OK = Verdict(True, "", {"code": "ok"})
ZERO_EXCLUDED = {
    "excluded_completeness_only": 0,
    "excluded_unevaluated": 0,
    "excluded_format": 0,
    "excluded_structural_other": 0,
}


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


def _task(db, *, taxon: str | None = "Zea mays", title: str = "Zea mays — botanical") -> Task:
    """A task. With a TraitRubric whose taxon has an organ inventory (Zea mays does), the
    completeness predicate APPLIES to its outputs; with taxon=None it does not."""
    cat = Category(slug=f"c{db.query(Category).count()}", name="c")
    db.add(cat)
    db.flush()
    task = Task(category_id=cat.id, title=title, prompt="p")
    db.add(task)
    db.flush()
    if taxon is not None:
        db.add(TraitRubric(taxon=taxon, task_id=task.id, traits_json="[]"))
    return task


def _output(db, task: Task, *, structural=OK, semantic=SEM_OK, completeness="complete", **kw):
    gen = db.query(Generator).first()
    if gen is None:
        gen = Generator(slug="g", name="G", kind="model")
        db.add(gen)
        db.flush()
    o = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"a/{task.id}.glb", **kw)
    db.add(o)
    db.flush()
    o.asset_path = f"a/{o.id}.glb"
    if structural is not None:
        upsert_verdict(db, o.id, "structural", structural, "structural-v2")
    if semantic is not None:
        upsert_verdict(db, o.id, "semantic", semantic, "semantic-v2")
    if completeness is not None:
        db.add(Completeness(output_id=o.id, category=completeness, checklist_json="{}"))
    db.flush()
    return o


def _sheets(asset_dir: Path, ids, *, tag: bytes = b"") -> None:
    for oid in ids:
        p = asset_dir / contact_sheet_path(oid, "turntable")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\x89PNG " + str(oid).encode() + tag)


def _excluded(info) -> dict[str, int]:
    """The excluded counters that are not zero."""
    return {k: v for k, v in info[-1].items() if v}


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# --- excluded counters ---------------------------------------------------------------------------


def test_output_no_predicate_rejected_is_unevaluated_not_completeness_only(db):
    """The gate rejects an output it never got a structural verdict for (fail closed). Its semantic
    verdict admitted it and completeness called it `complete`, so nothing REJECTED it: it is
    unevaluated. It used to be counted as a completeness-only reject, because the only test for
    "unevaluated" was "no structural reason and no semantic row", and a semantic `ok` row is not
    a reason to reject."""
    task = _task(db)
    _output(db, task, structural=None)
    db.commit()
    pops, info = build_populations(db)
    assert all(not ids for ids in pops.values())
    assert _excluded(info) == {"excluded_unevaluated": 1}


def test_completeness_never_scored_is_unevaluated_not_completeness_only(db):
    """Same miscount from the other predicate: completeness applies (Zea mays has an organ
    inventory) but never scored the output, so the gate fails closed. Completeness did not reject
    it; there is no category to reject on."""
    task = _task(db)
    _output(db, task, completeness=None)
    db.commit()
    pops, info = build_populations(db)
    assert all(not ids for ids in pops.values())
    assert _excluded(info) == {"excluded_unevaluated": 1}


@pytest.mark.parametrize("category", ["fragment", "isolated-organ"])
def test_completeness_reject_is_still_counted_as_completeness_only(db, category):
    """Positive control: structural and semantic admitted it, completeness rejected it."""
    task = _task(db)
    _output(db, task, completeness=category)
    db.commit()
    pops, info = build_populations(db)
    assert all(not ids for ids in pops.values())
    assert _excluded(info) == {"excluded_completeness_only": 1}


def test_no_verdict_at_all_is_still_counted_as_unevaluated(db):
    """Positive control for the older clause: nothing looked at it."""
    task = _task(db)
    _output(db, task, structural=None, semantic=None, completeness="fragment")
    db.commit()
    _, info = build_populations(db)
    assert _excluded(info) == {"excluded_unevaluated": 1}


@pytest.mark.parametrize("reason", ["too_small", "non_finite", "unreadable"])
def test_structural_reason_with_no_stratum_is_counted_not_a_keyerror(db, reason):
    """app/structural.py rejects for six reasons; the frame has a stratum for one
    (degenerate_bbox) and a format exclusion for two (empty, point_cloud). A single output
    rejected `too_small`, `non_finite` or `unreadable` raised KeyError('struct_too_small') out of
    build_populations and took the whole export down with an error naming no output. It is now
    counted, beside the format exclusions, and every other output is still classified."""
    task = _task(db)
    bad = _output(db, task, structural=Verdict(False, reason), semantic=None)
    good = _output(db, task, structural=Verdict(False, "degenerate_bbox"), semantic=None)
    adm = _output(db, task)
    db.commit()
    pops, info = build_populations(db)
    assert {s: ids for s, ids in pops.items() if ids} == {
        "struct_degenerate_bbox": [good.id],
        "admitted": [adm.id],
    }
    assert bad.id not in info
    assert _excluded(info) == {"excluded_structural_other": 1}


# --- export writes nothing until it can write everything -----------------------------------------


def _frame(db, n_admitted: int = 4):
    task = _task(db)
    outs = [_output(db, task) for _ in range(n_admitted)]
    outs.append(
        _output(db, task, semantic=Verdict(False, "multiple", {"code": "multiple"}))
    )  # novel_multiple
    db.commit()
    return outs


def test_missing_sheet_leaves_a_previous_export_untouched(db, tmp_path):
    """A missing contact sheet is an error. It used to be discovered while copying, after the
    sheets before it had already been written: a re-run into the directory of an earlier export
    overwrote `sheets/c001.png`... with DIFFERENT outputs while the earlier manifest.csv and
    rater_sheet.csv stayed, so the sheets no longer showed what the manifest says they show.
    Now every source is checked before anything is written, and the error names every missing
    sheet, not just the first."""
    outs = _frame(db)
    assets = tmp_path / "assets"
    _sheets(assets, [o.id for o in outs])
    out = tmp_path / "export"
    targets = {s: 10 for s in cprime_strata.STRATA}
    export(db, out, seed=1, asset_dir=assets, targets=targets, calibration_n=0, sensitivity_n=2)
    before = _snapshot(out)
    assert len([k for k in before if k.startswith("sheets/")]) == len(outs)

    _sheets(assets, [o.id for o in outs], tag=b" re-rendered")
    missing = [outs[1].id, outs[3].id]
    for oid in missing:
        (assets / contact_sheet_path(oid, "turntable")).unlink()
    with pytest.raises(FileNotFoundError) as e:
        export(db, out, seed=2, asset_dir=assets, targets=targets, calibration_n=0)
    assert _snapshot(out) == before
    for oid in missing:
        assert f"output {oid}:" in str(e.value)


def test_missing_sheet_creates_no_output_directory(db, tmp_path):
    outs = _frame(db)
    assets = tmp_path / "assets"
    _sheets(assets, [o.id for o in outs[1:]])
    out = tmp_path / "export"
    with pytest.raises(FileNotFoundError, match=f"output {outs[0].id}:"):
        export(db, out, seed=1, asset_dir=assets, calibration_n=0)
    assert not out.exists()


def test_empty_sheet_is_refused_like_a_missing_one(db, tmp_path):
    outs = _frame(db, n_admitted=1)
    assets = tmp_path / "assets"
    _sheets(assets, [o.id for o in outs])
    (assets / contact_sheet_path(outs[0].id, "turntable")).write_bytes(b"")
    with pytest.raises(FileNotFoundError, match=f"output {outs[0].id}:"):
        export(db, tmp_path / "x", seed=1, asset_dir=assets, calibration_n=0)


def test_negative_sensitivity_n_is_refused(db, tmp_path):
    """`main_rows[:sensitivity_n]` with a negative n is every main row BUT the last |n|, and the
    returned count was the negative number itself."""
    outs = _frame(db)
    _sheets(tmp_path, [o.id for o in outs])
    with pytest.raises(ValueError, match="sensitivity_n"):
        export(db, tmp_path / "x", seed=1, asset_dir=tmp_path, calibration_n=0, sensitivity_n=-1)
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("n", [0, 2, 99])
def test_sensitivity_sheet_is_the_first_n_main_rows(db, tmp_path, n):
    """Positive control for the guard above: 0 is an empty arm, and an n past the main set is
    the whole main set."""
    outs = _frame(db)
    _sheets(tmp_path, [o.id for o in outs])
    out = tmp_path / "x"
    counts = export(db, out, seed=1, asset_dir=tmp_path, calibration_n=0, sensitivity_n=n)
    main = [r["anon_id"] for r in _read(out / "rater_sheet.csv")]
    sens = [r["anon_id"] for r in _read(out / "sensitivity_sheet.csv")]
    assert sens == main[:n]
    assert counts["sensitivity"] == len(sens) == min(n, len(outs))


# --- the whole export, exactly -------------------------------------------------------------------


def test_export_writes_exactly_these_files_and_rows(db, tmp_path):
    """A frame small enough to state every row of every file."""
    task = _task(db, taxon=None, title="Zea mays — botanical plausibility")  # title fallback
    adm = _output(db, task, completeness=None)
    bbox = _output(db, task, structural=Verdict(False, "degenerate_bbox"), semantic=None)
    multi = _output(db, task, semantic=Verdict(False, "multiple", {"code": "multiple"}))
    db.commit()
    assets = tmp_path / "assets"
    _sheets(assets, [adm.id, bbox.id, multi.id])
    out = tmp_path / "export"
    counts = export(db, out, seed=7, asset_dir=assets, calibration_n=5, sensitivity_n=1)

    manifest = _read(out / "manifest.csv")
    by_oid = {int(m["output_id"]): m for m in manifest}
    assert sorted(by_oid) == sorted([adm.id, bbox.id, multi.id])
    anon = {oid: m["anon_id"] for oid, m in by_oid.items()}
    assert sorted(anon.values()) == ["c001", "c002", "c003"]
    assert [m["anon_id"] for m in manifest] == ["c001", "c002", "c003"]
    expect = {
        adm.id: ("admitted", "", "ok", ""),
        bbox.id: ("struct_degenerate_bbox", "degenerate_bbox", "", "complete"),
        multi.id: ("novel_multiple", "", "multiple", "complete"),
    }
    for oid, (stratum, sreason, scode, cat) in expect.items():
        assert by_oid[oid] == {
            "anon_id": anon[oid],
            "output_id": str(oid),
            "stratum": stratum,
            "inclusion_prob": "1.000000",
            "set": "main",
            "task_id": str(task.id),
            "taxon": "Zea mays",
            "asset_path": f"a/{oid}.glb",
            "structural_reason": sreason,
            "semantic_code": scode,
            "completeness_category": cat,
        }
    rater = _read(out / "rater_sheet.csv")
    assert rater == [
        {"anon_id": a, "taxon": "Zea mays", "sheet_file": f"{a}.png", "label": "", "note": ""}
        for a in ["c001", "c002", "c003"]
    ]
    assert _read(out / "calibration_sheet.csv") == []
    assert _read(out / "structural_sheet.csv") == [
        {
            "anon_id": anon[bbox.id],
            "taxon": "Zea mays",
            "mesh_file": str(assets / f"a/{bbox.id}.glb"),
            "label": "",
            "note": "",
        }
    ]
    assert [r["anon_id"] for r in _read(out / "sensitivity_sheet.csv")] == ["c001"]
    for oid, a in anon.items():
        assert (out / "sheets" / f"{a}.png").read_bytes() == b"\x89PNG " + str(oid).encode()
    assert sorted(p.name for p in out.iterdir()) == [
        "README.txt",
        "calibration_sheet.csv",
        "manifest.csv",
        "rater_sheet.csv",
        "sensitivity_sheet.csv",
        "sheets",
        "structural_sheet.csv",
    ]
    assert "manifest.csv is PRIVATE" in (out / "README.txt").read_text()
    assert counts == {
        "main": 3,
        "calibration": 0,
        "structural": 1,
        "sensitivity": 1,
        "per_stratum": {
            s: (1 if s in ("admitted", "struct_degenerate_bbox", "novel_multiple") else 0)
            for s in cprime_strata.STRATA
        },
        "population": {
            s: (1 if s in ("admitted", "struct_degenerate_bbox", "novel_multiple") else 0)
            for s in cprime_strata.STRATA
        },
        "excluded": ZERO_EXCLUDED,
    }


def test_gold_and_hidden_outputs_are_outside_the_frame(db):
    import datetime as dt

    task = _task(db, taxon=None)
    keep = _output(db, task)
    _output(db, task, is_gold=True)
    _output(db, task, hidden_at=dt.datetime(2026, 1, 1))
    db.commit()
    pops, info = build_populations(db)
    assert {s: ids for s, ids in pops.items() if ids} == {"admitted": [keep.id]}
    assert set(info) == {-1, keep.id}
    assert _excluded(info) == {}


def test_a_verdict_row_of_another_predicate_is_ignored(db):
    """Only structural and semantic rows feed the per-output verdicts; a row of any other
    predicate name (a future predicate, or one the rubric does not use) must not be read as
    either."""
    task = _task(db, taxon=None)
    o = _output(db, task)
    db.add(Admissibility(output_id=o.id, predicate="other", admit=False, reason="x"))
    db.commit()
    pops, info = build_populations(db)
    assert pops["admitted"] == [o.id]
    assert info[o.id]["structural_reason"] == ""


def test_semantic_row_with_no_detail_has_no_code(db):
    task = _task(db, taxon=None)
    o = _output(db, task, semantic=None)
    db.add(Admissibility(output_id=o.id, predicate="semantic", admit=True, detail_json=""))
    db.commit()
    _, info = build_populations(db)
    assert info[o.id]["semantic_code"] == ""


def test_empty_database_is_refused_before_anything_is_written(db, tmp_path):
    with pytest.raises(ValueError, match="no outputs"):
        export(db, tmp_path / "x", seed=1, asset_dir=tmp_path)
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("Zea mays — botanical plausibility", "Zea mays"),
        ("Zea mays — a — b", "Zea mays"),
        ("  Zea mays  ", "Zea mays"),
        ("Zea mays - hyphen is not the separator", "Zea mays - hyphen is not the separator"),
        ("Zea mays—no spaces", "Zea mays—no spaces"),
        (" — criterion only", ""),
        ("Fragaria × ananassa — fruit", "Fragaria × ananassa"),
        ("", ""),
        (None, None),
    ],
)
def test_clean_taxon_table(raw, want):
    assert cprime_export.clean_taxon(raw) == want


# --- the command line ----------------------------------------------------------------------------


class _Factory:
    """Stands in for app.database.SessionLocal: `with SessionLocal() as db` yields our session."""

    def __init__(self, s):
        self.s = s

    def __call__(self):
        return self

    def __enter__(self):
        return self.s

    def __exit__(self, *exc):
        return False


def test_main_exports_to_out_and_prints_the_counts(db, tmp_path, monkeypatch, capsys):
    from app import config, database

    outs = _frame(db, n_admitted=2)
    _sheets(tmp_path, [o.id for o in outs])
    monkeypatch.setattr(database, "SessionLocal", _Factory(db))
    monkeypatch.setattr(config, "ASSET_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["cprime_export.py", "--out", str(tmp_path / "o")])
    assert cprime_export.main() == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["main"] == 3
    assert printed["population"]["admitted"] == 2
    assert len(_read(tmp_path / "o" / "manifest.csv")) == 3


def test_running_the_file_exits_with_mains_status(db, tmp_path, monkeypatch, capsys):
    from app import config, database

    outs = _frame(db, n_admitted=1)
    _sheets(tmp_path, [o.id for o in outs])
    monkeypatch.setattr(database, "SessionLocal", _Factory(db))
    monkeypatch.setattr(config, "ASSET_DIR", str(tmp_path))
    argv = ["cprime_export.py", "--out", str(tmp_path / "o"), "--seed", "3"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        runpy.run_path(cprime_export.__file__, run_name="__main__")
    assert e.value.code == 0
    assert json.loads(capsys.readouterr().out)["main"] == 2
