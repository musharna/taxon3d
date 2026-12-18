"""The DB-wired half of scripts/calibration_labels.py: `export` and `ingest` end to end.

`tests/test_calibration_labels.py` covers the two pure seams; this file drives `main()` on a
private in-memory database (the module's `SessionLocal` is swapped for one bound to it), so a
CSV that goes out or comes in is read whole. Nothing here touches a network, a GPU or Blender.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import scripts.calibration_labels as cl
from app import judge
from app.models import Base, ModelScope, TraitCalibration, TraitRubric, TraitScore, TraitVerdict
from tests import _service_db as sdb

ROOT = Path(__file__).resolve().parent.parent
JM = judge.JUDGE_MODEL


@pytest.fixture
def engine():
    eng = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )

    @event.listens_for(eng, "connect")
    def _fk(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def db(engine, monkeypatch, tmp_path):
    """A session on the private DB; the module under test opens its own sessions on it too."""
    monkeypatch.setattr(cl, "SessionLocal", lambda: Session(engine))
    monkeypatch.setattr(cl.config, "ASSET_DIR", tmp_path / "assets")
    s = Session(engine)
    yield s
    s.close()


def _outputs(db, n):
    c = sdb.cat(db, "plants")
    t = sdb.task(db, c)
    g = sdb.gen(db, "g1")
    outs = [sdb.out(db, t, g) for _ in range(n)]
    db.commit()
    return [o.id for o in outs]


def _rubric(db, traits, taxon="Zea mays", raw=None):
    r = TraitRubric(taxon=taxon, traits_json=raw if raw is not None else json.dumps(traits))
    db.add(r)
    db.flush()
    return r


def _verdict(db, oid, rubric, key, cls, verdict, model=JM):
    db.add(
        TraitVerdict(
            output_id=oid,
            rubric_id=rubric.id,
            trait_key=key,
            trait_class=cls,
            verdict=verdict,
            judge_model=model,
        )
    )


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _export(tmp_path, *extra):
    out = tmp_path / "labels.csv"
    cl.main(["export", "--out", str(out), *extra])
    return _read_csv(out)


# ------------------------------------------------------------------------- export


def test_export_writes_the_blind_csv_whole(db, tmp_path):
    (o1,) = _outputs(db, 1)
    r = _rubric(
        db,
        [
            {
                "key": "leaf_shape",
                "trait_class": "organ_shape",
                "expected": "ovate",
                "visual": "v1",
            },
            {"key": "habit", "trait_class": "habit", "expected": "not explicitly stated"},
        ],
    )
    _verdict(db, o1, r, "leaf_shape", "organ_shape", "present_wrong")
    _verdict(db, o1, r, "habit", "habit", "absent")
    db.commit()

    rows = _export(tmp_path)

    assert rows == [
        {
            "output_id": str(o1),
            "trait_key": "leaf_shape",
            "trait_class": "organ_shape",
            "taxon": "Zea mays",
            "expected": "ovate",
            "visual": "v1",
            "contact_sheet": str(tmp_path / "assets" / "renders" / f"{o1}_multi4.png"),
            "human_verdict": "",
        }
    ]
    # Blind: the VLM verdict never reaches the labeller.
    assert "vlm_verdict" not in (tmp_path / "labels.csv").read_text()


def test_export_reports_drops_exclusions_and_missing_sheets(db, tmp_path, capsys):
    o1, o2 = _outputs(db, 2)
    r = _rubric(
        db,
        [
            {"key": "a", "trait_class": "color", "expected": "red"},
            {"key": "b", "trait_class": "color", "expected": "unknown"},
        ],
    )
    for oid in (o1, o2):
        _verdict(db, oid, r, "a", "color", "absent")
        _verdict(db, oid, r, "b", "color", "absent")
    db.commit()
    sheet = tmp_path / "assets" / "renders" / f"{o1}_multi4.png"
    sheet.parent.mkdir(parents=True)
    sheet.write_bytes(b"png")

    rows = _export(tmp_path, "--exclude-outputs", f"{o2}, ")

    assert [(r["output_id"], r["trait_key"]) for r in rows] == [(str(o1), "a")]
    out = capsys.readouterr().out
    assert "wrote 1 blind rows" in out
    assert "(dropped 2 unjudgeable-'expected' verdicts before sampling)" in out
    assert "(excluded 1 verdicts on 1 listed output_ids" in out
    assert "per class: color=1" in out
    assert "WARNING" not in out  # the one sampled sheet exists

    sheet.unlink()
    _export(tmp_path, "--exclude-outputs", str(o2))
    assert "WARNING: 1/1 contact sheets not found" in capsys.readouterr().out


def test_export_with_no_verdicts_writes_only_the_header(db, tmp_path, capsys):
    rows = _export(tmp_path)
    assert rows == []
    assert (tmp_path / "labels.csv").read_text().splitlines() == [",".join(cl.CSV_FIELDS)]
    assert "wrote 0 blind rows" in capsys.readouterr().out


def test_export_classes_filter_tolerates_spaces_after_commas(db, tmp_path):
    """`--classes "color, habit"` silently sampled no habit rows: the filter compared
    " habit" (with its space) against the class names, matched nothing, and said nothing."""
    o1, o2 = _outputs(db, 2)
    r = _rubric(
        db,
        [
            {"key": "c", "trait_class": "color", "expected": "red"},
            {"key": "h", "trait_class": "habit", "expected": "erect"},
            {"key": "p", "trait_class": "phyllotaxy", "expected": "alternate"},
        ],
    )
    for oid in (o1, o2):
        for key, cls in (("c", "color"), ("h", "habit"), ("p", "phyllotaxy")):
            _verdict(db, oid, r, key, cls, "absent")
    db.commit()

    spaced = _export(tmp_path, "--classes", "color, habit ")
    tight = _export(tmp_path, "--classes", "color,habit")  # positive control

    assert sorted({r["trait_class"] for r in tight}) == ["color", "habit"]
    assert spaced == tight


def test_export_warns_about_a_class_filter_that_matched_nothing(db, tmp_path, capsys):
    (o1,) = _outputs(db, 1)
    r = _rubric(db, [{"key": "c", "trait_class": "color", "expected": "red"}])
    _verdict(db, o1, r, "c", "color", "absent")
    db.commit()

    rows = _export(tmp_path, "--classes", "color,colour")

    assert [r["trait_class"] for r in rows] == ["color"]
    err = capsys.readouterr().err
    assert "WARNING: --classes named 1 class with no judgeable verdicts: colour" in err


def test_export_samples_only_the_judge_model_ingest_pairs_with(db, tmp_path):
    """Two judges' verdicts on one (output, trait) both entered the sample, so the labeller
    was shown the same trait twice and `ingest` counted both labels against the one verdict
    it pairs with (judge.JUDGE_MODEL); a verdict only an old judge gave came back unmatched."""
    o1, o2 = _outputs(db, 2)
    r = _rubric(db, [{"key": "c", "trait_class": "color", "expected": "red"}])
    _verdict(db, o1, r, "c", "color", "absent")
    _verdict(db, o1, r, "c", "color", "present_correct", model="old-judge")
    _verdict(db, o2, r, "c", "color", "present_wrong", model="old-judge")
    db.commit()

    rows = _export(tmp_path, "--per-class", "50")

    assert [(r["output_id"], r["trait_key"]) for r in rows] == [(str(o1), "c")]


def test_export_names_an_unreadable_rubric_and_samples_the_rest(db, tmp_path, capsys):
    """One rubric whose traits_json did not parse aborted the whole export with a bare
    JSONDecodeError; a trait entry with no key, or one that is not an object, did the same
    with a KeyError/TypeError, and a non-string `expected` with an AttributeError."""
    o1, o2, o3, o4 = _outputs(db, 4)
    good = _rubric(db, [{"key": "c", "trait_class": "color", "expected": "red"}], taxon="Good")
    bad_json = _rubric(db, None, taxon="Broken", raw="{not json")
    bad_entries = _rubric(
        db,
        [
            {"trait_class": "color", "expected": "red"},  # no key
            "leaf_shape",  # not an object
            {"key": "n", "trait_class": "color", "expected": ["red", "green"]},
            {"key": "ok", "trait_class": "color", "expected": "green"},
        ],
        taxon="Partial",
    )
    _verdict(db, o1, good, "c", "color", "absent")
    _verdict(db, o2, bad_json, "c", "color", "absent")
    _verdict(db, o3, bad_entries, "n", "color", "absent")
    _verdict(db, o4, bad_entries, "ok", "color", "absent")
    db.commit()

    rows = _export(tmp_path, "--per-class", "50")

    assert sorted((r["output_id"], r["taxon"], r["expected"]) for r in rows) == [
        (str(o1), "Good", "red"),
        (str(o4), "Partial", "green"),
    ]
    err = capsys.readouterr().err
    assert f"trait rubric {bad_json.id} ('Broken'): traits_json is not valid JSON" in err
    assert f"trait rubric {bad_entries.id} ('Partial'): trait 0 has no string 'key'" in err
    assert f"trait rubric {bad_entries.id} ('Partial'): trait 1 is not an object" in err
    assert (
        f"trait rubric {bad_entries.id} ('Partial'): trait 'n' has a non-string 'expected' "
        "['red', 'green']" in err
    )
    assert "WARNING: 2 verdicts left out of sampling: their rubric trait is unreadable" in err


def test_export_rubric_that_is_not_a_list_is_named(db, tmp_path, capsys):
    o1, o2 = _outputs(db, 2)
    good = _rubric(db, [{"key": "c", "trait_class": "color", "expected": "red"}])
    obj = _rubric(db, None, taxon="Obj", raw='{"key": "c"}')
    _verdict(db, o1, good, "c", "color", "absent")
    _verdict(db, o2, obj, "c", "color", "absent")
    db.commit()

    rows = _export(tmp_path)

    assert [r["output_id"] for r in rows] == [str(o1)]
    assert f"trait rubric {obj.id} ('Obj'): traits_json is not a list" in capsys.readouterr().err


def test_export_writes_utf8_whatever_the_locale(tmp_path):
    """The CSV was opened in the locale's encoding, so a taxon such as 'Musa × paradisiaca'
    raised UnicodeEncodeError under an ASCII (C/POSIX) locale and left a truncated file."""
    dbfile = tmp_path / "arena.db"
    file_engine = create_engine(f"sqlite:///{dbfile}")
    Base.metadata.create_all(file_engine)
    with Session(file_engine) as s:
        (o1,) = _outputs(s, 1)
        r = _rubric(
            s,
            [{"key": "c", "trait_class": "color", "expected": "róseo", "visual": "é"}],
            taxon="Musa × paradisiaca",
        )
        _verdict(s, o1, r, "c", "color", "absent")
        s.commit()
    file_engine.dispose()

    out = tmp_path / "labels.csv"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BIO3D_", "LC_", "LANG"))}
    env.update(
        BIO3D_DATA_DIR=str(tmp_path / "data"),
        BIO3D_DATABASE_URL=f"sqlite:///{dbfile}",
        LC_ALL="C",
        LANG="C",
        PYTHONUTF8="0",
        PYTHONCOERCECLOCALE="0",
        PYTHONIOENCODING="utf-8",
    )
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "calibration_labels.py"),
            "export",
            "--out",
            str(out),
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    rows = _read_csv(out)
    assert [(r["taxon"], r["expected"], r["visual"]) for r in rows] == [
        ("Musa × paradisiaca", "róseo", "é")
    ]


# ------------------------------------------------------------------------- ingest


def _write_labels(path, rows, encoding="utf-8"):
    with open(path, "w", newline="", encoding=encoding) as f:
        w = csv.DictWriter(f, fieldnames=cl.CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cl.CSV_FIELDS})


def _label(oid, key, cls, human):
    return {"output_id": oid, "trait_key": key, "trait_class": cls, "human_verdict": human}


def _calibration_db(db, n=20):
    """n outputs, one 'color' verdict each from the current judge (alternating so kappa is
    defined), plus one old-judge verdict ingest must not pair with."""
    oids = _outputs(db, n)
    r = _rubric(db, [{"key": "c", "trait_class": "color", "expected": "red"}])
    for i, oid in enumerate(oids):
        _verdict(db, oid, r, "c", "color", "present_correct" if i % 2 else "absent")
    _verdict(db, oids[0], r, "other", "color", "absent", model="old-judge")
    db.commit()
    return oids


def test_ingest_reads_a_csv_saved_with_a_bom(db, tmp_path, capsys):
    """Excel's 'CSV UTF-8' and many editors save with a byte-order mark; the file was read
    without stripping it, so the first header was '\\ufeffoutput_id' and ingest died with
    KeyError: 'output_id' on a correctly filled sheet."""
    oids = _calibration_db(db, n=2)
    rows = [_label(oids[0], "c", "color", "absent"), _label(oids[1], "c", "color", "absent")]
    plain = tmp_path / "plain.csv"
    bom = tmp_path / "bom.csv"
    _write_labels(plain, rows)
    _write_labels(bom, rows, encoding="utf-8-sig")
    assert bom.read_bytes().startswith(b"\xef\xbb\xbf")

    cl.main(["ingest", str(plain)])  # positive control
    from_plain = capsys.readouterr().out
    cl.main(["ingest", str(bom)])
    from_bom = capsys.readouterr().out

    assert "parsed 2 labels (0 blank rows skipped)" in from_plain
    assert from_bom == from_plain.replace(str(plain), str(bom))


def test_ingest_dry_run_previews_kappa_and_writes_nothing(db, tmp_path, capsys):
    oids = _calibration_db(db)
    rows = [
        _label(oid, "c", "color", "present_correct" if i % 2 else "absent")
        for i, oid in enumerate(oids)
    ]
    rows.append(_label(oids[0], "other", "color", "absent"))  # only the old judge saw this
    rows.append(_label(oids[1], "c", "color", ""))  # blank: skipped
    path = tmp_path / "filled.csv"
    _write_labels(path, rows)

    cl.main(["ingest", str(path)])

    out = capsys.readouterr().out
    assert "parsed 21 labels (1 blank rows skipped)" in out
    assert "  color            20   1.000  YES" in out
    assert "(1 labels had no matching stored verdict — ignored)" in out
    assert "DRY RUN — no DB writes." in out
    db.expire_all()
    assert db.execute(select(TraitCalibration)).scalars().all() == []
    assert db.execute(select(TraitScore)).scalars().all() == []


def test_ingest_commit_calibrates_and_rescores(db, tmp_path, capsys):
    oids = _calibration_db(db)
    path = tmp_path / "filled.csv"
    _write_labels(
        path,
        [
            _label(oid, "c", "color", "present_correct" if i % 2 else "absent")
            for i, oid in enumerate(oids)
        ],
    )

    cl.main(["ingest", str(path), "--commit"])

    out = capsys.readouterr().out
    assert f"COMMITTED: calibrated 1 classes, rescored {len(oids)} outputs." in out
    assert "accepted classes: ['color']" in out
    db.expire_all()
    (cal,) = db.execute(select(TraitCalibration)).scalars().all()
    assert (cal.trait_class, cal.kappa, cal.n, cal.accepted) == ("color", 1.0, 20, True)


def test_ingest_reports_scope_and_vlm_na_drops(db, tmp_path, capsys):
    oids = _outputs(db, 3)
    r = _rubric(
        db,
        [
            {"key": "habit", "trait_class": "habit", "expected": "erect"},
            {"key": "c", "trait_class": "color", "expected": "red"},
        ],
    )
    _verdict(db, oids[0], r, "habit", "habit", "absent")
    _verdict(db, oids[1], r, "c", "color", "not_assessable")
    _verdict(db, oids[2], r, "c", "color", "absent")
    for oid in oids:  # a single fruit: habit needs the whole plant, a bare "c" needs nothing
        db.add(ModelScope(output_id=oid, is_plant=True, parts_json='["fruit"]', judge_model=JM))
    db.commit()
    path = tmp_path / "filled.csv"
    _write_labels(
        path,
        [
            _label(oids[0], "habit", "habit", "absent"),
            _label(oids[1], "c", "color", "absent"),
            _label(oids[2], "c", "color", "absent"),
        ],
    )

    cl.main(["ingest", str(path)])

    out = capsys.readouterr().out
    assert "(1 pairs dropped: trait not assessable on the model's depicted scope" in out
    assert "(1 pairs dropped: VLM returned not_assessable" in out
    assert "  color             1   1.000  no" in out


def test_ingest_with_no_filled_rows_does_nothing(db, tmp_path, capsys, monkeypatch):
    path = tmp_path / "blank.csv"
    _write_labels(path, [_label(1, "c", "color", "")])
    monkeypatch.setattr(cl, "SessionLocal", lambda: pytest.fail("opened the DB"))

    cl.main(["ingest", str(path)])

    assert capsys.readouterr().out == f"no filled rows in {path} (1 blank) — nothing to do.\n"


def test_ingest_typo_aborts_before_the_db_is_opened(db, tmp_path, monkeypatch):
    path = tmp_path / "typo.csv"
    _write_labels(path, [_label(1, "c", "color", "presnt_correct")])
    monkeypatch.setattr(cl, "SessionLocal", lambda: pytest.fail("opened the DB"))

    with pytest.raises(
        ValueError, match=r"^invalid human_verdict 'presnt_correct' for output 1/c;"
    ):
        cl.main(["ingest", str(path)])


# ------------------------------------------------------------------------- argv


def test_main_requires_a_subcommand():
    with pytest.raises(SystemExit) as e:
        cl.main([])
    assert e.value.code == 2


def test_main_defaults(monkeypatch):
    p_export: dict = {}
    p_ingest: dict = {}
    monkeypatch.setattr(cl, "cmd_export", lambda a: p_export.update(vars(a)))
    monkeypatch.setattr(cl, "cmd_ingest", lambda a: p_ingest.update(vars(a)))
    cl.main(["export"])
    cl.main(["ingest", "x.csv"])
    assert {k: v for k, v in p_export.items() if k != "func"} == {
        "cmd": "export",
        "out": "calibration_labels.csv",
        "per_class": 25,
        "classes": None,
        "exclude_outputs": None,
        "seed": 20260630,
    }
    assert {k: v for k, v in p_ingest.items() if k != "func"} == {
        "cmd": "ingest",
        "csv": "x.csv",
        "commit": False,
    }
