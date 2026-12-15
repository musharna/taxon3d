"""Serialization round-trips: data written by one function and read back by another.

Covers the CSV hand-offs a human edits in between (Study C' rater sheets, Mode-C calibration
labels, the browser labeler's store), the repo `.env`, the public bundle's rows.json
(export_public -> import_public), the LOD stamp on `meta_json`, and the `/api/outputs` JSON echo.
Each value is written, read back and compared with a literal, with unicode, None, NaN, quoting
and nested values. Every database is a private in-memory or tmp_path SQLite file; no network,
subprocess, Blender or GPU call is made.

A strict xfail is a reproduced bug: it fails on the current code and will flip to XPASS (and
fail the run) once the bug is fixed, so the marker must come off with the fix.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app import envfile
from app.models import Base, Category, Criterion, Generator, ModelOutput, Rating, Task
from app.storage import LocalStorageBackend
from scripts import calibration_labels, label_server
from scripts.export_public import _row_to_dict, _stamp_lod
from scripts.import_public import import_bundle
from scripts.paper import cprime_export, cprime_ingest

BOM = "﻿"

# A taxon that exercises every CSV hazard at once: non-ASCII (×, é), the delimiter, a quote
# character, and an embedded newline.
HARD_TAXON = 'Mentha × piperita, "Café" form\nsecond line'


def _read_csv(path: Path) -> list[dict]:
    """Read a CSV exactly as the repo's readers do (`newline=""`, the default UTF-8 locale)."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write_text(path: Path, text: str) -> Path:
    path.write_bytes(text.encode("utf-8"))
    return path


def _strict_json(text: str):
    """json.loads that refuses NaN/Infinity, as every non-Python JSON reader does."""

    def _refuse(token):
        raise ValueError(f"non-standard JSON constant {token}")

    return json.loads(text, parse_constant=_refuse)


# ----------------------------------------------------------------- Study C' manifest + labels


def test_cprime_manifest_csv_round_trip_keeps_unicode_quotes_newlines_and_none(tmp_path):
    """cprime_export._write_csv -> csv.DictReader (as cprime_ingest.main reads manifest.csv)."""
    rows = [
        {
            "anon_id": "c001",
            "output_id": 17,
            "stratum": "novel_multiple",
            "inclusion_prob": f"{3 / 7:.6f}",
            "set": "main",
            "task_id": 4,
            "taxon": HARD_TAXON,
            "asset_path": "uploads/ä b.glb",
            "structural_reason": "",
            "semantic_code": None,  # a missing code must come back as "", not "None"
            "completeness_category": "whole-organism",
            "admitted": False,  # not a manifest field: must not be written
        },
        {
            "anon_id": "c002",
            "output_id": 18,
            "stratum": "admitted",
            "inclusion_prob": "0.000000",
            "set": "calibration",
            # task_id, taxon, ... absent: written as empty cells
        },
    ]
    path = tmp_path / "manifest.csv"
    cprime_export._write_csv(path, cprime_export.MANIFEST_FIELDS, rows)

    back = _read_csv(path)
    assert back == [
        {
            "anon_id": "c001",
            "output_id": "17",
            "stratum": "novel_multiple",
            "inclusion_prob": "0.428571",
            "set": "main",
            "task_id": "4",
            "taxon": HARD_TAXON,
            "asset_path": "uploads/ä b.glb",
            "structural_reason": "",
            "semantic_code": "",
            "completeness_category": "whole-organism",
        },
        {
            "anon_id": "c002",
            "output_id": "18",
            "stratum": "admitted",
            "inclusion_prob": "0.000000",
            "set": "calibration",
            "task_id": "",
            "taxon": "",
            "asset_path": "",
            "structural_reason": "",
            "semantic_code": "",
            "completeness_category": "",
        },
    ]
    # positive control: the read-back manifest drives the estimator, and the calibration row
    # (inclusion_prob 0) is excluded from the main counts.
    res = cprime_ingest.estimate(back, {"c001": {"label": "multiple"}}, {}, {})
    assert (res["n_main"], res["n_calibration"]) == (1, 1)
    assert res["per_stratum"]["novel_multiple"]["labelled"] == 1
    assert res["per_stratum"]["novel_multiple"]["inadmissible"] == 1


def test_cprime_read_labels_round_trip_with_quoted_notes(tmp_path):
    """A rater sheet written like the export writes it, filled in, read by read_labels."""
    sheet = tmp_path / "labels_r1.csv"
    cprime_export._write_csv(
        sheet,
        cprime_export.BLIND_FIELDS,
        [
            {"anon_id": "c001", "taxon": HARD_TAXON, "sheet_file": "c001.png", "label": " OK "},
            {
                "anon_id": "c002",
                "taxon": "Zea mays",
                "sheet_file": "c002.png",
                "label": "Not_The_Organism",
                "note": 'a "leaf", only,\nno stem',
            },
        ],
    )
    assert cprime_ingest.read_labels(sheet) == {"c001": "ok", "c002": "not_the_organism"}

    # negative control: an unknown code is refused, naming the CSV line it sits on
    bad = _write_text(tmp_path / "bad.csv", "anon_id,label\nc001,ok\nc002,maybe\n")
    with pytest.raises(ValueError, match=r"bad\.csv:3 anon_id=c002 has label 'maybe'"):
        cprime_ingest.read_labels(bad)


def test_cprime_read_labels_plain_utf8_control(tmp_path):
    p = _write_text(tmp_path / "r.csv", "anon_id,label,note\nc001,ok,Café ×\nc002,multiple,\n")
    assert cprime_ingest.read_labels(p) == {"c001": "ok", "c002": "multiple"}


@pytest.mark.xfail(
    strict=True,
    reason="cprime_ingest.read_labels opens rater CSVs without utf-8-sig: a BOM-prefixed "
    "(Excel 'CSV UTF-8') sheet raises KeyError 'anon_id'",
)
def test_cprime_read_labels_accepts_a_utf8_bom(tmp_path):
    plain = _write_text(tmp_path / "plain.csv", "anon_id,label\nc001,ok\n")
    assert cprime_ingest.read_labels(plain) == {"c001": "ok"}  # positive control
    bom = _write_text(tmp_path / "excel.csv", BOM + "anon_id,label\nc001,ok\n")
    assert cprime_ingest.read_labels(bom) == {"c001": "ok"}


def _manifest_main(stratum: str, k: int, population: int) -> list[dict]:
    """k main-set manifest rows for one stratum as export writes them (6-decimal prob)."""
    p = f"{k / population:.6f}"
    return [
        {"anon_id": f"{stratum[:3]}{i}", "set": "main", "stratum": stratum, "inclusion_prob": p}
        for i in range(k)
    ]


def test_cprime_population_estimate_divisible_control():
    rows = _manifest_main("novel_multiple", 3, 6)
    res = cprime_ingest.estimate(rows, {}, {}, {})
    assert res["per_stratum"]["novel_multiple"]["population_est"] == 6
    assert res["per_stratum"]["novel_multiple"]["sampled"] == 3


@pytest.mark.xfail(
    strict=True,
    reason="cprime_ingest.estimate rebuilds a stratum's population as round(1/p)*k from the "
    "manifest, so any N not divisible by k is misreported (N=7, k=3 -> 6)",
)
def test_cprime_population_estimate_survives_the_manifest_for_any_n():
    control = cprime_ingest.estimate(_manifest_main("novel_multiple", 3, 6), {}, {}, {})
    assert control["per_stratum"]["novel_multiple"]["population_est"] == 6

    rows = _manifest_main("novel_multiple", 3, 7) + _manifest_main("novel_sub_part", 4, 10)
    res = cprime_ingest.estimate(rows, {}, {}, {})
    assert res["per_stratum"]["novel_multiple"]["population_est"] == 7
    assert res["per_stratum"]["novel_sub_part"]["population_est"] == 10


# ------------------------------------------------------- Mode-C calibration labels CSV


class _FakeSession:
    def close(self):
        pass


class _ReachedDB(Exception):
    """Raised by a stand-in SessionLocal: parsing finished and the ingest went for the DB."""


def _no_db():
    raise _ReachedDB


def test_calibration_export_then_parse_round_trip(tmp_path, monkeypatch, capsys):
    verdict_rows = [
        {
            "output_id": 12,
            "trait_key": "leaf_shape",
            "trait_class": "shape",
            "taxon": HARD_TAXON,
            "expected": 'ovate, "acuminate" tip',
            "visual": "leaf\noutline",
            "contact_sheet": "/x/renders/12_multi4.png",
            "vlm_verdict": "present_correct",
        },
        {
            "output_id": 13,
            "trait_key": "petal_count",
            "trait_class": "count",
            "taxon": "Rosa × hybrida",
            "expected": "5",
            "visual": "",
            "contact_sheet": "/x/renders/13_multi4.png",
            "vlm_verdict": "absent",
        },
    ]
    monkeypatch.setattr(calibration_labels, "_verdict_rows", lambda db: verdict_rows)
    monkeypatch.setattr(calibration_labels, "SessionLocal", _FakeSession)
    out = tmp_path / "labels.csv"
    calibration_labels.cmd_export(
        argparse.Namespace(out=str(out), per_class=25, classes=None, exclude_outputs=None, seed=1)
    )
    assert "wrote 2 blind rows" in capsys.readouterr().out

    back = sorted(_read_csv(out), key=lambda r: r["output_id"])
    assert back == [
        {
            "output_id": "12",
            "trait_key": "leaf_shape",
            "trait_class": "shape",
            "taxon": HARD_TAXON,
            "expected": 'ovate, "acuminate" tip',
            "visual": "leaf\noutline",
            "contact_sheet": "/x/renders/12_multi4.png",
            "human_verdict": "",  # blind: the VLM verdict is never written
        },
        {
            "output_id": "13",
            "trait_key": "petal_count",
            "trait_class": "count",
            "taxon": "Rosa × hybrida",
            "expected": "5",
            "visual": "",
            "contact_sheet": "/x/renders/13_multi4.png",
            "human_verdict": "",
        },
    ]
    assert "present_correct" not in out.read_text(encoding="utf-8")

    # A human fills one row; the other stays blank and is skipped.
    back[0]["human_verdict"] = " Present_Wrong "
    assert calibration_labels.parse_label_rows(back) == (
        [(12, "leaf_shape", "shape", "present_wrong")],
        1,
    )


def _labels_csv(text_prefix: str) -> str:
    return text_prefix + (
        "output_id,trait_key,trait_class,taxon,expected,visual,contact_sheet,human_verdict\n"
        "12,leaf_shape,shape,Zea mays,ovate,,/x.png,absent\n"
    )


def test_calibration_ingest_plain_utf8_control(tmp_path, monkeypatch, capsys):
    p = _write_text(tmp_path / "filled.csv", _labels_csv(""))
    monkeypatch.setattr(calibration_labels, "SessionLocal", _no_db)
    with pytest.raises(_ReachedDB):
        calibration_labels.cmd_ingest(argparse.Namespace(csv=str(p), commit=False))
    assert "parsed 1 labels (0 blank rows skipped)" in capsys.readouterr().out


@pytest.mark.xfail(
    strict=True,
    reason="calibration_labels.cmd_ingest reads the filled CSV without utf-8-sig: a BOM-prefixed "
    "sheet raises KeyError 'output_id' in parse_label_rows",
)
def test_calibration_ingest_accepts_a_utf8_bom(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(calibration_labels, "SessionLocal", _no_db)
    plain = _write_text(tmp_path / "plain.csv", _labels_csv(""))
    with pytest.raises(_ReachedDB):  # positive control
        calibration_labels.cmd_ingest(argparse.Namespace(csv=str(plain), commit=False))
    bom = _write_text(tmp_path / "excel.csv", _labels_csv(BOM))
    with pytest.raises(_ReachedDB):
        calibration_labels.cmd_ingest(argparse.Namespace(csv=str(bom), commit=False))
    assert capsys.readouterr().out.count("parsed 1 labels (0 blank rows skipped)") == 2


# ------------------------------------------------------------ label_server store CSV

_SAMPLE_ROWS = [
    {
        "output_id": 7,
        "trait_key": "habit",
        "trait_class": "form",
        "taxon": HARD_TAXON,
        "expected": "erect, branched",
        "contact_sheet": "/s/7.png",
    },
    {
        "output_id": 8,
        "trait_key": "fruit",
        "trait_class": "organ",
        "taxon": "Solanum lycopersicum",
        "expected": "berry",
        "contact_sheet": "/s/8.png",
    },
    {
        "output_id": 9,
        "trait_key": "habit",
        "trait_class": "form",
        "taxon": "Pinus",
        "expected": "tree",
        "contact_sheet": "/s/9.png",
    },
]


def test_label_store_round_trip_and_ingest_reads_it(tmp_path):
    store_csv = tmp_path / "store.csv"
    store = {
        (7, "habit"): {"human_verdict": "present_correct", "note": 'looks "erect",\nmostly ✓'},
        (9, "habit"): {"human_verdict": "absent", "note": ""},
    }
    label_server.write_store(store_csv, _SAMPLE_ROWS, store)

    assert label_server.load_store(store_csv) == store
    # Only labelled rows are written, in sample order, with the full sample columns.
    rows = _read_csv(store_csv)
    assert [(r["output_id"], r["taxon"]) for r in rows] == [("7", HARD_TAXON), ("9", "Pinus")]
    # ... so calibration_labels ingest consumes the store unchanged (the docstring's promise).
    assert calibration_labels.parse_label_rows(rows) == (
        [(7, "habit", "form", "present_correct"), (9, "habit", "form", "absent")],
        0,
    )
    # positive control: a missing store reads as empty, and nothing labelled writes only a header
    assert label_server.load_store(tmp_path / "none.csv") == {}
    label_server.write_store(tmp_path / "empty.csv", _SAMPLE_ROWS, {})
    assert (tmp_path / "empty.csv").read_bytes() == (
        ",".join(label_server.STORE_FIELDS).encode() + b"\r\n"
    )


def _seed_csv(prefix: str) -> str:
    return prefix + "output_id,trait_key,human_verdict,note\n8,fruit,Absent,desk copy\n"


def test_label_merge_seed_plain_utf8_control(tmp_path):
    seed = _write_text(tmp_path / "seed.csv", _seed_csv(""))
    store: dict = {}
    assert label_server.merge_seed(store, seed, _SAMPLE_ROWS) == 1
    assert store == {(8, "fruit"): {"human_verdict": "absent", "note": "desk copy"}}


@pytest.mark.xfail(
    strict=True,
    reason="label_server.merge_seed reads the desktop seed CSV without utf-8-sig: a BOM-prefixed "
    "copy raises KeyError 'output_id'",
)
def test_label_merge_seed_accepts_a_utf8_bom(tmp_path):
    control: dict = {}
    plain = _write_text(tmp_path / "plain.csv", _seed_csv(""))
    assert label_server.merge_seed(control, plain, _SAMPLE_ROWS) == 1  # positive control
    store: dict = {}
    seed = _write_text(tmp_path / "seed.csv", _seed_csv(BOM))
    assert label_server.merge_seed(store, seed, _SAMPLE_ROWS) == 1
    assert store == {(8, "fruit"): {"human_verdict": "absent", "note": "desk copy"}}


# --------------------------------------------------------------------------- .env


def test_env_file_plain_utf8_round_trip(tmp_path):
    _write_text(tmp_path / ".env", "OPENROUTER_API_KEY='sk-é'\nexport B=\"2 3\"\n")
    environ: dict[str, str] = {}
    assert envfile.load_env_file(tmp_path, environ) == ["OPENROUTER_API_KEY", "B"]
    assert environ == {"OPENROUTER_API_KEY": "sk-é", "B": "2 3"}


@pytest.mark.xfail(
    strict=True,
    reason="envfile reads .env with encoding='utf-8', not 'utf-8-sig': a BOM-prefixed .env "
    "loads its first key as '\\ufeffKEY', so that key is silently missing",
)
def test_env_file_with_a_utf8_bom_loads_its_first_key(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    _write_text(plain / ".env", "OPENROUTER_API_KEY=k\nB=2\n")
    control: dict[str, str] = {}
    envfile.load_env_file(plain, control)
    assert control == {"OPENROUTER_API_KEY": "k", "B": "2"}  # positive control

    _write_text(tmp_path / ".env", BOM + "OPENROUTER_API_KEY=k\nB=2\n")
    environ: dict[str, str] = {}
    envfile.load_env_file(tmp_path, environ)
    assert environ == {"OPENROUTER_API_KEY": "k", "B": "2"}


# ------------------------------------------- public bundle rows.json (export -> import)

_T_CREATED = dt.datetime(2026, 3, 4, 5, 6, 7, 891011)
_T_HIDDEN = dt.datetime(2026, 7, 8, 9, 10, 11, 1)
_META = {
    "name": "Café × 🌿",
    "nested": {"list": [1, 2.5, None, True, 'q"uote'], "empty": {}},
    "sha256": "ab" * 32,
}


def _source_rows(db: Session) -> None:
    cat = Category(id=3, slug="plants", name="Plantae — ✿", description='a "quoted"\nline')
    crit = Criterion(id=2, slug="overall", name="Overall")
    gen = Generator(id=5, slug="lpy", name="L-Py", description="", paradigm="")
    db.add_all([cat, crit, gen])
    db.flush()
    task = Task(
        id=11,
        category_id=3,
        title="Mentha × piperita",
        prompt='peppermint,\n"whole plant"',
        criteria_note="",
        reference_asset_id=None,
        active=True,
        created=_T_CREATED,
    )
    db.add(task)
    db.flush()
    db.add_all(
        [
            ModelOutput(
                id=21,
                task_id=11,
                generator_id=5,
                title="Ä output",
                asset_path="lpy/ä.glb",
                meta_json=json.dumps(_META, ensure_ascii=False),
                is_gold=False,
                created=_T_CREATED,
                source="procedural:lpy",
                license=None,
                attribution=None,
                external_url=None,
                hidden_at=_T_HIDDEN,
            ),
            ModelOutput(
                id=22,
                task_id=11,
                generator_id=5,
                title="",
                asset_path="lpy/b.glb",
                meta_json="{}",
                is_gold=True,
                created=_T_CREATED,
                source="found:sketchfab",
                license="CC-BY-4.0",
                attribution="Jane Doe (Sketchfab)",
                external_url="https://example.org/m?a=1&b=é",
                hidden_at=None,
            ),
            Rating(
                id=31,
                generator_id=5,
                category_id=None,
                criterion_id=2,
                elo=0.1 + 0.2,  # 0.30000000000000004 must survive exactly
                bt_score=1012.123456789012,
                bt_lower=-1e-300,
                bt_upper=1e300,
                n_games=7,
                updated=_T_HIDDEN,
            ),
        ]
    )
    db.flush()


def _export_tables(db: Session) -> dict[str, list[dict]]:
    models = (Category, Criterion, Generator, Task, ModelOutput, Rating)
    return {
        m.__tablename__: [_row_to_dict(r) for r in db.execute(select(m).order_by(m.id)).scalars()]
        for m in models
    }


def test_public_bundle_rows_round_trip_exactly_through_import_bundle(tmp_path):
    src_engine = create_engine("sqlite://")
    Base.metadata.create_all(src_engine)
    with Session(src_engine) as src:
        _source_rows(src)
        src.commit()
        exported = _export_tables(src)

    # The bundle as export_bundle writes it: rows.json bytes + their sha256 in manifest.json.
    bundle = tmp_path / "bundle"
    (bundle / "assets").mkdir(parents=True)
    (bundle / "gt").mkdir()
    rows_bytes = json.dumps(exported, indent=0, sort_keys=True).encode()
    (bundle / "rows.json").write_bytes(rows_bytes)
    (bundle / "manifest.json").write_text(
        json.dumps({"version": 1, "sha256": hashlib.sha256(rows_bytes).hexdigest()})
    )

    dst_url = f"sqlite:///{tmp_path / 'public.db'}"
    counts = import_bundle(bundle, database_url=dst_url, storage=LocalStorageBackend(tmp_path))
    assert (counts["category"], counts["task"], counts["model_output"], counts["rating"]) == (
        1,
        1,
        2,
        1,
    )

    dst_engine = create_engine(dst_url)
    with Session(dst_engine) as dst:
        assert _export_tables(dst) == exported
        out = dst.get(ModelOutput, 21)
        assert json.loads(out.meta_json) == _META
        assert out.hidden_at == _T_HIDDEN
        assert out.license is None
        assert dst.get(ModelOutput, 22).hidden_at is None
        assert dst.get(Task, 11).created == _T_CREATED
        rating = dst.get(Rating, 31)
        assert (rating.elo, rating.bt_lower, rating.bt_upper, rating.category_id) == (
            0.30000000000000004,
            -1e-300,
            1e300,
            None,
        )
    # positive control on the literal: the exported dict really carries the ISO strings
    assert exported["model_output"][0]["hidden_at"] == "2026-07-08T09:10:11.000001"
    assert exported["model_output"][1]["hidden_at"] is None
    src_engine.dispose()
    dst_engine.dispose()


# ----------------------------------------------------------- LOD stamp on meta_json


def test_stamp_lod_keeps_every_existing_meta_value():
    row = {"id": 4242, "meta_json": json.dumps(_META)}
    _stamp_lod(row)
    assert json.loads(row["meta_json"]) == {**_META, "lod": True}
    # positive control: an empty object gets just the flag
    empty = {"id": 4243, "meta_json": "{}"}
    _stamp_lod(empty)
    assert json.loads(empty["meta_json"]) == {"lod": True}


@pytest.mark.xfail(
    strict=True,
    reason="export_public._stamp_lod reads unparseable meta_json as {} and writes back "
    '{"lod": true}, silently discarding the row\'s stored provenance in the bundle',
)
def test_stamp_lod_refuses_unparseable_meta_instead_of_overwriting_it():
    ok = {"id": 4243, "meta_json": '{"sha256": "x"}'}
    _stamp_lod(ok)
    assert json.loads(ok["meta_json"]) == {"sha256": "x", "lod": True}  # positive control
    row = {"id": 4242, "meta_json": '{"sha256": "x", truncated'}
    with pytest.raises(ValueError, match="4242"):
        _stamp_lod(row)


@pytest.mark.xfail(
    strict=True,
    reason="export_public._stamp_lod crashes with a bare TypeError naming no row when "
    "meta_json is a JSON array or string",
)
@pytest.mark.parametrize("meta_json", ["[1]", '"x"'])
def test_stamp_lod_names_the_row_when_meta_is_not_an_object(meta_json):
    ok = {"id": 4243, "meta_json": "{}"}
    _stamp_lod(ok)
    assert ok["meta_json"] == '{"lod": true}'  # positive control
    with pytest.raises(ValueError, match="4242"):
        _stamp_lod({"id": 4242, "meta_json": meta_json})


# ----------------------------------------------------------- /api/outputs meta echo


@pytest.fixture
def private_api(tmp_path):
    """The real app against a private in-memory DB holding one task, plus a valid GLB."""
    from fastapi.testclient import TestClient

    from app.assets_gen import build_asset
    from app.database import get_db
    from app.main import app

    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    make = sessionmaker(bind=engine)
    with make() as s:
        s.add(Category(id=1, slug="audit-ser", name="Audit"))
        s.add(Task(id=1, category_id=1, title="Zea mays", prompt="p"))
        s.commit()

    def _db():
        s = make()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = _db
    glb = tmp_path / "f.glb"
    build_asset("flower", 1, glb)
    try:
        yield TestClient(app, raise_server_exceptions=False), make, glb.read_bytes()
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def _post_output(client, slug: str, meta: str, glb: bytes):
    return client.post(
        "/api/outputs",
        data={"task_id": "1", "generator_slug": slug, "meta": meta},
        files={"file": ("a.glb", glb, "model/gltf-binary")},
        headers={"X-Admin-Token": "test-token"},
    )


def test_api_outputs_meta_round_trips_unicode_and_nesting(private_api):
    client, make, glb = private_api
    meta = {"name": "Café × 🌿", "nested": {"a": [1, None, 2.5]}, "seed": 7}
    r = _post_output(client, "audit-ser-ok", json.dumps(meta), glb)
    assert r.status_code == 200
    body = r.json()
    assert {k: body["meta"][k] for k in meta} == meta
    with make() as s:
        stored = _strict_json(s.get(ModelOutput, body["id"]).meta_json)
    assert {k: stored[k] for k in meta} == meta
    assert stored["sha256"] == hashlib.sha256(glb).hexdigest()


@pytest.mark.xfail(
    strict=True,
    reason="routes/research._parse_meta accepts NaN/Infinity: /api/outputs commits the output "
    "with non-standard JSON in meta_json, then answers 500 rendering the echo",
)
def test_api_outputs_never_stores_nan_or_answers_500_after_committing(private_api):
    client, make, glb = private_api
    ok = _post_output(client, "audit-ser-ctl", '{"seed": 1}', glb)
    assert ok.status_code == 200  # positive control

    r = _post_output(client, "audit-ser-nan", '{"loss": NaN}', glb)
    assert r.status_code in (200, 400), r.status_code
    with make() as s:
        for o in s.execute(select(ModelOutput)).scalars():
            meta = _strict_json(o.meta_json)
            assert not any(isinstance(v, float) and math.isnan(v) for v in meta.values())
