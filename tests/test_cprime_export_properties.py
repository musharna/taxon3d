# tests/test_cprime_export_properties.py
"""Property tests for the Study C′ export's invariants, over generated corpora on a private
in-memory database (derandomized, like tests/test_property_fuzz.py).

- build_populations partitions the visible, non-gold corpus: each output lands in exactly one
  stratum or exactly one excluded counter, the `admitted` stratum is exactly what the gate admits,
  and an output nothing rejected is never counted as a completeness reject.
- export writes a self-consistent, blind, deterministic packet: every manifest row has its sheet
  (the bytes of its own output's sheet), the blind sheets carry no output id, the structural and
  sensitivity sheets are the subsets they claim, and the same seed writes the same bytes.
"""

from __future__ import annotations

import csv
import datetime as dt
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import config
from app.admissibility import Verdict, non_admitted_output_ids
from app.judge_render import contact_sheet_path
from app.models import Category, Completeness, Generator, ModelOutput, Task, TraitRubric
from app.structural import upsert_verdict
from scripts.paper import cprime_strata
from scripts.paper.cprime_export import (
    BLIND_FIELDS,
    MANIFEST_FIELDS,
    MESH_FIELDS,
    RUBRIC,
    _write_csv,
    build_populations,
    clean_taxon,
    export,
)
from tests._service_db import close_db, new_db

SETTINGS = settings(
    max_examples=40,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

STRUCTURAL = [
    None,
    "",
    "empty",
    "point_cloud",
    "degenerate_bbox",
    "too_small",
    "non_finite",
    "unreadable",
]
SEMANTIC = [None, "ok", "uncertain", "multiple", "sub_part", "not_the_organism"]
COMPLETENESS = [None, "complete", "partial-organism", "fragment", "isolated-organ"]

_output = st.fixed_dictionaries(
    {
        "task": st.integers(0, 2),
        "structural": st.sampled_from(STRUCTURAL),
        "semantic": st.sampled_from(SEMANTIC),
        "completeness": st.sampled_from(COMPLETENESS),
        "gold": st.booleans(),
        "hidden": st.booleans(),
    }
)
_corpus = st.lists(_output, max_size=14)


def _build(db, corpus: list[dict]) -> list[ModelOutput]:
    """Three tasks: two with an inventory-covered TraitRubric (completeness applies), one without
    (completeness does not apply, and its taxon falls back to the task title)."""
    cat = Category(slug="c", name="c")
    gen = Generator(slug="g", name="G", kind="model")
    db.add_all([cat, gen])
    db.flush()
    tasks = []
    for i, taxon in enumerate(["Zea mays", "Pinus sylvestris", None]):
        t = Task(category_id=cat.id, title=f"Taxon {i} — criterion", prompt="p")
        db.add(t)
        db.flush()
        if taxon:
            db.add(TraitRubric(taxon=taxon, task_id=t.id, traits_json="[]"))
        tasks.append(t)
    outs = []
    for spec in corpus:
        o = ModelOutput(
            task_id=tasks[spec["task"]].id,
            generator_id=gen.id,
            asset_path="pending",
            is_gold=spec["gold"],
            hidden_at=dt.datetime(2026, 1, 1) if spec["hidden"] else None,
        )
        db.add(o)
        db.flush()
        o.asset_path = f"meshes/{o.id}.glb"
        if spec["structural"] is not None:
            reason = spec["structural"]
            upsert_verdict(db, o.id, "structural", Verdict(not reason, reason), "structural-v2")
        if spec["semantic"] is not None:
            code = spec["semantic"]
            admit = code not in cprime_strata._SEMANTIC_REJECTS
            v = Verdict(admit, "" if admit else code, {"code": code})
            upsert_verdict(db, o.id, "semantic", v, "semantic-v2")
        if spec["completeness"] is not None:
            db.add(Completeness(output_id=o.id, category=spec["completeness"]))
        outs.append(o)
    db.commit()
    return outs


@SETTINGS
@given(_corpus)
def test_build_populations_partitions_the_visible_corpus(corpus):
    db = new_db()
    try:
        outs = _build(db, corpus)
        pops, info = build_populations(db)
        rejected = non_admitted_output_ids(db, rubric=RUBRIC)
    finally:
        close_db(db)
    visible = {o.id for o, s in zip(outs, corpus) if not s["gold"] and not s["hidden"]}
    spec = {o.id: s for o, s in zip(outs, corpus)}

    assert set(pops) == set(cprime_strata.STRATA)
    placed = [oid for ids in pops.values() for oid in ids]
    assert len(placed) == len(set(placed))  # no output in two strata
    assert set(placed) <= visible
    assert set(info) == set(placed) | {-1}
    counted = info[-1]
    assert all(n >= 0 for n in counted.values())
    assert len(placed) + sum(counted.values()) == len(visible)  # each output exactly once
    assert set(pops["admitted"]) == visible - rejected

    for stratum, ids in pops.items():
        for oid in ids:
            d = info[oid]
            assert d["admitted"] == (stratum == "admitted")
            assert d["asset_path"] == f"meshes/{oid}.glb"
            assert " — " not in d["taxon"]
            again = cprime_strata.assign_stratum(
                admitted=d["admitted"],
                structural_reason=d["structural_reason"],
                semantic_code=d["semantic_code"] or None,
                completeness_category=d["completeness_category"] or None,
            )
            assert again == stratum

    # A completeness reject must be one: an output can only be counted as such if completeness
    # rejected it and neither of the predicates that place an output in a stratum did.
    completeness_only_possible = sum(
        1
        for oid in visible
        if spec[oid]["completeness"] in config.POOL_EXCLUDED_COMPLETENESS_CATEGORIES
        and not spec[oid]["structural"]
        and spec[oid]["semantic"] not in cprime_strata._SEMANTIC_REJECTS
    )
    assert counted["excluded_completeness_only"] <= completeness_only_possible
    format_rejects = sum(
        1 for oid in visible if spec[oid]["structural"] in ("empty", "point_cloud")
    )
    assert counted["excluded_format"] == format_rejects
    other_rejects = sum(
        1 for oid in visible if spec[oid]["structural"] in ("too_small", "non_finite", "unreadable")
    )
    assert counted["excluded_structural_other"] == other_rejects


def _read(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        rows = list(r)
        return list(r.fieldnames or []), rows


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@SETTINGS
@given(
    corpus=_corpus.filter(lambda c: any(not s["gold"] and not s["hidden"] for s in c)),
    seed=st.integers(0, 2**31),
    target=st.integers(0, 4),
    calibration_n=st.integers(0, 6),
    sensitivity_n=st.integers(0, 6),
)
def test_export_packet_is_consistent_blind_and_deterministic(
    corpus, seed, target, calibration_n, sensitivity_n
):
    db = new_db()
    try:
        outs = _build(db, corpus)
        pops, _ = build_populations(db)
        if not any(pops.values()):
            return  # refused by assert_frame_nonempty; covered in test_cprime_export_edges.py
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            assets = tmp / "assets"
            for o in outs:
                p = assets / contact_sheet_path(o.id, "turntable")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(f"sheet of {o.id}".encode())
            kw = dict(
                seed=seed,
                asset_dir=assets,
                targets={s: target for s in cprime_strata.STRATA},
                calibration_n=calibration_n,
                sensitivity_n=sensitivity_n,
            )
            counts = export(db, tmp / "a", **kw)
            again = export(db, tmp / "b", **kw)
            a, b = _files(tmp / "a"), _files(tmp / "b")
            fields, manifest = _read(tmp / "a" / "manifest.csv")
            rater_fields, rater = _read(tmp / "a" / "rater_sheet.csv")
            calib_fields, calib = _read(tmp / "a" / "calibration_sheet.csv")
            struct_fields, struct = _read(tmp / "a" / "structural_sheet.csv")
            sens_fields, sens = _read(tmp / "a" / "sensitivity_sheet.csv")
    finally:
        close_db(db)

    assert again == counts and a == b  # same seed, same packet, byte for byte
    assert fields == MANIFEST_FIELDS
    assert rater_fields == calib_fields == BLIND_FIELDS
    assert struct_fields == sens_fields == MESH_FIELDS

    anon = [m["anon_id"] for m in manifest]
    assert anon == sorted(anon) and len(anon) == len(set(anon))
    oids = [int(m["output_id"]) for m in manifest]
    assert len(oids) == len(set(oids))
    assert all(oid in pops[m["stratum"]] for oid, m in zip(oids, manifest))
    main = [m for m in manifest if m["set"] == "main"]
    cal = [m for m in manifest if m["set"] == "calibration"]
    assert len(main) + len(cal) == len(manifest)
    assert all(0.0 < float(m["inclusion_prob"]) <= 1.0 for m in main)
    assert all(float(m["inclusion_prob"]) == 0.0 for m in cal)
    assert len(cal) <= calibration_n

    # every manifest row has its own output's sheet under its anon id, and no other file
    assert {k for k in a if k.startswith("sheets/")} == {f"sheets/{x}.png" for x in anon}
    for oid, x in zip(oids, anon):
        assert a[f"sheets/{x}.png"] == f"sheet of {oid}".encode()

    # blind sheets: exactly the rows of their set, in manifest order, nothing to unblind with
    for sheet, rows in ((rater, main), (calib, cal)):
        assert sheet == [
            {
                "anon_id": m["anon_id"],
                "taxon": m["taxon"],
                "sheet_file": f"{m['anon_id']}.png",
                "label": "",
                "note": "",
            }
            for m in rows
        ]
    assert [r["anon_id"] for r in struct] == [
        m["anon_id"] for m in main if m["stratum"].startswith("struct_")
    ]
    assert [r["anon_id"] for r in sens] == [m["anon_id"] for m in main][:sensitivity_n]
    by_anon = {m["anon_id"]: m for m in manifest}
    for r in struct + sens:
        assert r["mesh_file"] == str(assets / by_anon[r["anon_id"]]["asset_path"])

    assert counts["main"] == len(main)
    assert counts["calibration"] == len(cal)
    assert counts["structural"] == len(struct)
    assert counts["sensitivity"] == len(sens)
    assert counts["per_stratum"] == {
        s: sum(1 for m in main if m["stratum"] == s) for s in cprime_strata.STRATA
    }
    assert counts["population"] == {s: len(pops[s]) for s in cprime_strata.STRATA}
    assert all(
        counts["per_stratum"][s] == min(target, counts["population"][s])
        for s in cprime_strata.STRATA
    )


@settings(max_examples=300, derandomize=True, database=None)
@given(st.text())
def test_clean_taxon_is_idempotent_and_drops_only_the_criterion(name):
    got = clean_taxon(name)
    assert clean_taxon(got) == got
    assert " — " not in got
    assert got == got.strip()
    if " — " not in name:
        assert got == name.strip()
    else:
        assert got == name.split(" — ", 1)[0].strip()


_cell = st.one_of(st.none(), st.text(), st.integers())


@settings(max_examples=200, derandomize=True, database=None, deadline=None)
@given(
    fields=st.lists(
        st.text(min_size=1).filter(lambda s: s == s.strip()), min_size=1, max_size=4, unique=True
    ),
    rows=st.lists(st.dictionaries(st.text(), _cell, max_size=5), max_size=5),
)
def test_write_csv_round_trips_the_named_fields_only(fields, rows):
    """Each row is written as exactly `fields`: a missing key is an empty cell, a key outside
    `fields` is dropped, and any text (commas, quotes, newlines, unicode) reads back unchanged."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "x.csv"
        _write_csv(p, fields, rows)
        got_fields, got = _read(p)
    assert got_fields == fields
    want = [{f: "" if r.get(f) is None else str(r[f]) for f in fields} for r in rows]
    assert got == want
