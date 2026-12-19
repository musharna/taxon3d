"""Regression tests for the dataset export and the benchmark loader's provenance.

1. `dataset.build_preference_records` (the public /api/export.json payload) fetched each vote's
   outputs, generators, task and criterion with `db.get` and read attributes off the result, so one
   vote whose output row was gone raised AttributeError and took the route down, where every
   leaderboard scan skips that vote.
2. `benchmarks.register_benchmark_entry` kept an entry's source/license/attribution only in
   meta_json, so the ModelOutput row read source=bio3d-arena with no licence, and the release
   LICENSE (built from the row's columns) declared a third-party asset our own CC-BY-4.0 work.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest
from sqlalchemy import delete

from app import benchmarks, dataset, ingest
from app.models import ModelOutput
from app.molec_gen import build_molecule_sdf
from app.public_export import is_own_output
from tests import _service_db as sdb

# ------------------------------------------------------------------ build_preference_records


def _two_votes():
    db = sdb.new_db()
    t = sdb.task(db, sdb.cat(db, "plants"))
    c = sdb.crit(db)
    a, b, x = (sdb.out(db, t, sdb.gen(db, s)) for s in ("ga", "gb", "gx"))
    sdb.vote(db, a, b, c, "a")
    sdb.vote(db, a, x, c, "b", session="s2")
    db.commit()
    return db, x


def _pairs(db):
    return [
        (r["generator_a"], r["generator_b"]) for r in dataset.build_preference_records(db)["votes"]
    ]


def test_export_skips_a_vote_whose_output_row_is_gone():
    db, x = _two_votes()
    try:
        # Positive control: both votes export while every row they name exists.
        assert _pairs(db) == [("ga", "gb"), ("ga", "gx")]
        sdb.fk_off(db)
        db.execute(delete(ModelOutput).where(ModelOutput.id == x.id))
        db.commit()
        db.expire_all()
        assert _pairs(db) == [("ga", "gb")]
    finally:
        sdb.close_db(db)


def test_export_voted_at_carries_the_utc_offset():
    db, _x = _two_votes()
    try:
        votes = dataset.build_preference_records(db)["votes"]
        stamp = dt.datetime.fromisoformat(votes[0]["voted_at"])
        assert stamp.utcoffset() == dt.timedelta(0)
        assert stamp.replace(tzinfo=None) == sdb.T0  # the stored wall clock, unchanged
    finally:
        sdb.close_db(db)


# ------------------------------------------------------------------ register_benchmark_entry


@pytest.fixture
def bench_db():
    """A private in-memory database, so a dedup hit from another test cannot count here."""
    db = sdb.new_db()
    try:
        yield db
    finally:
        sdb.close_db(db)


def _manifest(tmp_path, **prov):
    (tmp_path / "assets").mkdir(exist_ok=True)
    build_molecule_sdf(1, tmp_path / "assets" / "lig.sdf")
    entry = {
        "task_slug": "bench-lig",
        "category": "molecules",
        "title": "Benchmark ligand",
        "prompt": "p",
        "generator_slug": "bench-native",
        "file": "assets/lig.sdf",
        "format": "sdf",
        **prov,
    }
    path = tmp_path / "m.json"
    path.write_text(json.dumps([entry]))
    return path


def _license_line(o: ModelOutput) -> str:
    rollup = dataset.license_rollup(
        [{"license": o.license, "attribution": o.attribution, "source": o.source}]
    )
    return dataset.render_license(rollup).splitlines()[-1]


def test_benchmark_provenance_lands_on_the_row_and_the_license(bench_db, tmp_path):
    manifest = _manifest(
        tmp_path,
        source="https://example.org/lig",
        license="CC-BY-4.0",
        attribution="Jane Doe",
    )
    summary = benchmarks.load_benchmarks(bench_db, manifest, tmp_path)
    assert (summary["outputs"], summary["failed"]) == (1, [])
    o = bench_db.query(ModelOutput).filter(ModelOutput.title.like("Benchmark ligand%")).one()
    assert (o.source, o.license, o.attribution) == (
        "https://example.org/lig",
        "CC-BY-4.0",
        "Jane Doe",
    )
    assert json.loads(o.meta_json)["attribution"] == "Jane Doe"  # still in meta_json too
    assert not is_own_output(o.source)
    assert _license_line(o) == "- CC-BY-4.0 | Jane Doe | https://example.org/lig"


def test_benchmark_entry_without_provenance_keeps_the_column_defaults(bench_db, tmp_path):
    # Positive control: an entry that states no provenance registers as before.
    summary = benchmarks.load_benchmarks(bench_db, _manifest(tmp_path), tmp_path)
    assert (summary["outputs"], summary["failed"]) == (1, [])
    o = bench_db.query(ModelOutput).filter(ModelOutput.title.like("Benchmark ligand%")).one()
    assert (o.source, o.license, o.attribution) == ("bio3d-arena", None, None)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source", "x" * (ModelOutput.__table__.c.source.type.length + 1)),
        ("license", "x" * (ModelOutput.__table__.c.license.type.length + 1)),
        ("attribution", "x" * (ModelOutput.__table__.c.attribution.type.length + 1)),
        ("license", 4),
    ],
)
def test_benchmark_provenance_the_column_cannot_hold_fails_that_entry(
    bench_db, tmp_path, field, value
):
    # Postgres refuses an over-long VARCHAR at flush, which load_benchmarks does not catch; a
    # non-string is no licence. Either is the entry's own IngestError, not a truncated licence.
    summary = benchmarks.load_benchmarks(bench_db, _manifest(tmp_path, **{field: value}), tmp_path)
    assert summary["outputs"] == 0
    assert [f["index"] for f in summary["failed"]] == [0]
    assert repr(field) in summary["failed"][0]["error"]
    with pytest.raises(ingest.IngestError):
        benchmarks._provenance({field: value})


def test_benchmark_provenance_at_the_column_width_is_kept(bench_db, tmp_path):
    # Positive control for the bound: exactly the column width is accepted, untruncated.
    width = ModelOutput.__table__.c.attribution.type.length
    summary = benchmarks.load_benchmarks(
        bench_db, _manifest(tmp_path, attribution="y" * width), tmp_path
    )
    assert (summary["outputs"], summary["failed"]) == (1, [])
    o = bench_db.query(ModelOutput).filter(ModelOutput.title.like("Benchmark ligand%")).one()
    assert o.attribution == "y" * width
