"""Exact rows for `dgen_ab.ab_work`, which sorts each taxon of a D-Gen run into the cross-judge's
ab / repair / no-refinement buckets and resolves both GLB paths (#195).

The old test read two buckets and one common name off the shared test database. Each test here
gets a private in-memory database (foreign keys off, so a promoted round can point at an output
row that is gone, as a database another tool wrote can hold) and compares the whole returned list
with a literal. `ASSET_DIR` is pointed at a test directory of its own, distinct from the
`asset_dir` argument, so a best GLB resolved against the wrong root is seen.
"""

from __future__ import annotations

import os

import pytest

from app import config
from app.dgen_ab import ab_work
from app.models import DGenIteration, DGenRun
from tests._service_db import cat, close_db, fk_off, gen, new_db, out, task


@pytest.fixture
def db():
    session = new_db()
    fk_off(session)
    try:
        yield session
    finally:
        close_db(session)


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    store = tmp_path / "store"
    work = tmp_path / "work"
    (work / "dgen_baseline").mkdir(parents=True)
    monkeypatch.setattr(config, "ASSET_DIR", store)
    return store, work


def _run(db):
    r = DGenRun(model_id="m")
    db.add(r)
    db.flush()
    return r.id


def _output(db, asset_path):
    g = gen(db, f"g-{asset_path.replace('/', '-')}")
    return out(db, task(db, cat(db, f"c-{asset_path.replace('/', '-')}")), g, asset_path=asset_path)


def _it(db, run_id, taxon, rnd, *, best=False, output_id=None):
    db.add(
        DGenIteration(
            run_id=run_id,
            taxon=taxon,
            round=rnd,
            status="ok",
            is_best=best,
            output_id=output_id,
        )
    )
    db.flush()


def _baseline(work, run_id, slug):
    p = work / "dgen_baseline" / f"{run_id}_{slug}.glb"
    p.write_bytes(b"GLB")
    return str(p)


def test_every_bucket_and_path(db, dirs):
    store, work = dirs
    run = _run(db)
    other = _run(db)

    # Not promoted: skipped, and stored first so a skip that ended the scan would lose the rest
    _it(db, run, "Pinus sylvestris", 0)
    _baseline(work, run, "pinus_sylvestris")
    # Rosa: refined (round 2) and a baseline on disk -> ab
    rosa = _output(db, "best/rosa.glb")
    _it(db, run, "Rosa", 2, best=True, output_id=rosa.id)
    _it(db, run, "Rosa", 0)
    rosa_base = _baseline(work, run, "rosa")
    # Zea mays: best is round 0 -> no-refinement, even with a baseline on disk
    zea = _output(db, "best/zea.glb")
    _it(db, run, "Zea mays", 0, best=True, output_id=zea.id)
    zea_base = _baseline(work, run, "zea_mays")
    # Glycine max: refined, no baseline file -> repair
    soy = _output(db, "best/soy.glb")
    _it(db, run, "Glycine max", 0)
    _it(db, run, "Glycine max", 1, best=True, output_id=soy.id)
    # Unknown taxon: no common name -> the taxon stands in; a baseline for ANOTHER run is ignored
    unk = _output(db, "best/unk.glb")
    _it(db, run, "Foo bar", 3, best=True, output_id=unk.id)
    _baseline(work, other, "foo_bar")
    # Promoted without an output, promoted to a row that is gone -> skipped
    _it(db, run, "Boletus edulis", 1, best=True, output_id=None)
    _it(db, run, "Amanita muscaria", 1, best=True, output_id=99999)
    # Another run's rounds are not read
    _it(db, other, "Rosa", 1, best=True, output_id=rosa.id)
    _it(db, other, "Morchella esculenta", 1, best=True, output_id=zea.id)

    rows = sorted(ab_work(db, run, work), key=lambda r: r["taxon"])
    assert rows == [
        {
            "taxon": "Foo bar",
            "common": "Foo bar",
            "bucket": "repair",
            "best_glb": os.path.join(str(store), "best/unk.glb"),
            "baseline_glb": None,
            "best_round": 3,
        },
        {
            "taxon": "Glycine max",
            "common": "soybean",
            "bucket": "repair",
            "best_glb": os.path.join(str(store), "best/soy.glb"),
            "baseline_glb": None,
            "best_round": 1,
        },
        {
            "taxon": "Rosa",
            "common": "rose",
            "bucket": "ab",
            "best_glb": os.path.join(str(store), "best/rosa.glb"),
            "baseline_glb": rosa_base,
            "best_round": 2,
        },
        {
            "taxon": "Zea mays",
            "common": "maize (corn)",
            "bucket": "no-refinement",
            "best_glb": os.path.join(str(store), "best/zea.glb"),
            "baseline_glb": zea_base,
            "best_round": 0,
        },
    ]


def test_the_lowest_promoted_round_is_taken_when_two_are_flagged(db, dirs):
    store, work = dirs
    run = _run(db)
    first = _output(db, "best/r1.glb")
    second = _output(db, "best/r3.glb")
    _it(db, run, "Rosa", 3, best=True, output_id=second.id)
    _it(db, run, "Rosa", 1, best=True, output_id=first.id)
    base = _baseline(work, run, "rosa")
    assert ab_work(db, run, str(work)) == [
        {
            "taxon": "Rosa",
            "common": "rose",
            "bucket": "ab",
            "best_glb": os.path.join(str(store), "best/r1.glb"),
            "baseline_glb": base,
            "best_round": 1,
        }
    ]


def test_a_run_with_no_rounds_is_empty(db, dirs):
    _store, work = dirs
    assert ab_work(db, _run(db), work) == []
