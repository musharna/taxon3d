"""Property and table-driven tests for app.seed's invariants.

- `_seed_int` is a pure, 31-bit, process-independent function of the joined parts.
- Every subject seeder is idempotent in any interleaving: running any sequence of them leaves
  exactly the rows one run of each leaves, and the counts they return add up to what exists.
- `synth_task_for_slug` resolves only the four synthetic-plant slugs, and only once seeded.
- The bundled-benchmark loader loads exactly the good entries of any mix of good and bad ones
  and names exactly the bad ones, leaving no row behind for them.
- `seed_all` builds the same corpus on every fresh database and is a no-op once seeded.

Private in-memory or tmp-file SQLite only; local storage under the suite's temp ASSET_DIR; no
network, subprocess or GPU.
"""

from __future__ import annotations

import json
import tempfile
import zlib
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app import seed
from app.assets_gen import build_asset
from app.models import (
    Admissibility,
    Base,
    Category,
    Criterion,
    Generator,
    GoldPair,
    ModelOutput,
    Rating,
    ReconTask,
    Task,
)

_SETTINGS = settings(
    max_examples=25,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)


def _mem_session() -> Session:
    eng = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )

    @event.listens_for(eng, "connect")
    def _fk_on(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(eng)
    return sessionmaker(bind=eng, autoflush=False, expire_on_commit=False)()


def _snapshot(db: Session) -> dict:
    """Every row the subject seeders write, by natural key (ids excluded)."""
    cats = {c.id: c.slug for c in db.execute(select(Category)).scalars()}
    return {
        "categories": sorted(cats.values()),
        "tasks": sorted(
            (cats[t.category_id], t.title, t.prompt) for t in db.execute(select(Task)).scalars()
        ),
        "criteria": sorted(db.execute(select(Criterion.slug)).scalars()),
        "generators": sorted(
            (g.slug, g.name, g.kind) for g in db.execute(select(Generator)).scalars()
        ),
        "recon": sorted(
            (r.species_slug, r.species_name, db.get(Task, r.task_id).title)
            for r in db.execute(select(ReconTask)).scalars()
        ),
    }


# --- _seed_int ----------------------------------------------------------------------------


@given(st.lists(st.text(max_size=40), max_size=6))
@_SETTINGS
def test_seed_int_is_a_31_bit_function_of_the_joined_parts(parts):
    got = seed._seed_int(*parts)
    assert isinstance(got, int)
    assert 0 <= got < 2**31
    assert got == seed._seed_int(*parts)  # no hash randomization, no state
    assert got == seed._seed_int("|".join(parts))  # only the joined string matters
    assert got == zlib.crc32("|".join(parts).encode("utf-8")) & 0x7FFFFFFF


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        # Pinned: a change here regenerates every seeded GLB and every gold pair's good asset.
        (("rose-bloom", "gen-alpha"), 109737119),
        (("gold-good", "plant-cell"), 826428521),
        ((), 0),
        (("",), 0),
    ],
)
def test_seed_int_known_values(parts, expected):
    assert seed._seed_int(*parts) == expected


# --- subject seeders: idempotent in any order ---------------------------------------------

_SEEDERS = {
    "recon": seed.seed_recon_benchmark,
    "synth": seed.seed_synthetic_plants,
    "volumetric": seed.seed_volumetric_subjects,
    "rose": seed.seed_rose_subject,
    "soybean": seed.seed_soybean_subject,
    "animals": seed.seed_animal_subjects,
}


def _single_run(names) -> dict:
    db = _mem_session()
    for name in dict.fromkeys(names):
        _SEEDERS[name](db)
    db.commit()
    return _snapshot(db)


@given(st.lists(st.sampled_from(sorted(_SEEDERS)), min_size=1, max_size=10))
@_SETTINGS
def test_any_sequence_of_seeders_leaves_what_one_run_of_each_leaves(names):
    db = _mem_session()
    created = {"volumetric": 0, "rose": 0, "soybean": 0, "animals": 0}
    for name in names:
        result = _SEEDERS[name](db)
        if name in created:
            created[name] += result["subjects"]
        elif name == "recon":
            assert result == {"tasks": 4, "generators": 3}
        else:
            assert result == {"tasks": 4, "generators": 1}
    db.commit()
    snap = _snapshot(db)
    assert snap == _single_run(names)

    # The created counts add up to what is there: each seeder creates its subjects once.
    expected_created = {
        "volumetric": len(seed.VOLUMETRIC_SUBJECTS),
        "rose": 1,
        "soybean": 1,
        "animals": len(seed.ANIMAL_SUBJECTS),
    }
    for name, n in created.items():
        assert n == (expected_created[name] if name in names else 0), name

    # No natural key is held twice.
    task_keys = [(c, t) for c, t, _p in snap["tasks"]]
    assert len(task_keys) == len(set(task_keys))
    assert len(snap["categories"]) == len(set(snap["categories"]))


def test_each_seeder_alone_writes_exactly_its_rows():
    """Table-driven, literal: what each seeder writes on an empty database."""
    recon_titles = [
        f"{sci} — single-image → 3D reconstruction" for _s, sci, _d in seed.RECON_SPECIES
    ]
    synth_titles = [seed._synth_title(sci) for _s, sci in seed.SYNTH_TYPES]
    expected = {
        "recon": {
            "categories": ["plants"],
            "tasks": sorted(("plants", t) for t in recon_titles),
            "criteria": [],
            "generators": [
                ("hunyuan3d", "Hunyuan3D", "model"),
                ("instantmesh", "InstantMesh", "model"),
                ("trellis", "TRELLIS", "model"),
            ],
        },
        "synth": {
            "categories": ["synthetic-plants"],
            "tasks": sorted(("synthetic-plants", t) for t in synth_titles),
            "criteria": ["botanical_plausibility"],
            "generators": [("pd-archetype", "PD archetype (procedural)", "model")],
        },
        "volumetric": {
            "categories": ["plants"],
            "tasks": [("plants", "Hordeum vulgare — barley root system (3D MRI)")],
            "criteria": [],
            "generators": [],
        },
        "rose": {
            "categories": ["plants"],
            "tasks": [("plants", seed.ROSE_SUBJECT_TITLE)],
            "criteria": [],
            "generators": [],
        },
        "soybean": {
            "categories": ["plants"],
            "tasks": [("plants", seed.SOYBEAN_SUBJECT_TITLE)],
            "criteria": [],
            "generators": [],
        },
        "animals": {
            "categories": ["animals"],
            "tasks": sorted(("animals", t) for t, _p in seed.ANIMAL_SUBJECTS),
            "criteria": [],
            "generators": [],
        },
    }
    for name, want in expected.items():
        snap = _single_run([name])
        got = {
            "categories": snap["categories"],
            "tasks": sorted((c, t) for c, t, _p in snap["tasks"]),
            "criteria": snap["criteria"],
            "generators": snap["generators"],
        }
        assert got == want, name
    recon = _single_run(["recon"])["recon"]
    assert recon == sorted(
        (slug, sci, f"{sci} — single-image → 3D reconstruction")
        for slug, sci, _d in seed.RECON_SPECIES
    )


def test_recon_seed_restores_a_species_slug_that_was_edited():
    """An existing ReconTask is re-pointed at its species, not duplicated."""
    db = _mem_session()
    seed.seed_recon_benchmark(db)
    rt = db.execute(select(ReconTask).where(ReconTask.species_slug == "zea_mays")).scalar_one()
    rt.species_slug, rt.species_name = "wrong", "Wrong"
    db.flush()
    seed.seed_recon_benchmark(db)
    db.flush()
    assert db.execute(select(func.count()).select_from(ReconTask)).scalar_one() == 4
    assert (rt.species_slug, rt.species_name) == ("zea_mays", "Zea mays")


# --- synth_task_for_slug -----------------------------------------------------------------

_KNOWN = dict(seed.SYNTH_TYPES)


@given(st.text(max_size=30))
@_SETTINGS
def test_synth_task_for_slug_resolves_only_known_slugs_and_only_once_seeded(slug):
    db = _mem_session()
    assert seed.synth_task_for_slug(db, slug) is None  # nothing seeded yet
    for known in _KNOWN:
        assert seed.synth_task_for_slug(db, known) is None
    seed.seed_synthetic_plants(db)
    db.flush()
    got = seed.synth_task_for_slug(db, slug)
    if slug in _KNOWN:
        assert got is not None and got.title == seed._synth_title(_KNOWN[slug])
    else:
        assert got is None
    for known, sci in _KNOWN.items():
        task = seed.synth_task_for_slug(db, known)
        assert task.title == f"{sci} — botanical plausibility"
        assert task.category.slug == "synthetic-plants"


def test_synth_task_for_slug_ignores_a_same_titled_task_in_another_category():
    db = _mem_session()
    other = Category(slug="plants", name="Plants")
    db.add(other)
    db.flush()
    db.add(Task(category_id=other.id, title=seed._synth_title("Zea mays"), prompt="p"))
    db.flush()
    assert seed.synth_task_for_slug(db, "zea_mays") is None


# --- bundled benchmark loader ------------------------------------------------------------


@pytest.fixture(scope="module")
def bench_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("bench_props")
    build_asset("root", 11, d / "good.glb")
    (d / "junk.glb").write_bytes(b"\x00not a glb")
    return d


def _bench_entry(i: int, kind: str) -> dict:
    entry = {
        "task_slug": f"bench-{i}",
        "category": f"bench-cat-{i}",
        "title": f"Bench {i}",
        "prompt": "p",
        "generator_slug": f"bench-gen-{i}",
        "file": {"good": "good.glb", "junk": "junk.glb", "missing": "absent.glb"}.get(
            kind, "good.glb"
        ),
        "format": "glb",
    }
    if kind == "null_title":
        entry["title"] = None
    return entry


@given(st.lists(st.sampled_from(["good", "junk", "missing", "null_title"]), max_size=5))
@_SETTINGS
def test_benchmark_loader_loads_the_good_entries_and_names_the_bad(bench_files, kinds):
    with tempfile.TemporaryDirectory(prefix="bio3d_test_bench_") as tmp:
        bench_dir = Path(tmp)
        for name in ("good.glb", "junk.glb"):
            (bench_dir / name).write_bytes((bench_files / name).read_bytes())
        (bench_dir / "manifest.json").write_text(
            json.dumps([_bench_entry(i, k) for i, k in enumerate(kinds)])
        )
        db = _mem_session()
        summary = seed._load_bundled_benchmarks(db, bench_dir)
        db.commit()

    good = [i for i, k in enumerate(kinds) if k == "good"]
    bad = [i for i, k in enumerate(kinds) if k != "good"]
    assert summary["tasks"] == len(good)
    assert summary["outputs"] == len(good)
    assert summary["skipped"] == 0
    assert [int(f.split()[1]) for f in summary["failed"]] == bad
    assert sorted(db.execute(select(Category.slug)).scalars()) == sorted(
        f"bench-cat-{i}" for i in good
    )
    assert sorted(db.execute(select(Generator.slug)).scalars()) == sorted(
        f"bench-gen-{i}" for i in good
    )
    assert sorted(db.execute(select(Task.title)).scalars()) == sorted(f"Bench {i}" for i in good)
    assert db.execute(select(func.count()).select_from(ModelOutput)).scalar_one() == len(good)
    # every loaded output got its structural verdict inside its own savepoint
    assert db.execute(select(func.count()).select_from(Admissibility)).scalar_one() == len(good)


def test_benchmark_loader_without_a_manifest_loads_nothing(tmp_path):
    db = _mem_session()
    assert seed._load_bundled_benchmarks(db, tmp_path) == {
        "tasks": 0,
        "outputs": 0,
        "skipped": 0,
        "failed": [],
    }


def test_bundled_manifest_loads_cleanly():
    """The manifest shipped in the repo must load with no failed entry."""
    db = _mem_session()
    summary = seed._load_bundled_benchmarks(db, seed.BENCHMARK_DIR)
    assert summary["failed"] == []


# --- gold pairs and admissibility ---------------------------------------------------------


def test_seed_gold_skips_tasks_it_was_not_given():
    db = _mem_session()
    cat = Category(slug="plants", name="Plants")
    db.add(cat)
    db.flush()
    rose = Task(category_id=cat.id, title="Rose flower in bloom", prompt="p")
    db.add(rose)
    db.flush()
    assert seed._seed_gold(db, {"rose-bloom": (rose, "flower"), "other": (rose, "flower")}) == 1
    db.flush()  # _seed_gold leaves its GoldPair pending, as seed_all commits it
    pairs = db.execute(select(GoldPair)).scalars().all()
    assert [(p.task_id, p.note) for p in pairs] == [(rose.id, "seeded gold for rose-bloom")]
    assert sorted(
        (o.title, o.is_gold, json.loads(o.meta_json)["gold"])
        for o in db.execute(select(ModelOutput)).scalars()
    ) == [("gold-bad", True, "bad"), ("gold-good", True, "good")]


def test_seed_gold_with_no_gold_tasks_makes_only_the_calibration_generator():
    db = _mem_session()
    assert seed._seed_gold(db, {}) == 0
    db.flush()
    assert [(g.slug, g.kind) for g in db.execute(select(Generator)).scalars()] == [
        ("calibration", "decoy")
    ]
    assert db.execute(select(func.count()).select_from(GoldPair)).scalar_one() == 0


def test_record_seed_admissibility_on_an_empty_database_writes_nothing():
    db = _mem_session()
    assert seed._record_seed_admissibility(db) == {"structural": 0, "semantic": 0}
    assert db.execute(select(func.count()).select_from(Admissibility)).scalar_one() == 0


# --- seed_all ------------------------------------------------------------------------------


def _all_counts(db: Session) -> dict:
    return {
        m.__tablename__: db.execute(select(func.count()).select_from(m)).scalar_one()
        for m in (Category, Criterion, Generator, Task, ModelOutput, Rating, GoldPair, ReconTask)
    }


def test_seed_all_builds_the_same_corpus_and_is_a_no_op_once_seeded():
    first, second = _mem_session(), _mem_session()
    r1, r2 = seed.seed_all(first), seed.seed_all(second)
    assert (
        r1
        == r2
        == {
            "status": "seeded",
            "categories": 4,
            "criteria": 6,
            "generators": 5,
            "tasks": 3,
            "outputs": 15,
            "gold_pairs": 2,
            "benchmarks": {"tasks": 0, "outputs": 0, "skipped": 0, "failed": []},
        }
    )
    assert _snapshot(first) == _snapshot(second)
    counts = _all_counts(first)
    assert seed.seed_all(first) == {"status": "already-seeded"}
    assert _all_counts(first) == counts
    # every non-gold output carries a structural and a semantic verdict; gold carries none
    verdicts = {
        (oid, pred)
        for oid, pred in first.execute(select(Admissibility.output_id, Admissibility.predicate))
    }
    non_gold = set(
        first.execute(select(ModelOutput.id).where(ModelOutput.is_gold.is_(False))).scalars()
    )
    assert verdicts == {(oid, p) for oid in non_gold for p in ("structural", "semantic")}
