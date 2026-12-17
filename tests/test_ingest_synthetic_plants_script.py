"""`scripts/ingest_synthetic_plants.py`: register a directory of GLBs on the synthetic-plants board.

Every test runs the script's `main()` in-process against a private SQLite file (not the suite's
shared database, and not `:memory:`, so a commit and a rollback mean what they mean on a real
run) and a private asset directory, so it can compare the whole set of rows and blobs a run
leaves behind. The GLBs are built with trimesh; nothing here needs Blender, a GPU or a network.

What a run promises, and what these tests hold it to:

* each GLB is judged on its own: a file that cannot be read or parsed is named and the rest
  of the directory is still registered and committed, with no blob left behind for a row that
  was never written, and the run exits non-zero so the failure is not missed;
* the directory is taken literally, so a path holding `[`, `]`, `*` or `?` is still read;
* `--paradigm` is what the entrants are filed under, and where a generator already carries
  another paradigm (which `ingest.upsert_generator` keeps on purpose) the run says so instead
  of reporting the paradigm it was given.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import re
import struct
from pathlib import Path

import pytest
import trimesh
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app import config, database, ingest, seed
from app.models import Base, ModelOutput
from app.storage import get_storage
from scripts.ingest_bakeoff import parse_bakeoff_name

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "ingest_synthetic_plants.py"
_spec = importlib.util.spec_from_file_location("ingest_synthetic_plants", _SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

ON_ROSTER = sorted(config.ARENA_VOTE_PARADIGMS)[0]
OTHER_ON_ROSTER = sorted(config.ARENA_VOTE_PARADIGMS)[1]
SPECIES = [slug for slug, _sci in seed.SYNTH_TYPES]

# Distinct meshes, so no two dedupe into one output by accident.
_MESHES = [
    trimesh.creation.box().export(file_type="glb"),
    trimesh.creation.icosphere().export(file_type="glb"),
    trimesh.creation.cylinder(radius=1.0, height=2.0).export(file_type="glb"),
    trimesh.creation.capsule().export(file_type="glb"),
    trimesh.creation.cone(radius=1.0, height=2.0).export(file_type="glb"),
    trimesh.creation.box(extents=(1.0, 2.0, 3.0)).export(file_type="glb"),
]
GOOD = _MESHES[0]
BAD = b"not a glb"


@contextlib.contextmanager
def _private_world(root: Path):
    """Point the script's database and storage at files under `root` for the duration."""
    root.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{root / 'arena.db'}")

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    assets = root / "assets"
    assets.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(database, "SessionLocal", sessionmaker(bind=engine))
        mp.setattr(database, "init_db", lambda: None)
        mp.setattr(config, "ASSET_DIR", assets)
        mp.setattr(config, "STORAGE_BACKEND", "local")
        get_storage.cache_clear()
        try:
            yield sessionmaker(bind=engine), assets
        finally:
            get_storage.cache_clear()
            engine.dispose()


@pytest.fixture
def world(tmp_path):
    with _private_world(tmp_path / "world") as w:
        yield w


def _run(argv: list[str], capsys) -> tuple[int, list[str]]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("sys.argv", ["ingest_synthetic_plants.py", *argv])
        rc = script.main()
    return rc, capsys.readouterr().out.splitlines()


def _rows(session_factory) -> list[tuple[str, str, str | None, str]]:
    """Every committed output as (title, generator slug, generator paradigm, sha256)."""
    db = session_factory()
    try:
        return sorted(
            (o.title, o.generator.slug, o.generator.paradigm, json.loads(o.meta_json)["sha256"])
            for o in db.query(ModelOutput).all()
        )
    finally:
        db.close()


def _outputs(sf) -> list[ModelOutput]:
    """Every committed output, detached, by title."""
    db = sf()
    try:
        outs = sorted(db.query(ModelOutput).all(), key=lambda o: o.title)
        for o in outs:
            db.expunge(o)
        return outs
    finally:
        db.close()


def _blobs(assets: Path) -> list[Path]:
    up = assets / "uploads"
    return sorted(up.iterdir()) if up.exists() else []


def _write(d: Path, files: dict[str, bytes]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (d / name).write_bytes(data)
    return d


# --- one bad GLB fails alone ----------------------------------------------------------------


def test_an_unparseable_glb_fails_alone_and_the_rest_are_committed(world, tmp_path, capsys):
    """A run used to stop at the first GLB `validate_asset` refused, with a traceback. The
    outputs it had already registered were never committed, though it had printed "ingested"
    for each, their blobs stayed in storage with no row pointing at them, and every GLB after
    the bad one was never read."""
    sf, assets = world
    d = _write(
        tmp_path / "glbs",
        {
            "zea_mays__gen-a.glb": _MESHES[0],
            "zea_mays__gen-b.glb": BAD,
            "zea_mays__gen-c.glb": _MESHES[1],
        },
    )
    rc, out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

    assert rc == 1
    assert [o.title for o in _outputs(sf)] == ["zea_mays — gen-a", "zea_mays — gen-c"]
    assert len(_blobs(assets)) == 2, "a blob was left in storage for a row that was rolled back"
    fails = [line for line in out if line.startswith("  FAIL")]
    assert fails == [
        "  FAIL zea_mays__gen-b: Could not parse glb asset: "
        "buffer size must be a multiple of element size"
    ]
    assert out[-2:] == ["ingested 2 GLB(s)", "FAILED 1 GLB(s): zea_mays__gen-b"]


def test_positive_control_a_clean_directory_exits_zero(world, tmp_path, capsys):
    sf, assets = world
    d = _write(
        tmp_path / "glbs",
        {"zea_mays__gen-a.glb": _MESHES[0], "zea_mays__gen-c.glb": _MESHES[1]},
    )
    rc, out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

    assert rc == 0
    assert [o.title for o in _outputs(sf)] == ["zea_mays — gen-a", "zea_mays — gen-c"]
    assert len(_blobs(assets)) == 2
    assert not [line for line in out if "FAIL" in line]
    assert out[-1] == "ingested 2 GLB(s)"


def test_a_glb_with_no_geometry_fails_alone(world, tmp_path, capsys):
    sf, _assets = world
    # A well-formed GLB with a JSON chunk and no mesh (trimesh refuses to export one).
    doc = json.dumps({"asset": {"version": "2.0"}, "scenes": [{"nodes": []}], "scene": 0})
    chunk = doc.encode() + b" " * (-len(doc) % 4)
    empty = (
        b"glTF"
        + struct.pack("<II", 2, 12 + 8 + len(chunk))
        + struct.pack("<I", len(chunk))
        + b"JSON"
        + chunk
    )
    d = _write(
        tmp_path / "glbs",
        {"zea_mays__empty.glb": empty, "zea_mays__gen-a.glb": GOOD},
    )
    rc, out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

    assert rc == 1
    assert [o.title for o in _outputs(sf)] == ["zea_mays — gen-a"]
    assert [line for line in out if line.startswith("  FAIL")] == [
        "  FAIL zea_mays__empty: Asset has no geometry (zero vertices)."
    ]


def test_an_unreadable_entry_fails_alone(world, tmp_path, capsys):
    """A directory whose name ends in .glb matches the glob; reading it is an OSError."""
    sf, assets = world
    d = _write(tmp_path / "glbs", {"zea_mays__gen-a.glb": GOOD})
    (d / "zea_mays__adir.glb").mkdir()
    rc, out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

    assert rc == 1
    assert [o.title for o in _outputs(sf)] == ["zea_mays — gen-a"]
    assert len(_blobs(assets)) == 1
    fails = [line for line in out if line.startswith("  FAIL")]
    assert len(fails) == 1 and fails[0].startswith("  FAIL zea_mays__adir: IsADirectoryError")


def test_a_corrupt_row_fails_only_its_own_generator(world, tmp_path, capsys):
    """`register_output` refuses to dedupe against an output whose meta_json is not JSON (it
    would store the bytes twice). That names one (task, generator); others still register."""
    sf, _assets = world
    db = sf()
    seed.seed_synthetic_plants(db)
    task = seed.synth_task_for_slug(db, "zea_mays")
    out, _ = ingest.register_output(
        db,
        task_id=task.id,
        generator_slug="gen-bad",
        data=_MESHES[2],
        title="earlier",
        paradigm=ON_ROSTER,
    )
    out.meta_json = "{not json"
    bad_id = out.id
    db.commit()
    db.close()

    d = _write(
        tmp_path / "glbs",
        {"zea_mays__gen-bad.glb": _MESHES[3], "zea_mays__gen-ok.glb": _MESHES[4]},
    )
    rc, lines = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

    assert rc == 1
    fails = [line for line in lines if line.startswith("  FAIL")]
    assert len(fails) == 1
    assert fails[0].startswith(f"  FAIL zea_mays__gen-bad: output {bad_id}: meta_json is not")
    db = sf()
    try:
        titles = sorted(o.title for o in db.query(ModelOutput).all())
    finally:
        db.close()
    assert titles == ["earlier", "zea_mays — gen-ok"]  # the pre-existing row + the good GLB


def test_a_harness_failure_still_stops_the_run_keeping_what_came_before(
    world, tmp_path, capsys, monkeypatch
):
    """Only an item's own problems are scoped to it. The structural hook raising is the
    harness failing (see register_output), so it propagates, as before; the GLBs registered
    ahead of it are now committed rather than lost with it."""
    from app import structural

    sf, _assets = world
    real = structural.evaluate_outputs
    calls = []

    def flaky(db, ids):
        calls.append(ids)
        if len(calls) == 2:
            raise RuntimeError("structural hook down")
        return real(db, ids)

    monkeypatch.setattr(structural, "evaluate_outputs", flaky)
    d = _write(
        tmp_path / "glbs",
        {"zea_mays__gen-a.glb": _MESHES[0], "zea_mays__gen-b.glb": _MESHES[1]},
    )
    with pytest.raises(RuntimeError, match="^structural hook down$"):
        _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)
    assert [o.title for o in _outputs(sf)] == ["zea_mays — gen-a"]


# --- the directory is taken literally --------------------------------------------------------


@pytest.mark.parametrize("dirname", ["run[1]", "run*", "run?", "[abc]"])
def test_a_directory_name_with_glob_metacharacters_is_read(world, tmp_path, capsys, dirname):
    """`--dir` was pasted into a glob pattern, so `run[1]` matched a directory named `run1`
    (or nothing) and the run reported "ingested 0 GLB(s)" with exit 0."""
    sf, _assets = world
    d = _write(tmp_path / dirname, {"zea_mays__gen-a.glb": GOOD})
    rc, out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

    assert rc == 0
    assert [o.title for o in _outputs(sf)] == ["zea_mays — gen-a"]
    assert out[-1] == "ingested 1 GLB(s)"


def test_a_metacharacter_directory_does_not_read_its_lookalike(world, tmp_path, capsys):
    """`run[1]` as a pattern matches `run1`; the run must not ingest the neighbour's files."""
    sf, _assets = world
    _write(tmp_path / "run1", {"zea_mays__neighbour.glb": _MESHES[1]})
    d = _write(tmp_path / "run[1]", {"zea_mays__mine.glb": _MESHES[0]})
    rc, _out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

    assert rc == 0
    assert [o.title for o in _outputs(sf)] == ["zea_mays — mine"]


# --- the paradigm the entrants are actually filed under --------------------------------------


def test_an_existing_generators_other_paradigm_is_named(world, tmp_path, capsys):
    """`upsert_generator` keeps a paradigm a generator already carries. The run used to say
    nothing about it, and with an off-roster `--paradigm` its NOTE told the operator the
    entrants would never be voted on, while they were in fact served under the kept one."""
    sf, _assets = world
    db = sf()
    ingest.upsert_generator(db, "gen-old", paradigm=OTHER_ON_ROSTER)
    db.commit()
    db.close()

    d = _write(
        tmp_path / "glbs",
        {
            "zea_mays__gen-old.glb": _MESHES[0],
            "pinus_sylvestris__gen-old.glb": _MESHES[1],
            "zea_mays__gen-new.glb": _MESHES[2],
        },
    )
    rc, out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

    assert rc == 0
    notes = [line for line in out if "already carries" in line]
    assert notes == [
        f"  NOTE generator 'gen-old' already carries paradigm '{OTHER_ON_ROSTER}', which is "
        f"kept: its entrants are filed under '{OTHER_ON_ROSTER}', not '{ON_ROSTER}'"
    ], "named once per generator, and only for the generator whose paradigm differs"
    assert {(slug, par) for _t, slug, par, _h in _rows(sf)} == {
        ("gen-old", OTHER_ON_ROSTER),
        ("gen-new", ON_ROSTER),
    }


def test_a_blank_existing_paradigm_is_healed_without_a_note(world, tmp_path, capsys):
    """Control: a generator with no paradigm takes the one given, which is no mismatch."""
    sf, _assets = world
    db = sf()
    ingest.upsert_generator(db, "gen-blank", paradigm=None)
    db.commit()
    db.close()

    d = _write(tmp_path / "glbs", {"zea_mays__gen-blank.glb": GOOD})
    rc, out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

    assert rc == 0
    assert not [line for line in out if "already carries" in line]
    assert [(slug, par) for _t, slug, par, _h in _rows(sf)] == [("gen-blank", ON_ROSTER)]


def test_an_off_roster_paradigm_is_noted_up_front(world, tmp_path, capsys):
    sf, _assets = world
    d = _write(tmp_path / "glbs", {"zea_mays__gen-a.glb": GOOD})
    rc, out = _run(["--dir", str(d), "--paradigm", "off_roster"], capsys)

    assert rc == 0
    assert out[0] == (
        "NOTE: paradigm 'off_roster' is not on the arena vote roster "
        f"({sorted(config.ARENA_VOTE_PARADIGMS)}), so these entrants will be ingested and "
        "displayed but never served for voting."
    )
    assert [(slug, par) for _t, slug, par, _h in _rows(sf)] == [("gen-a", "off_roster")]


def test_an_on_roster_paradigm_is_not_noted(world, tmp_path, capsys):
    _sf, _assets = world
    d = _write(tmp_path / "glbs", {"zea_mays__gen-a.glb": GOOD})
    _rc, out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)
    assert not [line for line in out if line.startswith("NOTE")]


def test_an_empty_roster_notes_nothing(world, tmp_path, capsys, monkeypatch):
    _sf, _assets = world
    monkeypatch.setattr(config, "ARENA_VOTE_PARADIGMS", frozenset())
    d = _write(tmp_path / "glbs", {"zea_mays__gen-a.glb": GOOD})
    rc, out = _run(["--dir", str(d), "--paradigm", "anything"], capsys)
    assert rc == 0
    assert not [line for line in out if "NOTE" in line]


# --- skips, dedupe and the summary -----------------------------------------------------------


def test_malformed_names_and_unknown_species_are_skipped_not_failed(world, tmp_path, capsys):
    sf, assets = world
    d = _write(
        tmp_path / "glbs",
        {
            "nosep.glb": GOOD,
            "zea_mays__.glb": GOOD,
            "__gen.glb": GOOD,
            "not_a_species__gen-a.glb": GOOD,
            "zea_mays__gen-a__photo3.glb": _MESHES[1],
            "zea_mays__gen-a.txt": GOOD,  # not a .glb: not even listed
        },
    )
    rc, out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

    assert rc == 0
    assert [line for line in out if "SKIP" in line] == [
        "  SKIP __gen: expected <species>__<generator>[__<id>].glb",
        "  SKIP nosep: expected <species>__<generator>[__<id>].glb",
        "  SKIP not_a_species__gen-a: no synthetic-plants task for 'not_a_species'",
        "  SKIP zea_mays__: expected <species>__<generator>[__<id>].glb",
    ]
    assert [o.title for o in _outputs(sf)] == ["zea_mays — gen-a"]
    assert len(_blobs(assets)) == 1
    assert out[-1] == "ingested 1 GLB(s)"


def test_a_rerun_dedupes_and_stores_nothing_new(world, tmp_path, capsys):
    sf, assets = world
    d = _write(tmp_path / "glbs", {"zea_mays__gen-a.glb": GOOD})
    _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)
    rc, out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

    assert rc == 0
    assert re.fullmatch(r"  ingested zea_mays__gen-a -> output #\d+ \(created=False\)", out[0])
    assert len(_outputs(sf)) == 1
    assert len(_blobs(assets)) == 1


def test_the_stored_row_is_what_the_docstring_promises(world, tmp_path, capsys):
    """Title, generator, paradigm, provenance: the whole row a clean GLB becomes."""
    sf, _assets = world
    d = _write(tmp_path / "glbs", {"pinus_sylvestris__gen-a.glb": GOOD})
    rc, _out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)
    assert rc == 0
    db = sf()
    try:
        (o,) = db.query(ModelOutput).all()
        meta = json.loads(o.meta_json)
        assert (o.title, o.asset_format, o.task.title) == (
            "pinus_sylvestris — gen-a",
            "glb",
            "Pinus sylvestris — botanical plausibility",
        )
        assert (o.generator.slug, o.generator.paradigm) == ("gen-a", ON_ROSTER)
        assert meta["synthetic"] is True and meta["ingested"] is True
        assert meta["sha256"] == ingest.sha256(GOOD)
    finally:
        db.close()


def test_missing_required_arguments_exit_2(capsys):
    for argv in (["--dir", "x"], ["--paradigm", ON_ROSTER], []):
        with pytest.raises(SystemExit) as e:
            _run(argv, capsys)
        assert e.value.code == 2


# --- properties over arbitrary directories ---------------------------------------------------

_NAME = st.one_of(
    st.tuples(st.sampled_from(SPECIES[:3]), st.sampled_from(["g1", "g2", "fal:g3"])).map(
        lambda t: f"{t[0]}__{t[1]}"
    ),
    st.sampled_from(["nosep", "unknown_species__g1", "zea_mays__", "__g1"]),
)
_CONTENT = st.one_of(st.integers(0, len(_MESHES) - 1), st.just(-1))  # -1: an unparseable GLB


@settings(
    max_examples=25,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(files=st.dictionaries(_NAME, _CONTENT, max_size=6))
def test_property_every_file_is_judged_on_its_own(tmp_path_factory, capsys, files):
    """For any directory of well- and ill-named, good and bad GLBs:

    * exactly the well-named, known-species, parseable files are committed, one output per
      distinct (task, generator, bytes), whatever order the bad ones sit in;
    * every blob in storage belongs to a committed row;
    * each file gets exactly one status line, and the exit code is 1 iff some file failed.
    """
    root = tmp_path_factory.mktemp("prop")
    with _private_world(root / "world") as (sf, assets):
        d = _write(
            root / "glbs",
            {f"{n}.glb": (BAD if c < 0 else _MESHES[c]) for n, c in files.items()},
        )
        rc, out = _run(["--dir", str(d), "--paradigm", ON_ROSTER], capsys)

        want_rows, want_fail = set(), set()
        for name, c in files.items():
            parsed = parse_bakeoff_name(name)
            if parsed is None or parsed[0] not in SPECIES:
                continue
            if c < 0:
                want_fail.add(name)
            else:
                species, gen = parsed[0], parsed[1]
                want_rows.add((f"{species} — {gen}", gen, ON_ROSTER, ingest.sha256(_MESHES[c])))

        assert set(_rows(sf)) == want_rows
        assert len(_rows(sf)) == len(want_rows)
        assert len(_blobs(assets)) == len(want_rows)
        status = [ln for ln in out if ln.startswith(("  ingested", "  SKIP", "  FAIL"))]
        assert len(status) == len(files)
        assert {ln.split()[1].rstrip(":") for ln in status if ln.startswith("  FAIL")} == want_fail
        assert rc == (1 if want_fail else 0)
