"""Tests for `scripts/bake_hero_points.py`, the script that bakes the home hero's point clouds.

The script picks one source per kingdom (the plant GT scan, a pinned or top-ranked
reconstruction for fungi and animals), runs it through `hero_points.prepare_cloud` and writes
`app/static/hero/<kingdom>.json`, which the public deploy serves as-is and `hero_points.js`
reads with `Response.json()`. Every test points `OUT_DIR` and `config.ASSET_DIR` at a temp
dir and hands the script the suite's rolled-back `db_session`, so nothing here touches the
committed hero files, the real asset tree or a real database. The GLBs are packed with
`struct` from literal numbers; no Blender, GPU or network is involved.
"""

from __future__ import annotations

import contextlib
import json
import math
import pathlib
import struct
import uuid

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app import config, hero_points, kingdoms
from app.models import Category, Generator, ModelOutput, Task
from scripts import bake_hero_points as bake

FUNGI_PIN = bake.CURATED_RECON["fungi"]
ANIMALS_PIN = bake.CURATED_RECON["animals"]


# --------------------------------------------------------------------------- GLB builders


def _glb(js: dict, binb: bytes) -> bytes:
    body = json.dumps(js).encode()
    body += b" " * (-len(body) % 4)
    binb += b"\0" * (-len(binb) % 4)
    return (
        struct.pack("<III", 0x46546C67, 2, 28 + len(body) + len(binb))
        + struct.pack("<II", len(body), 0x4E4F534A)
        + body
        + struct.pack("<II", len(binb), 0x004E4942)
        + binb
    )


def points_glb(rows) -> bytes:
    """A POINTS-mode GLB (mode 0) holding `rows` as one VEC3 float accessor."""
    flat = [float(v) for r in rows for v in r]
    binb = struct.pack(f"<{len(flat)}f", *flat)
    js = {
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 0}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(rows), "type": "VEC3"}],
        "bufferViews": [{"byteOffset": 0}],
    }
    return _glb(js, binb)


def mesh_glb(positions, triangles) -> bytes:
    """A triangle-mode GLB: float VEC3 positions and uint32 indices."""
    pos = np.asarray(positions, dtype="<f4").ravel()
    idx = np.asarray(triangles, dtype="<u4").ravel()
    binb = pos.tobytes() + idx.tobytes()
    js = {
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos) // 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
        "bufferViews": [{"byteOffset": 0}, {"byteOffset": pos.nbytes}],
    }
    return _glb(js, binb)


def grid_mesh(k: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """A k x k curved sheet: k*k vertices, 2*(k-1)^2 triangles, positive area."""
    xs, ys = np.meshgrid(np.linspace(0, 1, k), np.linspace(0, 1, k))
    pos = np.stack([xs.ravel(), ys.ravel(), 0.3 * np.sin(3 * xs.ravel())], axis=1)
    tris = []
    for r in range(k - 1):
        for c in range(k - 1):
            a = r * k + c
            tris += [[a, a + 1, a + k], [a + 1, a + k + 1, a + k]]
    return pos, np.array(tris)


def sized_mesh(nverts: int, ntris: int) -> bytes:
    """A mesh with exactly `nverts` vertices and `ntris` triangles (each with positive area)."""
    rng = np.random.default_rng(7)
    pos = rng.random((nverts, 3))
    tris = np.array([[i % nverts, (i + 1) % nverts, (i + 2) % nverts] for i in range(ntris)])
    return mesh_glb(pos, tris)


GRID_GLB = mesh_glb(*grid_mesh())
SCAN_ROWS = np.random.default_rng(11).normal(size=(400, 3))
SCAN_GLB = points_glb(SCAN_ROWS)


def strict_load(text: str):
    """Parse as a browser's JSON.parse does: NaN / Infinity are not JSON."""

    def refuse(name):
        raise ValueError(f"non-standard JSON constant {name}")

    return json.loads(text, parse_constant=refuse)


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def env(tmp_path, monkeypatch, db_session):
    """OUT_DIR, ASSET_DIR and SessionLocal pointed at throwaway state."""
    assets = tmp_path / "assets"
    out = tmp_path / "hero"
    assets.mkdir()
    monkeypatch.setattr(config, "ASSET_DIR", assets)
    monkeypatch.setattr(bake, "OUT_DIR", out)
    monkeypatch.setattr(bake, "SessionLocal", lambda: contextlib.nullcontext(db_session))

    class Env:
        db = db_session

        def put(self, rel: str, data: bytes) -> str:
            p = assets / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            return rel

    e = Env()
    e.assets, e.out = assets, out
    return e


def _task_for(db, kingdom: str) -> tuple[Task, Generator]:
    slug = sorted(kingdoms.CATEGORY_SLUGS_IN[kingdom])[0]
    cat = db.execute(select(Category).where(Category.slug == slug)).scalar_one_or_none()
    if cat is None:
        cat = Category(slug=slug, name=slug.title())
        db.add(cat)
        db.flush()
    tag = uuid.uuid4().hex[:10]
    task = Task(category_id=cat.id, title=f"bake {tag}", prompt="p")
    gen = Generator(slug=f"bake-{tag}", name=f"Bake {tag}", kind="model")
    db.add_all([task, gen])
    db.flush()
    return task, gen


# Far above anything the shared suite DB seeds, so these rows always rank first.
TOP = 10**9


def add_output(db, kingdom: str, rel: str, n_comparisons: int = TOP, **kw) -> ModelOutput:
    task, gen = _task_for(db, kingdom)
    o = ModelOutput(
        task_id=task.id,
        generator_id=gen.id,
        asset_path=rel,
        asset_format=kw.pop("asset_format", "glb"),
        n_comparisons=n_comparisons,
        **kw,
    )
    db.add(o)
    db.flush()
    return o


def full_sources(env) -> None:
    env.put(bake.PLANT_GT, SCAN_GLB)
    env.put(FUNGI_PIN, GRID_GLB)
    env.put(ANIMALS_PIN, GRID_GLB)


# --------------------------------------------------------------------------- main(): happy path


def test_full_bake_writes_three_strict_json_clouds(env, capsys):
    full_sources(env)
    assert bake.main() == 0
    assert sorted(p.name for p in env.out.iterdir()) == [
        "animals.json",
        "fungi.json",
        "plants.json",
    ]
    for name in ("plants", "fungi", "animals"):
        text = (env.out / f"{name}.json").read_text()
        assert " " not in text  # compact separators
        cloud = strict_load(text)
        assert 0 < len(cloud) <= 5000
        assert all(len(p) == 3 and all(-1.0 <= v <= 1.0 for v in p) for p in cloud)
        # normalize() scales the largest half-extent to exactly 1
        assert max(abs(v) for p in cloud for v in p) == 1.0
    out = capsys.readouterr()
    assert out.err == ""
    lines = out.out.splitlines()
    assert lines[0].startswith(f"plants  <- {bake.PLANT_GT} (GT scan) -> ")
    assert lines[1].startswith(f"fungi   <- {FUNGI_PIN} (recon, 225 verts) -> ")
    assert lines[2].startswith(f"animals <- {ANIMALS_PIN} (recon, 225 verts) -> ")


def test_prepare_cloud_gets_each_kingdoms_settings(env, monkeypatch):
    full_sources(env)
    calls = []

    def record(positions, triangles, **kw):
        calls.append((len(positions), None if triangles is None else len(triangles), kw))
        return [[0.0, 0.0, 1.0]]

    monkeypatch.setattr(hero_points, "prepare_cloud", record)
    assert bake.main() == 0
    assert calls == [
        (400, None, {}),
        (
            225,
            392,
            {"n": 14000, "isolate_main": True, "isolate_eps_mult": 3.0, "crop_base_frac": 0.15},
        ),
        (
            225,
            392,
            {"n": 6000, "isolate_main": False, "isolate_eps_mult": 6.0, "crop_base_frac": 0.0},
        ),
    ]
    for name in ("plants", "fungi", "animals"):
        assert (env.out / f"{name}.json").read_text() == "[[0.0,0.0,1.0]]"


def test_absent_pin_falls_back_to_top_reconstruction(env, capsys):
    env.put(bake.PLANT_GT, SCAN_GLB)
    env.put(ANIMALS_PIN, GRID_GLB)
    rel = env.put(f"recon/{uuid.uuid4().hex}.glb", GRID_GLB)
    add_output(env.db, "fungi", rel)
    assert bake.main() == 0
    assert f"fungi   <- {rel} (recon, 225 verts)" in capsys.readouterr().out
    assert strict_load((env.out / "fungi.json").read_text())


# --------------------------------------------------------------------------- main(): failures


def test_missing_gt_scan_is_fatal_and_writes_nothing(env, capsys):
    env.put(FUNGI_PIN, GRID_GLB)
    env.put(ANIMALS_PIN, GRID_GLB)
    assert bake.main() == 1
    assert capsys.readouterr().err == (
        f"FATAL: plant GT scan missing: {env.assets / bake.PLANT_GT}\n"
    )
    assert list(env.out.iterdir()) == []


def test_no_reconstruction_for_a_kingdom_is_fatal(env, capsys, monkeypatch):
    env.put(bake.PLANT_GT, SCAN_GLB)
    monkeypatch.setattr(bake, "_top_reconstruction_glb", lambda db, kingdom: None)
    assert bake.main() == 1
    assert "FATAL: no reconstruction mesh found for fungi\n" in capsys.readouterr().err
    assert not (env.out / "fungi.json").exists()


def test_non_finite_cloud_is_refused_and_other_kingdoms_still_bake(env, capsys):
    """A cloud with a NaN coordinate was written as the bare token `NaN` (json.dumps allows
    it by default), which `Response.json()` in hero_points.js refuses, so the hero for that
    kingdom failed to load in every browser. A GT scan small enough to skip the KD-tree
    outlier pass (13 points or fewer) carries the NaN straight through prepare_cloud."""
    env.put(bake.PLANT_GT, points_glb([[0, 0, 0], [1, 0, 0], [math.nan, 1, 0], [0, 0, 1]]))
    env.put(FUNGI_PIN, GRID_GLB)
    env.put(ANIMALS_PIN, GRID_GLB)
    assert bake.main() == 1
    assert not (env.out / "plants.json").exists()
    assert "FATAL: plants cloud" in capsys.readouterr().err
    # the bad kingdom is scoped: the other two still bake, and parse strictly
    for name in ("fungi", "animals"):
        assert strict_load((env.out / f"{name}.json").read_text())


def test_non_finite_mesh_cloud_fails_only_that_kingdom(env, capsys, monkeypatch):
    """The same refusal on a mesh kingdom: fungi is not written, animals still is."""
    full_sources(env)
    real = hero_points.prepare_cloud

    def fungi_inf(positions, triangles, **kw):
        if kw.get("isolate_main"):
            return [[math.inf, 0.0, 0.0]]
        return real(positions, triangles, **kw)

    monkeypatch.setattr(hero_points, "prepare_cloud", fungi_inf)
    assert bake.main() == 1
    out = capsys.readouterr()
    assert out.err.startswith(f"FATAL: fungi cloud from {FUNGI_PIN} not written: ")
    assert "fungi" not in out.out
    assert sorted(p.name for p in env.out.iterdir()) == ["animals.json", "plants.json"]


def test_finite_tiny_scan_still_bakes(env):
    """Positive control for the NaN refusal: the same tiny scan, all finite, is written."""
    env.put(bake.PLANT_GT, points_glb([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1]]))
    env.put(FUNGI_PIN, GRID_GLB)
    env.put(ANIMALS_PIN, GRID_GLB)
    assert bake.main() == 0
    assert strict_load((env.out / "plants.json").read_text()) == [
        [-1.0, -0.5, -0.5],
        [1.0, -0.5, -0.5],
        [-1.0, 0.5, -0.5],
        [-1.0, -0.5, 0.5],
    ]


def test_interrupted_write_keeps_the_previous_cloud(env, monkeypatch):
    """`write_text` truncates the committed hero file before writing it, so a write that
    failed partway (disk full) left a truncated, unparseable JSON file in place of the last
    good bake. Now the new cloud goes to a temp file that replaces the old one only once it
    is complete, and the temp file is removed when the write fails."""
    full_sources(env)
    env.out.mkdir()
    (env.out / "plants.json").write_text("[[1.0,0.0,0.0]]")
    real_open = pathlib.Path.open

    class FullDisk:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

        def write(self, data):
            self.f.write(data[:5])
            raise OSError(28, "No space left on device")

    def failing_open(self, mode="r", *a, **kw):
        f = real_open(self, mode, *a, **kw)
        if "w" in mode and self.parent == env.out:
            return FullDisk(f)
        return f

    monkeypatch.setattr(pathlib.Path, "open", failing_open)
    with pytest.raises(OSError, match="No space left"):
        bake.main()
    monkeypatch.setattr(pathlib.Path, "open", real_open)
    assert (env.out / "plants.json").read_text() == "[[1.0,0.0,0.0]]"
    assert [p.name for p in env.out.iterdir()] == ["plants.json"]  # no temp file left


def test_rebake_replaces_the_previous_cloud(env):
    """Positive control for the atomic write: an existing file is replaced, not appended to."""
    full_sources(env)
    env.out.mkdir()
    (env.out / "plants.json").write_text("stale")
    assert bake.main() == 0
    assert strict_load((env.out / "plants.json").read_text())
    assert sorted(p.name for p in env.out.iterdir()) == [
        "animals.json",
        "fungi.json",
        "plants.json",
    ]


# --------------------------------------------------------------------------- _top_reconstruction_glb


def test_top_recon_picks_most_compared_valid_mesh(env, capsys):
    low = add_output(env.db, "fungi", env.put("r/low.glb", GRID_GLB), n_comparisons=TOP - 1)
    high = add_output(env.db, "fungi", env.put("r/high.glb", GRID_GLB), n_comparisons=TOP)
    assert low.id < high.id
    assert bake._top_reconstruction_glb(env.db, "fungi") == ("r/high.glb", 225)
    assert capsys.readouterr().err == ""


def test_top_recon_breaks_ties_by_lowest_id(env):
    add_output(env.db, "animals", env.put("r/first.glb", GRID_GLB))
    add_output(env.db, "animals", env.put("r/second.glb", GRID_GLB))
    assert bake._top_reconstruction_glb(env.db, "animals") == ("r/first.glb", 225)


@pytest.mark.parametrize(
    ("make", "kw"),
    [
        ("missing", {}),
        ("valid", {"asset_format": "ply"}),
        ("valid", {"hidden_at": __import__("datetime").datetime(2026, 1, 1)}),
        ("other_kingdom", {}),
    ],
)
def test_top_recon_skips_ineligible_rows_quietly(env, capsys, make, kw):
    kingdom = "animals" if make == "other_kingdom" else "fungi"
    rel = f"r/{uuid.uuid4().hex}.glb"
    if make != "missing":
        env.put(rel, GRID_GLB)
    add_output(env.db, kingdom, rel, n_comparisons=TOP, **kw)
    fallback = add_output(env.db, "fungi", env.put("r/fallback.glb", GRID_GLB), TOP - 1)
    assert bake._top_reconstruction_glb(env.db, "fungi") == (fallback.asset_path, 225)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("nverts", "ntris", "accepted"),
    [(200, 100, True), (199, 100, False), (200, 99, False), (225, 392, True)],
)
def test_top_recon_size_floor_boundaries(env, nverts, ntris, accepted):
    rel = env.put(f"r/{nverts}-{ntris}.glb", sized_mesh(nverts, ntris))
    add_output(env.db, "fungi", rel)
    fallback = add_output(env.db, "fungi", env.put("r/fb.glb", GRID_GLB), TOP - 1)
    got = bake._top_reconstruction_glb(env.db, "fungi")
    assert got == ((rel, nverts) if accepted else (fallback.asset_path, 225))


def test_top_recon_names_each_skipped_unreadable_asset(env, capsys):
    """An unparseable GLB, a POINTS-mode GLB and an unreadable path were skipped with no
    word, so the bake quietly published a lower-ranked specimen and nothing said why."""
    add_output(env.db, "fungi", env.put("r/corrupt.glb", b"not a glb at all, just bytes"), TOP)
    add_output(env.db, "fungi", env.put("r/scan.glb", SCAN_GLB), TOP - 1)
    (env.assets / "r" / "adir.glb").mkdir()
    add_output(env.db, "fungi", "r/adir.glb", TOP - 2)
    good = add_output(env.db, "fungi", env.put("r/good.glb", GRID_GLB), TOP - 3)
    assert bake._top_reconstruction_glb(env.db, "fungi") == (good.asset_path, 225)
    err = capsys.readouterr().err.splitlines()
    assert [line.split(":")[0] for line in err] == [
        "skip fungi r/corrupt.glb",
        "skip fungi r/scan.glb",
        "skip fungi r/adir.glb",
    ]
    assert "not a GLB" in err[0] or "shorter than a GLB header" in err[0]
    assert "no triangle primitives" in err[1]


def test_top_recon_scopes_any_reader_error_to_its_row(env, capsys, monkeypatch):
    """A reader can fail with more than ValueError/OSError: a GLB whose JSON chunk nests
    deeper than the interpreter's recursion limit raises RecursionError from `json.loads`
    (hero_points reports it as MalformedGLB since PR #355). That candidate is skipped and
    named, and the next one is still picked."""
    deep = b"[" * 200_000 + b"]" * 200_000
    bad = (
        struct.pack("<III", 0x46546C67, 2, 0)
        + struct.pack("<II", len(deep), 0x4E4F534A)
        + deep
        + struct.pack("<II", 0, 0x004E4942)
    )
    add_output(env.db, "fungi", env.put("r/deep.glb", bad), TOP)
    good = add_output(env.db, "fungi", env.put("r/ok.glb", GRID_GLB), TOP - 1)
    assert bake._top_reconstruction_glb(env.db, "fungi") == (good.asset_path, 225)
    assert capsys.readouterr().err == (
        "skip fungi r/deep.glb: MalformedGLB: malformed GLB: glTF JSON chunk is nested too deeply\n"
    )


def test_top_recon_none_without_categories(env, monkeypatch):
    monkeypatch.setattr(kingdoms, "category_ids_for_kingdom", lambda db, k: set())
    assert bake._top_reconstruction_glb(env.db, "fungi") is None
    # "all" (or anything normalize_kingdom does not know) maps to None: no scope, no pick
    monkeypatch.undo()
    assert bake._top_reconstruction_glb(env.db, "all") is None


def test_top_recon_none_when_nothing_qualifies(env):
    add_output(env.db, "fungi", env.put("r/scan-only.glb", SCAN_GLB))
    # Only rows whose files exist in this test's asset dir can qualify; the one there is a
    # scan, not a mesh, so nothing does.
    assert bake._top_reconstruction_glb(env.db, "fungi") is None


# --------------------------------------------------------------------------- properties

KINDS = ("valid", "corrupt", "small", "scan", "missing", "hidden", "ply")


@settings(
    max_examples=40,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(rows=st.lists(st.tuples(st.integers(0, 3), st.sampled_from(KINDS)), max_size=6))
def test_top_recon_matches_ranking_oracle(env, rows):
    """For any mix of candidates, the pick is the first row in (n_comparisons desc, id asc)
    order whose file exists and reads as a mesh of at least 200 vertices / 100 triangles."""
    small = sized_mesh(50, 20)
    made = []
    for n, kind in rows:
        rel = f"p/{uuid.uuid4().hex}.glb"
        data = {"valid": GRID_GLB, "corrupt": b"\0" * 30, "small": small, "scan": SCAN_GLB}
        if kind in data:
            env.put(rel, data[kind])
        elif kind in ("hidden", "ply"):
            env.put(rel, GRID_GLB)
        kw = {}
        if kind == "hidden":
            kw["hidden_at"] = __import__("datetime").datetime(2026, 1, 1)
        if kind == "ply":
            kw["asset_format"] = "ply"
        made.append((add_output(env.db, "fungi", rel, TOP + n, **kw), kind))
    try:
        ranked = sorted(made, key=lambda m: (-m[0].n_comparisons, m[0].id))
        want = next(((o.asset_path, 225) for o, k in ranked if k == "valid"), None)
        got = bake._top_reconstruction_glb(env.db, "fungi")
        if want is None:
            # Nothing of ours qualifies; a seeded suite row could only win with its file on
            # disk, and this asset dir holds only our files.
            assert got is None
        else:
            assert got == want
    finally:
        for o, _ in made:
            env.db.delete(o)
        env.db.flush()


finite = st.floats(allow_nan=False, allow_infinity=False, width=64)


@settings(max_examples=60, deadline=None, derandomize=True)
@given(cloud=st.lists(st.lists(finite, min_size=3, max_size=3), max_size=20))
def test_write_cloud_round_trips_any_finite_cloud(tmp_path_factory, cloud):
    out = tmp_path_factory.mktemp("w") / "k.json"
    bake._write_cloud(out, cloud)
    assert strict_load(out.read_text()) == cloud
    assert [p.name for p in out.parent.iterdir()] == ["k.json"]


@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    cloud=st.lists(st.lists(finite, min_size=3, max_size=3), max_size=10),
    bad=st.sampled_from([math.nan, math.inf, -math.inf]),
    where=st.integers(0, 29),
)
def test_write_cloud_refuses_any_non_finite_value_and_keeps_the_old_file(
    tmp_path_factory, cloud, bad, where
):
    cloud = [list(p) for p in cloud] + [[0.0, 0.0, 0.0]]
    i = where % (3 * len(cloud))
    cloud[i // 3][i % 3] = bad
    out = tmp_path_factory.mktemp("w") / "k.json"
    out.write_text("[[0.0,0.0,0.0]]")
    with pytest.raises(ValueError):
        bake._write_cloud(out, cloud)
    assert out.read_text() == "[[0.0,0.0,0.0]]"
    assert [p.name for p in out.parent.iterdir()] == ["k.json"]
