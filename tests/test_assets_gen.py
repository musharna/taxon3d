"""app.assets_gen: the seed is checked before anything is written, and a write is atomic.

Two regressions found by the 2026-12-15 correctness review, each beside a positive control:

* ``build_asset(shape, None, path)`` handed ``None`` to ``np.random.default_rng``, which reads it
  as "seed from OS entropy", so a GLB nobody can reproduce was written over ``path`` before
  ``int(seed)`` in the provenance dict raised ``TypeError``. The caller saw a failure and a file.
* Both builders let trimesh ``open(path, "wb")`` the destination, which truncates it before the
  bytes go in. A write that fails part-way (a full disk, a file-size quota) left a truncated GLB
  where the previous good asset was, and a server reading ``ASSET_DIR`` during a reseed could
  serve a half-written file. The quota case is reproduced for real with ``RLIMIT_FSIZE`` in a
  child Python; nothing is mocked.

Nothing here touches a GPU, Blender or the network.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import trimesh

from app.assets_gen import build_asset, build_degenerate
from app.ingest import validate_asset

REPO = Path(__file__).resolve().parents[1]

SHAPES = ["cell", "flower", "root", "protein", "molecule", "blob"]

# (shape, min nodes, max nodes) read off the generator: cell is membrane + nucleus, flower is a
# center plus 5-8 petals, root 4-7 segments, protein 8-15 residues, molecule 3-5 atoms, and any
# other name is the one-node blob fallback.
NODE_RANGES = [
    ("cell", 2, 2),
    ("flower", 6, 9),
    ("root", 4, 7),
    ("protein", 8, 15),
    ("molecule", 3, 5),
    ("blob", 1, 1),
    ("", 1, 1),
    ("Flower", 1, 1),  # names are case-sensitive: anything else is the blob
    ("é-ü-🌸", 1, 1),
]


def _load(path: Path) -> trimesh.Scene:
    return trimesh.load(path, file_type="glb", process=False)


# --- seed is checked before anything is written ------------------------------------------------


@pytest.mark.parametrize("bad", [None, 1.5, "7", b"7", [1, 2]])
def test_non_integer_seed_raises_typeerror_and_writes_nothing(tmp_path, bad):
    out = tmp_path / "a.glb"
    with pytest.raises(TypeError):
        build_asset("cell", bad, out)
    assert not out.exists()


def test_none_seed_leaves_an_existing_asset_untouched(tmp_path):
    out = tmp_path / "a.glb"
    build_asset("flower", 3, out)
    before = out.read_bytes()
    with pytest.raises(TypeError):
        build_asset("flower", None, out)
    assert out.read_bytes() == before


@pytest.mark.parametrize("bad", [-1, -(2**40)])
def test_negative_seed_raises_valueerror_and_writes_nothing(tmp_path, bad):
    out = tmp_path / "a.glb"
    with pytest.raises(ValueError):
        build_asset("cell", bad, out)
    assert not out.exists()


@pytest.mark.parametrize("seed", [0, 1, 2**31 - 1, 2**64 + 5, np.int64(9), np.uint32(9)])
def test_integer_seeds_build_and_are_recorded_as_int(tmp_path, seed):
    out = tmp_path / "a.glb"
    meta = build_asset("cell", seed, out)
    assert meta["seed"] == int(seed)
    assert type(meta["seed"]) is int
    assert json.loads(json.dumps(meta)) == meta  # stored as meta_json by app.seed
    assert out.read_bytes()[:4] == b"glTF"


def test_numpy_and_python_seed_of_same_value_build_the_same_bytes(tmp_path):
    a, b = tmp_path / "a.glb", tmp_path / "b.glb"
    build_asset("protein", 9, a)
    build_asset("protein", np.int64(9), b)
    assert a.read_bytes() == b.read_bytes()


# --- atomic write -------------------------------------------------------------------------------

_QUOTA_CHILD = textwrap.dedent(
    """
    import resource, signal, sys
    from pathlib import Path
    sys.path.insert(0, sys.argv[1])
    from app.assets_gen import build_asset, build_degenerate
    out, which, limit = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)  # EFBIG as an OSError, not a kill
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, resource.RLIM_INFINITY))
    try:
        if which == "asset":
            build_asset("flower", 5, out)
        else:
            build_degenerate(out)
    except OSError as exc:
        print("OSError", exc.errno)
        sys.exit(0)
    print("no error")
    sys.exit(3)
    """
)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_FSIZE semantics")
@pytest.mark.parametrize("which,limit", [("asset", 4096), ("degenerate", 256)])
def test_a_write_that_fails_part_way_keeps_the_previous_asset(tmp_path, which, limit):
    out = tmp_path / "gold" / "x.glb"
    out.parent.mkdir()
    previous = b"previous good asset " * 4  # under every limit, so the child can't hit it here
    out.write_bytes(previous)
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _QUOTA_CHILD, str(REPO), str(out), which, str(limit)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.startswith("OSError")
    assert out.read_bytes() == previous
    assert sorted(p.name for p in out.parent.iterdir()) == ["x.glb"]  # no temp file left


def test_overwrite_replaces_an_existing_asset_whole(tmp_path):
    out = tmp_path / "a.glb"
    out.write_bytes(b"x" * 1_000_000)  # longer than any GLB built here
    meta = build_asset("molecule", 4, out)
    assert validate_asset(out.read_bytes(), "glb")["vertices"] == meta["vertices"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.glb"]


def test_out_path_that_is_a_directory_raises_and_leaves_no_temp_file(tmp_path):
    out = tmp_path / "a.glb"
    out.mkdir()
    with pytest.raises(IsADirectoryError):
        build_asset("cell", 1, out)
    with pytest.raises(IsADirectoryError):
        build_degenerate(out)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.glb"]
    assert list(out.iterdir()) == []


def test_missing_parent_directories_are_created(tmp_path):
    out = tmp_path / "seed" / "deep" / "a.glb"
    build_asset("root", 2, out)
    deg = tmp_path / "gold" / "deep" / "b.glb"
    build_degenerate(deg)
    assert out.is_file() and deg.is_file()


def test_unicode_and_spaced_paths_round_trip(tmp_path):
    out = tmp_path / "téssa 🌸" / "pétale ü.glb"
    meta = build_asset("flower", 11, out)
    assert validate_asset(out.read_bytes(), "glb")["vertices"] == meta["vertices"]


# --- table-driven shape structure ---------------------------------------------------------------


@pytest.mark.parametrize("shape,lo,hi", NODE_RANGES)
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 41, 2**31 - 1])
def test_node_count_per_shape_is_in_range(tmp_path, shape, lo, hi, seed):
    out = tmp_path / "a.glb"
    meta = build_asset(shape, seed, out)
    scene = _load(out)
    assert lo <= len(scene.geometry) <= hi
    assert meta == {
        "shape": shape,
        "seed": seed,
        "vertices": sum(len(g.vertices) for g in scene.geometry.values()),
        "generated": True,
    }


def test_unknown_shape_builds_the_same_blob_as_blob(tmp_path):
    a, b = tmp_path / "a.glb", tmp_path / "b.glb"
    build_asset("blob", 7, a)
    build_asset("not-a-shape", 7, b)
    assert a.read_bytes() == b.read_bytes()


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_passes_ingest_with_the_vertex_count_it_reports(tmp_path, shape):
    out = tmp_path / "a.glb"
    meta = build_asset(shape, 5, out)
    stats = validate_asset(out.read_bytes(), "glb")
    assert stats["vertices"] == meta["vertices"] > 0


def test_root_segments_hang_below_the_origin(tmp_path):
    out = tmp_path / "a.glb"
    build_asset("root", 6, out)
    for g in _load(out).geometry.values():
        assert g.vertices[:, 1].max() < 0.0


def test_degenerate_is_one_small_triangle_that_passes_ingest(tmp_path):
    out = tmp_path / "bad.glb"
    meta = build_degenerate(out)
    assert meta == {"degenerate": True, "vertices": 3, "generated": True}
    scene = _load(out)
    (mesh,) = scene.geometry.values()
    assert len(mesh.vertices) == 3 and len(mesh.faces) == 1
    assert mesh.extents.max() <= 0.08 + 1e-9
    assert validate_asset(out.read_bytes(), "glb") == {"kind": "mesh", "vertices": 3, "meshes": 1}
    again = tmp_path / "again.glb"
    build_degenerate(again)
    assert again.read_bytes() == out.read_bytes()


def test_degenerate_is_far_smaller_than_any_real_asset(tmp_path):
    bad = tmp_path / "bad.glb"
    build_degenerate(bad)
    for shape in SHAPES:
        good = tmp_path / f"{shape}.glb"
        build_asset(shape, 1, good)
        assert _load(good).extents.max() > 5 * _load(bad).extents.max()


def test_written_asset_has_the_same_mode_as_any_other_new_file(tmp_path):
    plain = tmp_path / "plain.bin"
    plain.write_bytes(b"x")
    out = tmp_path / "a.glb"
    build_asset("cell", 1, out)
    deg = tmp_path / "b.glb"
    build_degenerate(deg)
    assert out.stat().st_mode == plain.stat().st_mode
    assert deg.stat().st_mode == plain.stat().st_mode


def test_bool_seed_is_recorded_as_int(tmp_path):
    meta = build_asset("cell", True, tmp_path / "a.glb")
    assert meta["seed"] == 1 and type(meta["seed"]) is int


def test_longest_legal_file_name_still_writes(tmp_path):
    out = tmp_path / ("n" * 251 + ".glb")  # 255 bytes: NAME_MAX on Linux filesystems
    build_asset("cell", 1, out)
    build_degenerate(out)
    assert sorted(p.name for p in tmp_path.iterdir()) == [out.name]
