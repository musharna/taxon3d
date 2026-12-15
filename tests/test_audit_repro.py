"""Reproducibility audit: the same inputs must give byte-identical outputs across runs,
processes and hash seeds (PYTHONHASHSEED).

Two kinds of test live here:

* in-process: call a producer twice with identical inputs and compare the bytes, with a
  positive control that a changed input (or seed) DOES change the bytes, so an equality
  assertion can never pass merely because the producer ignores its input;
* cross-process: run the same producer in fresh interpreters under different PYTHONHASHSEED
  values and compare. That is the only way to observe str-hash randomisation, which is fixed
  for the lifetime of a process and therefore invisible to an in-process repeat.

Nothing here touches the network, Blender, a GPU or Node: the exporters run with
`compress=False, lod=False`, and the only subprocess is the Python interpreter itself, which
is the instrument the hash-seed tests need. A socket guard fails any test that tries to
connect anywhere.

Bugs found are kept as `xfail(strict=True)` tests, so the suite turns red the day one is
fixed and the marker has to be removed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import socket
import subprocess
import sys
import textwrap
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent

# Five seeds are enough to make a hash-order dependency visible with certainty for the inputs
# below (verified: seeds 0 and 1 already disagree), and the result for a fixed seed is itself
# deterministic, so a strict xfail on these seeds cannot flake.
HASH_SEEDS = ("0", "1", "2", "3", "4")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any outbound connection from code under test is a test failure, not a slow pass."""

    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted during a reproducibility test")

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)


def _run_under_hash_seed(code: str, seed: str, data_dir: Path) -> str:
    """Run `code` in a fresh interpreter with PYTHONHASHSEED=seed; return its stdout.

    BIO3D_DATA_DIR points into pytest's tmp dir (a '/tmp/' path, which conftest's DB guard
    accepts) so the child never sees a real database."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("BIO3D_DATABASE_URL", "BIO3D_DB_PATH", "PYTHONHASHSEED")
    }
    env.update(
        PYTHONHASHSEED=seed,
        BIO3D_DATA_DIR=str(data_dir),
        BIO3D_ADMIN_TOKEN="test-token",
        BIO3D_GOLD_RATE="0",
        PYTHONPATH=str(REPO),
    )
    proc = subprocess.run(  # nosec B603 - our own interpreter running a literal snippet
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"seed {seed} child failed:\n{proc.stderr[-3000:]}"
    return proc.stdout.strip().splitlines()[-1]


def _tree_bytes(root: Path) -> dict[str, bytes]:
    """Every file under `root`, keyed by its relative path."""
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# --------------------------------------------------------------------------- recon reliability

# A fake session for app.completeness.recon_reliability_flags, which only needs
# db.query(Model).all() and db.get(ModelOutput, id). Each taxon gets one image_recon and one
# text_native output; `scores` maps taxon -> (recon score, text score).
_RECON_FLAGS_SNIPPET = """
import json
from types import SimpleNamespace as NS
from app import completeness
from app.models import Completeness, Generator, ModelOutput, TraitRubric

SCORES = json.loads({scores!r})
rubrics, outs, comps = [], {{}}, []
gens = [NS(id=1, paradigm="image_recon"), NS(id=2, paradigm="text_native")]
oid = 0
for i, (taxon, (recon, text)) in enumerate(SCORES.items()):
    rubrics.append(NS(task_id=100 + i, taxon=taxon))
    for gid, score in ((1, recon), (2, text)):
        oid += 1
        outs[oid] = NS(id=oid, task_id=100 + i, generator_id=gid, hidden_at=None)
        comps.append(NS(output_id=oid, score=score))

class Q:
    def __init__(self, rows):
        self.rows = rows
    def all(self):
        return list(self.rows)

class DB:
    def query(self, model):
        return Q({{TraitRubric: rubrics, Generator: gens, Completeness: comps}}[model])
    def get(self, model, key):
        assert model is ModelOutput
        return outs.get(key)

print(json.dumps([[f["taxon"], round(f["gap"], 6), f["flag"]]
                  for f in completeness.recon_reliability_flags(DB())]))
"""


def _recon_flags_under(seed: str, scores: dict, tmp_path: Path) -> list:
    code = _RECON_FLAGS_SNIPPET.format(scores=json.dumps(scores))
    return json.loads(_run_under_hash_seed(code, seed, tmp_path))


@pytest.mark.xfail(
    strict=True,
    reason=(
        "completeness.recon_reliability_flags iterates a set of taxon strings and sorts only by "
        "gap, so tied taxa come out in PYTHONHASHSEED order (/api/difficulty.json, /difficulty)"
    ),
)
def test_recon_reliability_flag_order_does_not_depend_on_hash_seed(tmp_path):
    """Completeness scores are coarse checklist fractions, so equal gaps are the common case:
    every taxon where recon and text both score 1.0 has gap 0.0. Those rows must still come out
    in one order, or the /api/difficulty.json payload, the /difficulty table and
    scripts/flag_recon_reliability.py print differently in every worker process."""
    # Positive control: with all-distinct gaps the sort fully determines the order, so every
    # hash seed agrees, and the order is exactly gap-descending.
    distinct = {
        "Zea mays": [0.1, 0.9],  # gap 0.8 -> flagged
        "Rosa canina": [0.4, 0.9],  # gap 0.5 -> flagged
        "Glycine max": [0.7, 0.9],  # gap 0.2
        "Pinus sylvestris": [0.9, 0.9],  # gap 0.0
    }
    expected = [
        ["Zea mays", 0.8, True],
        ["Rosa canina", 0.5, True],
        ["Glycine max", 0.2, False],
        ["Pinus sylvestris", 0.0, False],
    ]
    for seed in HASH_SEEDS[:2]:
        assert _recon_flags_under(seed, distinct, tmp_path) == expected

    # The bug: six taxa that all tie at gap 0.0.
    tied = {
        t: [1.0, 1.0]
        for t in (
            "Amanita muscaria",
            "Zea mays",
            "Rosa canina",
            "Pinus sylvestris",
            "Solanum lycopersicum",
            "Glycine max",
        )
    }
    orders = {seed: _recon_flags_under(seed, tied, tmp_path) for seed in HASH_SEEDS}
    # Same membership and values under every seed: only the ORDER is at stake.
    for rows in orders.values():
        assert sorted(rows) == sorted([t, 0.0, False] for t in tied)
    distinct_orders = {json.dumps(rows) for rows in orders.values()}
    assert len(distinct_orders) == 1, f"order varies with PYTHONHASHSEED: {orders}"


# --------------------------------------------------------------------------- dataset release


def _release_fixture(db_session):
    """The same two-output corpus tests/test_build_dataset_release.py builds."""
    from tests.test_public_export import _mk

    e = _mk(db_session)
    e["o_bad"].license = "CC-BY-4.0"  # in the include set; give it a redistributable licence
    db_session.flush()
    return e


def _store(root: Path):
    from app.storage import LocalStorageBackend

    store = LocalStorageBackend(root)
    store.save("a.glb", b"A")
    store.save("b.glb", b"B")
    store.save("c.glb", b"C")
    return store


def _build_release_at(db_session, store, parent: Path, monkeypatch, wall_clock: float) -> dict:
    """Build release `2026.12-v1` under `parent`, with gzip's clock pinned to `wall_clock`.

    Pinning the clock gzip reads is how two builds made at different times are simulated
    deterministically; it changes nothing but the timestamp gzip would have read anyway."""
    from scripts.build_dataset_release import build_release

    monkeypatch.setattr(gzip, "time", SimpleNamespace(time=lambda: wall_clock))
    return build_release(
        db_session,
        store,
        version="2026.12-v1",
        task_titles=["maize-a"],
        generator_slugs=["lpy"],
        out_dir=parent / "2026.12-v1",
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "build_dataset_release writes the release tarball with tarfile 'w:gz' defaults, so the "
        "gzip header mtime and every member's mtime/uid/uname are the build machine's, not the "
        "data's: identical inputs give a different .tar.gz on every build"
    ),
)
def test_release_tarball_is_byte_identical_for_identical_inputs(db_session, tmp_path, monkeypatch):
    _release_fixture(db_session)
    store = _store(tmp_path / "src")
    first = _build_release_at(db_session, store, tmp_path / "run1", monkeypatch, 1_700_000_000.0)
    second = _build_release_at(db_session, store, tmp_path / "run2", monkeypatch, 1_700_086_400.0)

    # Positive control: every file INSIDE the release is byte-identical across the two builds,
    # and the summary's content hash agrees. The inputs really are the same.
    tree1 = _tree_bytes(tmp_path / "run1" / "2026.12-v1")
    tree2 = _tree_bytes(tmp_path / "run2" / "2026.12-v1")
    assert set(tree1) >= {
        "LICENSE",
        "DATASHEET.md",
        "VERSION",
        "preference_records.json",
        "bundle/rows.json",
        "bundle/manifest.json",
        "bundle/assets/a.glb",
        "bundle/assets/b.glb",
        "bundle/assets/c.glb",
    }
    assert tree1 == tree2
    assert first["sha256"] == second["sha256"] == _sha(tree1["bundle/rows.json"])
    assert first["n_outputs"] == second["n_outputs"] == 3

    # The bug: the published artefact itself is not reproducible.
    tar1 = Path(first["tarball"]).read_bytes()
    tar2 = Path(second["tarball"]).read_bytes()
    assert _sha(tar1) == _sha(tar2)


# --------------------------------------------------------------------------- public bundle export


def test_export_bundle_is_byte_identical_across_runs_and_tracks_its_input(db_session, tmp_path):
    from scripts.export_public import export_bundle

    e = _release_fixture(db_session)
    store = _store(tmp_path / "src")

    def run(out: Path) -> dict:
        return export_bundle(
            db_session,
            store,
            task_titles=["maize-a"],
            generator_slugs=["lpy"],
            out_dir=out,
            posture="redistribute",
            compress=False,
            lod=False,
        )

    m1, m2 = run(tmp_path / "b1"), run(tmp_path / "b2")
    t1, t2 = _tree_bytes(tmp_path / "b1"), _tree_bytes(tmp_path / "b2")
    assert set(t1) == {"rows.json", "manifest.json", "assets/a.glb", "assets/b.glb", "assets/c.glb"}
    assert t1 == t2
    assert m1 == m2
    assert m1["sha256"] == _sha(t1["rows.json"])
    assert m1["licenses"] == {"CC-BY-4.0": 2, "None": 1}
    assert [r["id"] for r in json.loads(t1["rows.json"])["model_output"]] == sorted(
        o.id for o in (e["o_ok"], e["o_self"], e["o_bad"])
    )

    # Positive control: the content hash is not a constant — changing one row changes it.
    e["o_ok"].attribution = "someone else"
    db_session.flush()
    m3 = run(tmp_path / "b3")
    assert m3["sha256"] != m1["sha256"]
    assert m3["counts"] == m1["counts"]


# --------------------------------------------------------------------------- HF dataset export


def test_export_hf_tree_is_byte_identical_across_runs(db_session, tmp_path, monkeypatch):
    """Two exports of the same DB must produce the same files, mesh bytes, JSONL rows, card
    and manifest, so a re-run of a published release can be diffed to prove nothing moved."""
    from app.assets_gen import build_asset
    from app.models import Category, Generator, ModelOutput, Task
    from scripts import export_hf_dataset as hf
    from tests.factories import mark_evaluated

    root = tmp_path / "assets"
    cat = Category(slug="repro-audit-cat", name="Repro audit")
    gen = Generator(slug="repro-audit-gen", name="Repro audit gen", kind="model")
    db_session.add_all([cat, gen])
    db_session.flush()
    task = Task(category_id=cat.id, title="repro-audit-task", prompt="p", active=True)
    db_session.add(task)
    db_session.flush()
    outs = []
    for i, shape in enumerate(("flower", "cell")):
        rel = f"repro/{shape}.glb"
        build_asset(shape, 11 + i, root / rel)
        outs.append(
            ModelOutput(
                task_id=task.id,
                generator_id=gen.id,
                asset_path=rel,
                source="bio3d-arena",
                license=None,
                attribution=f"attr-{shape}",
            )
        )
    db_session.add_all(outs)
    db_session.flush()
    mark_evaluated(db_session, *outs)
    db_session.flush()
    monkeypatch.setattr(hf, "_asset_root", lambda: root)

    def run(out: Path) -> dict:
        return hf.export_hf(
            db_session,
            task_titles=["repro-audit-task"],
            generator_slugs=["repro-audit-gen"],
            out_dir=out,
        )

    m1, m2 = run(tmp_path / "hf1"), run(tmp_path / "hf2")
    t1, t2 = _tree_bytes(tmp_path / "hf1"), _tree_bytes(tmp_path / "hf2")
    assert {f"meshes/{o.id}.glb" for o in outs} <= set(t1)
    assert {"outputs.jsonl", "README.md", "TRANSFORM.md", "manifest.json"} <= set(t1)
    assert t1 == t2
    assert m1 == m2
    assert m1["counts"]["outputs"] == 2 and m1["counts"]["meshes"] == 2
    rows = [json.loads(line) for line in t1["outputs.jsonl"].decode().splitlines()]
    assert [r["output_id"] for r in rows] == sorted(o.id for o in outs)

    # Positive control: the export reflects its input, so equality above is not vacuous.
    outs[0].attribution = "changed"
    db_session.flush()
    run(tmp_path / "hf3")
    assert (tmp_path / "hf3" / "outputs.jsonl").read_bytes() != t1["outputs.jsonl"]


# --------------------------------------------------------------------------- seeded generators


def test_build_asset_is_byte_identical_per_seed_and_varies_across_seeds(tmp_path):
    from app.assets_gen import build_asset

    for shape in ("cell", "flower", "root"):
        a, b, c = (
            tmp_path / f"{shape}-a.glb",
            tmp_path / f"{shape}-b.glb",
            tmp_path / f"{shape}-c.glb",
        )
        meta_a = build_asset(shape, 42, a)
        meta_b = build_asset(shape, 42, b)
        build_asset(shape, 43, c)
        assert a.read_bytes() == b.read_bytes(), shape
        assert meta_a == meta_b
        assert a.read_bytes()[:4] == b"glTF"
        # Positive control: the seed is actually consumed (cell/flower/root all jitter).
        assert a.read_bytes() != c.read_bytes(), shape


def test_molecule_files_are_byte_identical_per_seed(tmp_path):
    from app import molec_gen

    for build, ext in (
        (molec_gen.build_molecule_pdb, "pdb"),
        (molec_gen.build_molecule_sdf, "sdf"),
    ):
        m1 = build(5, tmp_path / f"a.{ext}")
        m2 = build(5, tmp_path / f"b.{ext}")
        m3 = build(6, tmp_path / f"c.{ext}")
        assert (tmp_path / f"a.{ext}").read_bytes() == (tmp_path / f"b.{ext}").read_bytes()
        assert m1 == m2 and m1["seed"] == 5 and m1["format"] == ext
        assert (tmp_path / f"a.{ext}").read_bytes() != (tmp_path / f"c.{ext}").read_bytes()
        assert m3["seed"] == 6


def test_hero_point_cloud_is_identical_per_seed_and_varies_across_seeds(tmp_path):
    from app import hero_points
    from app.assets_gen import build_asset

    build_asset("flower", 7, tmp_path / "f.glb")
    pos, tris = hero_points.mesh_arrays((tmp_path / "f.glb").read_bytes())
    c1 = hero_points.prepare_cloud(pos, tris, n=3000, target=1000, seed=3)
    c2 = hero_points.prepare_cloud(pos, tris, n=3000, target=1000, seed=3)
    c3 = hero_points.prepare_cloud(pos, tris, n=3000, target=1000, seed=4)
    assert json.dumps(c1) == json.dumps(c2)
    assert len(c1) == 1000 and all(len(p) == 3 for p in c1)
    # normalize(): largest half-extent is exactly 1 after rounding to 3 decimals.
    assert max(abs(v) for p in c1 for v in p) == 1.0
    assert c1 != c3


def test_point_cloud_subsample_is_identical_per_seed(tmp_path):
    import numpy as np

    from app import points_convert

    rng = np.random.default_rng(0)
    verts = rng.normal(size=(500, 3))
    g1 = points_convert.array_to_glb(verts, None, max_points=100, seed=1)
    g2 = points_convert.array_to_glb(verts, None, max_points=100, seed=1)
    g3 = points_convert.array_to_glb(verts, None, max_points=100, seed=2)
    assert g1 == g2
    assert g1[:4] == b"glTF"
    assert g1 != g3


def test_bradley_terry_bootstrap_is_seeded(tmp_path):
    from app import ranking

    players = [1, 2, 3]
    matches = [(1, 2)] * 5 + [(2, 1)] * 2 + [(2, 3)] * 4 + [(3, 2)] * 3 + [(1, 3)] * 6 + [(3, 1)]
    groups = list(range(len(matches)))
    r1 = ranking.bradley_terry(players, matches, bootstrap=50, groups=groups)
    r2 = ranking.bradley_terry(players, matches, bootstrap=50, groups=groups)
    assert (r1.scores, r1.lower, r1.upper, r1.n_games) == (
        r2.scores,
        r2.lower,
        r2.upper,
        r2.n_games,
    )
    assert r1.n_games == {1: 14.0, 2: 14.0, 3: 14.0}
    assert r1.scores[1] > r1.scores[2] > r1.scores[3]
    # Positive control: the bootstrap really is driven by the seed, so equality above is earned.
    r3 = ranking.bradley_terry(players, matches, bootstrap=50, groups=groups, seed=999)
    assert r3.scores == r1.scores  # the point fit has no randomness
    assert (r3.lower, r3.upper) != (r1.lower, r1.upper)


def test_seed_int_is_crc32_not_builtin_hash():
    """seed._seed_int feeds every demo asset's RNG; it must be a pure function of its text."""
    from app.seed import _seed_int

    assert _seed_int("rose-bloom", "lpy") == zlib.crc32(b"rose-bloom|lpy") & 0x7FFFFFFF
    assert _seed_int("rose-bloom", "lpy") != _seed_int("rose-bloom", "trellis")


# --------------------------------------------------------------------------- cross-process


_CROSS_PROCESS_SNIPPET = """
import hashlib, json, tempfile
from pathlib import Path

from app import og
from app.assets_gen import build_asset
from app.dataset import voter_pseudonym
from app.main import _avatar_hue
from app.seed import _seed_int
from scripts.calibration_labels import stratified_sample
from scripts.reproduce_board import rebuild

d = Path(tempfile.mkdtemp())
sha = lambda b: hashlib.sha256(b).hexdigest()
out = {}
for shape in ("cell", "flower", "root"):
    build_asset(shape, _seed_int("task", shape), d / f"{shape}.glb")
    out[f"asset:{shape}"] = sha((d / f"{shape}.glb").read_bytes())
out["og:default"] = sha(og.to_png(og.render_default_card()))

def pref(a, b, w, voter):
    return {"a_generator_slug": a, "b_generator_slug": b, "winner": w,
            "criterion": "overall", "voter": voter}
slugs = ["openrouter-x", "fal:trellis", "lpy", "meshy-v6", "hunyuan3d"]
prefs = []
for i, a in enumerate(slugs):
    for j, b in enumerate(slugs):
        if i < j:
            for k in range(3):
                prefs.append(pref(a, b, "a" if (i + k) % 3 else "b", f"v{(i * 7 + j + k) % 5}"))
out["board"] = rebuild(prefs, criterion="overall", bootstrap=30)

verdicts = [
    {"trait_class": cls, "vlm_verdict": v, "id": f"{cls}-{v}-{n}"}
    for cls in ("leaf_shape", "flower_color", "phyllotaxy", "fruit_type")
    for v in ("present_correct", "present_wrong", "absent")
    for n in range(4)
]
out["sample"] = [r["id"] for r in stratified_sample(
    verdicts, per_class=5, classes={"leaf_shape", "phyllotaxy", "fruit_type"}, seed=7)]
out["pseudonym"] = voter_pseudonym("session-abc")
out["hue"] = _avatar_hue("openrouter-x")
print(json.dumps(out, sort_keys=True))
"""


def test_producers_are_identical_under_every_hash_seed(tmp_path):
    """Demo GLBs, the default OG card, the reproduce-board fit (string slugs, voter-clustered
    bootstrap), the calibration sampler (string classes), the voter pseudonym and the avatar hue
    are all computed in fresh interpreters under different PYTHONHASHSEEDs and must agree."""
    results = [
        json.loads(_run_under_hash_seed(_CROSS_PROCESS_SNIPPET, s, tmp_path))
        for s in HASH_SEEDS[:3]
    ]
    first = results[0]
    for other in results[1:]:
        assert other == first

    # Exact values that do not need the child to be right about itself.
    assert first["pseudonym"] == hashlib.sha256(b"session-abc").hexdigest()[:16]
    assert (
        first["hue"]
        == int(hashlib.md5(b"openrouter-x", usedforsecurity=False).hexdigest()[:8], 16) % 360
    )
    board = first["board"]
    assert sorted(r["slug"] for r in board) == sorted(
        ["openrouter-x", "fal:trellis", "lpy", "meshy-v6", "hunyuan3d"]
    )
    assert all(r["n_games"] == 12 for r in board)
    assert [r["bt_score"] for r in board] == sorted((r["bt_score"] for r in board), reverse=True)
    # The sampler visits classes in sorted order and honours `classes` and `per_class`.
    sample = first["sample"]
    assert len(sample) == 15
    assert [s.split("-")[0] for s in sample] == ["fruit_type"] * 5 + ["leaf_shape"] * 5 + [
        "phyllotaxy"
    ] * 5
    # Positive control: the three demo shapes are genuinely different bytes, so "all seeds
    # agree" is a statement about content rather than about three identical empty files.
    assert len({first["asset:cell"], first["asset:flower"], first["asset:root"]}) == 3
