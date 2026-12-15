"""Cross-module property tests: invariants that hold only if two or more modules agree.

Each test states a round trip, an idempotence, an ordering or a conservation law that spans
modules, and lets Hypothesis (a pinned dev dependency) search for an input that breaks it. Every
property is checked with exact values where the value is known, and every test carries a positive
control: an input where the property is seen to do real work, so a test that passes vacuously (no
image resized, no vote counted, no output kept) fails instead.

The groups:

* GLB rewrite pipeline: `texture_downscale` and `mesh_lod.texture_lod` rewrite the binary chunk;
  `hero_points`, `mesh_compress`, `mesh_lod` and `texture_audit` read it. A rewrite must leave
  every reader's answer unchanged except the image bytes. `points_convert` writes clouds the same
  readers must read back.
* Votes into rankings: `matchmaking` picks a ballot, `service.resolve_kballot` expands it, and
  `ranking` scores it; `service._matches_for_scope`, `service.head_to_head_record` and
  `kingdoms` must count the same votes the same way.
* Licence gates: `licensing`, `sourcing`, `public_export` and `config` each answer part of "may
  this ship", and must not contradict each other.

Nothing here touches a GPU, Blender, a subprocess or the network: GLBs are built in memory,
databases are private in-memory SQLite, and every Hypothesis run is derandomized with no example
database.
"""

from __future__ import annotations

import io
import json
import random
import struct

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

from app import (
    config,
    hero_points,
    kingdoms,
    licensing,
    matchmaking,
    mesh_compress,
    mesh_lod,
    public_export,
    ranking,
    service,
    sourcing,
    texture_audit,
    texture_downscale,
)
from app.models import KBallot, ModelOutput, Rating
from app.points_convert import array_to_glb, stand_up_z
from tests._service_db import cat, close_db, crit, gen, new_db, out, task, vote


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[
            HealthCheck.too_slow,
            HealthCheck.data_too_large,
            HealthCheck.function_scoped_fixture,
        ],
    )


FAST = _settings(200)
SLOW = _settings(40)


# =============================================================================== GLB pipeline

_FLOAT = 5126
_U16 = 5123
_U32 = 5125


def _png(w: int, h: int, mode: str, rgb: tuple[int, int, int]) -> bytes:
    """A real PNG whose pixels vary (a flat image would make the WebP re-encode trivially
    small and hide a bookkeeping error behind a coincidence of sizes). Seeded noise in the
    first channel keeps the PNG large, as a photographic texture is."""
    bands = len(mode)
    arr = np.empty((h, w, bands), dtype=np.uint8)
    arr[..., 0] = np.random.RandomState(rgb[0] + 7 * w + h).randint(0, 256, (h, w))
    arr[..., 1], arr[..., 2] = rgb[1], rgb[2]
    if bands == 4:
        arr[..., 3] = 200
    im = Image.fromarray(arr, mode)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def build_glb(prims: list[dict], images: list[bytes], order: list[int], pads: list[int]) -> bytes:
    """A GLB laid out by hand: one view per accessor and per image, in the order `order` gives,
    images placed after `pads[i]` bytes of slack (geometry views stay 4-aligned, as glTF
    requires of a float or uint32 accessor). One mesh per primitive, one material per image,
    plus one achromatic material when there are no images."""
    pieces: list[tuple[str, int, bytes]] = []  # (kind, owner index, bytes)
    accessors: list[dict] = []
    meshes: list[dict] = []
    for pi, pr in enumerate(prims):
        pos = np.ascontiguousarray(pr["positions"], dtype=np.float32)
        acc_pos = len(accessors)
        accessors.append(
            {
                "componentType": _FLOAT,
                "type": "VEC3",
                "count": int(len(pos)),
                "min": pos.min(0).tolist(),
                "max": pos.max(0).tolist(),
            }
        )
        pieces.append(("acc", acc_pos, pos.tobytes()))
        prim = {"attributes": {"POSITION": acc_pos}, "mode": pr["mode"]}
        if pr.get("indices") is not None:
            idx = np.ascontiguousarray(pr["indices"])
            acc_idx = len(accessors)
            accessors.append(
                {
                    "componentType": _U16 if idx.dtype == np.uint16 else _U32,
                    "type": "SCALAR",
                    "count": int(idx.size),
                }
            )
            pieces.append(("acc", acc_idx, idx.tobytes()))
            prim["indices"] = acc_idx
        if images:
            prim["material"] = pi % len(images)
        meshes.append({"primitives": [prim]})
    for ii, data in enumerate(images):
        pieces.append(("img", ii, data))

    views: list[dict] = [None] * len(pieces)  # type: ignore[list-item]
    blob = bytearray()
    for slot, k in enumerate(order):
        kind, _owner, data = pieces[k]
        if kind == "acc":
            blob.extend(b"\x00" * (-len(blob) % 4))
        else:
            blob.extend(b"\x00" * pads[slot % len(pads)])
        views[k] = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        blob.extend(data)
    for k, (kind, owner, _data) in enumerate(pieces):
        if kind == "acc":
            accessors[owner]["bufferView"] = k
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(meshes)))}],
        "nodes": [{"mesh": i} for i in range(len(meshes))],
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    if images:
        img_views = [k for k, (kind, _o, _d) in enumerate(pieces) if kind == "img"]
        gltf["images"] = [{"bufferView": v, "mimeType": "image/png"} for v in img_views]
        gltf["textures"] = [{"source": i} for i in range(len(images))]
        gltf["materials"] = [
            {"pbrMetallicRoughness": {"baseColorTexture": {"index": i}}} for i in range(len(images))
        ]
    else:
        gltf["materials"] = [{"pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1]}}]
    raw = json.dumps(gltf).encode()
    raw += b" " * (-len(raw) % 4)
    body = bytes(blob) + b"\x00" * (-len(blob) % 4)
    chunks = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    chunks += struct.pack("<II", len(body), 0x004E4942) + body
    return b"glTF" + struct.pack("<II", 2, 12 + len(chunks)) + chunks


def _image_bytes(glb: bytes) -> list[bytes]:
    """Each image's bytes, read through the file's own bufferViews."""
    js = mesh_compress.glb_json(glb)
    jlen = struct.unpack("<I", glb[12:16])[0]
    blen = struct.unpack("<I", glb[20 + jlen : 24 + jlen])[0]
    blob = glb[28 + jlen : 28 + jlen + blen]
    out_ = []
    for im in js.get("images", []):
        v = js["bufferViews"][im["bufferView"]]
        out_.append(blob[v.get("byteOffset", 0) : v.get("byteOffset", 0) + v["byteLength"]])
    return out_


def _readers(glb: bytes) -> dict:
    """Every reader's answer about a GLB, except the image bytes."""
    js = mesh_compress.glb_json(glb)
    tri_prims = [
        m["primitives"][0] for m in js.get("meshes", []) if m["primitives"][0]["mode"] == 4
    ]
    answer = {
        "signature": mesh_compress.structural_signature(glb),
        "triangles": mesh_lod.triangle_count(glb),
        "geometry_only": texture_audit.is_geometry_only_glb(glb),
        "points": hero_points.points_arrays(glb).tolist(),
    }
    if tri_prims:
        pos, tris = hero_points.mesh_arrays(glb)
        answer["mesh"] = (pos.tolist(), tris.tolist())
    return answer


@st.composite
def glb_layouts(draw):
    n_prims = draw(st.integers(1, 3))
    prims = []
    for _ in range(n_prims):
        n = draw(st.integers(3, 9))
        pos = np.array(
            draw(
                st.lists(
                    st.tuples(*[st.integers(-50, 50)] * 3).map(lambda t: [c / 4 for c in t]),
                    min_size=n,
                    max_size=n,
                )
            ),
            dtype=np.float32,
        )
        mode = draw(st.sampled_from([4, 0]))
        indices = None
        if mode == 4 and draw(st.booleans()):
            n_tris = draw(st.integers(1, 5))
            dtype = draw(st.sampled_from([np.uint16, np.uint32]))
            indices = np.array(
                draw(st.lists(st.integers(0, n - 1), min_size=3 * n_tris, max_size=3 * n_tris)),
                dtype=dtype,
            )
        elif mode == 4:
            pos = pos[: (len(pos) // 3) * 3]
        prims.append({"positions": pos, "mode": mode, "indices": indices})
    images = []
    for _ in range(draw(st.integers(0, 3))):
        w, h = draw(st.integers(1, 40)), draw(st.integers(1, 40))
        mode = draw(st.sampled_from(["RGB", "RGBA"]))
        images.append(_png(w, h, mode, (draw(st.integers(0, 255)), 40, 200)))
    n_pieces = sum(1 + (p["indices"] is not None) for p in prims) + len(images)
    order = draw(st.permutations(range(n_pieces)))
    pads = draw(st.lists(st.integers(0, 3), min_size=1, max_size=4))
    max_dim = draw(st.integers(1, 48))
    return prims, images, list(order), pads, max_dim


@FAST
@given(glb_layouts())
def test_texture_downscale_changes_only_image_bytes_for_every_reader(layout):
    """`downscale_glb` re-lays-out every bufferView. Its docstring's own warning: an offset that
    shifts by one byte does not raise, it renders garbage geometry. So every reader of the
    rewritten file (hero_points positions/triangles, mesh_lod triangles, mesh_compress signature,
    texture_audit colour verdict) must give exactly the answer it gave on the source, every
    image must come back at `target_size`, and an image within the cap must be byte-identical."""
    prims, images, order, pads, max_dim = layout
    glb = build_glb(prims, images, order, pads)
    before = _readers(glb)

    rewritten, stats = texture_downscale.downscale_glb(glb, max_dim=max_dim)

    assert _readers(rewritten) == before
    expected = [
        texture_downscale.target_size(Image.open(io.BytesIO(b)).size, max_dim) for b in images
    ]
    n_resized = sum(e is not None for e in expected)
    assert stats["resized"] == n_resized
    assert stats["resized"] + stats["skipped"] == len(images)
    if n_resized == 0:
        assert rewritten is glb  # nothing to do: the very same object, never re-encoded
        return
    js = mesh_compress.glb_json(rewritten)
    assert struct.unpack("<I", rewritten[8:12])[0] == len(rewritten)
    for src, new, want, meta in zip(images, _image_bytes(rewritten), expected, js["images"]):
        if want is None:
            assert new == src
            assert meta["mimeType"] == "image/png"
        else:
            assert Image.open(io.BytesIO(new)).size == want
            assert meta["mimeType"] == "image/webp"
    assert stats["bytes_saved"] == max(0, len(glb) - len(rewritten))


def test_texture_downscale_positive_control_moves_views_and_keeps_geometry():
    """An image laid out BEFORE the geometry shrinks, so every geometry view after it must move.
    If the reader comparison above were blind (e.g. read the source twice), this would still
    show the offsets changed while the positions did not."""
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    idx = np.array([0, 1, 2], dtype=np.uint16)
    glb = build_glb(
        [{"positions": pos, "mode": 4, "indices": idx}],
        [_png(32, 16, "RGB", (10, 20, 30))],
        order=[2, 0, 1],
        pads=[1],
    )
    src_views = mesh_compress.glb_json(glb)["bufferViews"]
    rewritten, stats = texture_downscale.downscale_glb(glb, max_dim=8)
    new_views = mesh_compress.glb_json(rewritten)["bufferViews"]
    assert stats["resized"] == 1
    assert src_views[2]["byteOffset"] == 1  # the image, after one byte of slack
    assert src_views[0]["byteOffset"] > src_views[2]["byteOffset"]
    # Re-laid-out in view-index order: positions (36 B), indices (6 B), pad to 4, the image.
    assert [v["byteOffset"] for v in new_views] == [0, 36, 44]
    assert [v["byteLength"] for v in new_views[:2]] == [36, 6]
    p, t = hero_points.mesh_arrays(rewritten)
    assert p.tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    assert t.tolist() == [[0, 1, 2]]
    assert Image.open(io.BytesIO(_image_bytes(rewritten)[0])).size == (8, 4)


@SLOW
@given(glb_layouts())
def test_texture_downscale_is_idempotent(layout):
    """A second pass at the same cap finds every image within it and returns its input as is:
    re-encoding an already-downscaled WebP would cost fidelity again for no bytes."""
    prims, images, order, pads, max_dim = layout
    once, _ = texture_downscale.downscale_glb(
        build_glb(prims, images, order, pads), max_dim=max_dim
    )
    twice, stats = texture_downscale.downscale_glb(once, max_dim=max_dim)
    assert twice is once
    assert stats == {"resized": 0, "skipped": len(images), "bytes_saved": 0}


def test_texture_downscale_idempotence_positive_control():
    """The first pass did resize (so the second pass's no-op is not just a file with no image)."""
    glb = build_glb(
        [{"positions": np.eye(3, dtype=np.float32), "mode": 0, "indices": None}],
        [_png(30, 30, "RGBA", (1, 2, 3))],
        order=[0, 1],
        pads=[0],
    )
    once, s1 = texture_downscale.downscale_glb(glb, max_dim=10)
    assert s1["resized"] == 1 and once is not glb
    twice, s2 = texture_downscale.downscale_glb(once, max_dim=10)
    assert twice is once and s2 == {"resized": 0, "skipped": 1, "bytes_saved": 0}


@SLOW
@given(glb_layouts())
def test_texture_lod_passes_the_gate_it_shares_with_the_geometry_tier(layout):
    """`texture_lod` is `downscale_glb` at `LOD_TEXTURE_MAX_DIM` held to `check_lod`. Whatever it
    returns must be smaller than its source, and `check_lod` (signature + triangle floor) must
    accept it: the texture tier removes no triangle and drops no attribute."""
    prims, images, order, pads, _ = layout
    # One texture far over the cap, beside the drawn ones (all within 40 px, so left as is).
    big = [_png(2000, 50, "RGB", (9, 9, 9))] + images
    glb = build_glb(prims, big, list(range(len(order) + 1)), pads)
    lod = mesh_lod.texture_lod(glb)
    assert lod is not None
    assert len(lod) < len(glb)
    mesh_lod.check_lod(glb, lod)
    assert mesh_lod.triangle_count(lod) == mesh_lod.triangle_count(glb)
    assert Image.open(io.BytesIO(_image_bytes(lod)[0])).size == (768, 19)


def test_texture_lod_positive_control_and_a_no_op():
    """A 1600-px texture comes back reduced and accepted; a file whose images are all within
    the cap has nothing to ship (None)."""
    tri = {"positions": np.eye(3, dtype=np.float32), "mode": 4, "indices": None}
    big = build_glb([tri], [_png(1600, 40, "RGB", (200, 0, 0))], [0, 1], [0])
    lod = mesh_lod.texture_lod(big)
    assert lod is not None and len(lod) < len(big)
    mesh_lod.check_lod(big, lod)
    assert Image.open(io.BytesIO(_image_bytes(lod)[0])).size == (768, 19)
    small = build_glb([tri], [_png(700, 40, "RGB", (200, 0, 0))], [0, 1], [0])
    assert mesh_lod.texture_lod(small) is None


@FAST
@given(glb_layouts())
def test_triangle_count_from_json_agrees_with_the_triangles_hero_points_reads(layout):
    """Two modules count the same triangles two ways: `mesh_lod.triangle_count` from accessor
    counts in the JSON chunk alone, `hero_points.mesh_arrays` from the index bytes. On any
    well-formed triangle GLB they must agree (the LOD triangle floor is computed one way, the
    hero cloud sampled the other)."""
    prims, images, order, pads, _ = layout
    glb = build_glb(prims, images, order, pads)
    expected = sum(
        (p["indices"].size if p["indices"] is not None else len(p["positions"])) // 3
        for p in prims
        if p["mode"] == 4
    )
    assert mesh_lod.triangle_count(glb) == expected
    if any(p["mode"] == 4 for p in prims):
        assert len(hero_points.mesh_arrays(glb)[1]) == expected


def test_triangle_count_positive_control():
    pos = np.zeros((6, 3), dtype=np.float32)
    glb = build_glb(
        [
            {"positions": pos, "mode": 4, "indices": np.arange(6, dtype=np.uint32)},
            {"positions": pos, "mode": 4, "indices": None},
            {"positions": pos, "mode": 0, "indices": None},
        ],
        [],
        order=[0, 1, 2, 3],
        pads=[0],
    )
    assert mesh_lod.triangle_count(glb) == 4
    assert len(hero_points.mesh_arrays(glb)[1]) == 4


_coords = st.integers(-1000, 1000).map(lambda v: v / 8)


@FAST
@given(
    st.lists(st.tuples(_coords, _coords, _coords), min_size=1, max_size=40, unique=True),
    st.integers(1, 50),
    st.integers(0, 3),
)
def test_points_glb_keeps_each_point_with_its_own_colour_through_the_subsample(pts, cap, seed):
    """`array_to_glb` subsamples above `max_points` and says colours "ride along the subsample".
    Reading the GLB back with `hero_points` (positions) and the COLOR_0 accessor must give pairs
    that were pairs in the input, exactly min(N, cap) of them, all distinct; the other readers
    must see a POINTS cloud: no triangles, a COLOR_0 attribute, and not a colourless blob."""
    verts = np.array(pts, dtype=float)
    colours = np.array(
        [[(i * 7) % 256, (i * 13) % 256, (i * 29) % 256, 255] for i in range(len(verts))],
        dtype=np.uint8,
    )
    glb = array_to_glb(verts, colours, max_points=cap, seed=seed)
    got = hero_points.points_arrays(glb)
    js, binb = hero_points._parse_glb(glb)
    col_acc = js["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]
    got_col = hero_points._accessor(js, binb, col_acc)
    by_point = {
        tuple(v): tuple(c) for v, c in zip(verts.astype(np.float32).tolist(), colours.tolist())
    }
    assert len(got) == min(len(verts), cap)
    assert len({tuple(p) for p in got.tolist()}) == len(got)
    for p, c in zip(got.tolist(), got_col.tolist()):
        assert by_point[tuple(p)] == tuple(int(x) for x in c)
    assert mesh_lod.triangle_count(glb) == 0
    assert mesh_compress.structural_signature(glb)["attributes"] == ("COLOR_0", "POSITION")
    assert texture_audit.is_geometry_only_glb(glb) is False
    # Positive control: the same cloud without colours is the flat blob the vote pool excludes.
    bare = array_to_glb(verts, None, max_points=cap, seed=seed)
    assert mesh_compress.structural_signature(bare)["attributes"] == ("POSITION",)
    assert texture_audit.is_geometry_only_glb(bare) is True


@FAST
@given(st.lists(st.tuples(_coords, _coords, _coords), min_size=1, max_size=30))
def test_up_axis_z_round_trips_through_the_points_reader_centred(pts):
    """`stand_up_z` is "the single source of the up-axis convention"; `array_to_glb(up_axis='z')`
    must write exactly its output, and the cloud must come back bbox-centred at the origin."""
    verts = np.array(pts, dtype=float)
    got = hero_points.points_arrays(array_to_glb(verts, up_axis="z"))
    want = stand_up_z(verts).astype(np.float32)
    assert sorted(map(tuple, got.tolist())) == sorted(map(tuple, want.astype(float).tolist()))
    np.testing.assert_allclose((got.min(0) + got.max(0)) / 2, 0.0, atol=1e-3)


def test_up_axis_positive_control():
    """+Z-up (x, y, z) -> (x, z, -y), recentred: a vertical pole stands along +Y."""
    got = hero_points.points_arrays(array_to_glb(np.array([[0, 0, 0], [0, 0, 4.0]]), up_axis="z"))
    assert sorted(map(tuple, got.tolist())) == [(0.0, -2.0, 0.0), (0.0, 2.0, 0.0)]


# ====================================================================== votes into rankings

_PARADIGM = "image_recon"


def _arena(n_gens: int, n_tasks: int = 1, cat_slugs=("plants",)):
    """A private DB: one criterion, `n_gens` same-paradigm generators, one output per generator
    per task, tasks spread over the given categories in turn."""
    db = new_db()
    c = crit(db)
    cats = [cat(db, s) for s in cat_slugs]
    gens = [gen(db, f"g{i}", paradigm=_PARADIGM) for i in range(n_gens)]
    tasks = [task(db, cats[i % len(cats)]) for i in range(n_tasks)]
    outs = {(t.id, g.id): out(db, t, g) for t in tasks for g in gens}
    return db, c, cats, gens, tasks, outs


def _elo_sum(db) -> float:
    return sum(r.elo for r in db.query(Rating).all())


@SLOW
@given(
    st.lists(st.one_of(st.none(), st.integers(0, 3)), min_size=1, max_size=6),
    st.integers(4, 6),
    st.integers(0, 10_000),
)
def test_kballots_conserve_comparisons_elo_and_matches(bests, n_gens, seed):
    """matchmaking.pick_quad -> service.resolve_kballot -> apply_vote/ranking.elo_update ->
    service._matches_for_scope, over a run of ballots. Conservation laws across all four:

    * each resolved ballot with a winner adds K-1 = 3 relations, so the outputs' comparison
      counts grow by exactly 2 per relation and the winner's by 3;
    * Elo is zero-sum: the ratings still add up to 1000 per rated generator;
    * the ratings' game counts add up to 2 per relation;
    * the Bradley-Terry match list holds exactly those relations, winner first, each ballot's
      three in one bootstrap group (at the ballot cluster level);
    * an "all bad" ballot (None) adds nothing anywhere."""
    random.seed(seed)
    db, c, _cats, gens, (t,), outs = _arena(n_gens)
    gen_of = {o.id: o.generator_id for o in outs.values()}
    expected_matches: list[tuple[int, int]] = []
    expected_groups: list[int] = []
    for i, pick in enumerate(bests):
        quad = matchmaking.pick_quad(db, t)
        assert quad is not None and len({o.generator_id for o in quad}) == 4
        ids = [o.id for o in quad]
        before = {o.id: o.n_comparisons for o in quad}
        ballot = KBallot(
            task_id=t.id, criterion_id=c.id, session_id=f"s{i}", output_ids_json=json.dumps(ids)
        )
        db.add(ballot)
        db.flush()
        best = None if pick is None else ids[pick]
        n = service.resolve_kballot(db, ballot, best, f"s{i}")
        db.flush()
        assert ballot.resolved is True and ballot.best_output_id == best
        if best is None:
            assert n == 0
            assert {o.id: o.n_comparisons for o in quad} == before
            continue
        assert n == 3
        assert {o.id: o.n_comparisons - before[o.id] for o in quad} == {
            oid: (3 if oid == best else 1) for oid in ids
        }
        for loser in ids:
            if loser != best:
                expected_matches.append((gen_of[best], gen_of[loser]))
                expected_groups.append(ballot.id)

    relations = len(expected_matches)
    assert sum(o.n_comparisons for o in outs.values()) == 2 * relations
    ratings = db.query(Rating).all()
    assert sum(r.n_games for r in ratings) == 2 * relations
    assert _elo_sum(db) == pytest.approx(1000.0 * len(ratings), abs=1e-6)

    old_level = config.BT_CLUSTER_LEVEL
    config.BT_CLUSTER_LEVEL = "ballot"
    try:
        matches, groups = service._matches_for_scope(db, c.id)
    finally:
        config.BT_CLUSTER_LEVEL = old_level
    assert matches == expected_matches
    assert groups == expected_groups
    close_db(db)


def test_kballot_conservation_positive_control():
    """One ballot, best = the first shown: three relations, the winner's Elo up by the exact
    sequential-update amount, the three losers down by the rest, sum unchanged."""
    random.seed(0)
    db, c, _cats, _gens, (t,), _outs = _arena(4)
    quad = matchmaking.pick_quad(db, t)
    ids = [o.id for o in quad]
    ballot = KBallot(
        task_id=t.id, criterion_id=c.id, session_id="s", output_ids_json=json.dumps(ids)
    )
    db.add(ballot)
    db.flush()
    assert service.resolve_kballot(db, ballot, ids[0], "s") == 3
    db.flush()
    by_gen = {r.generator_id: r for r in db.query(Rating).all()}
    best = by_gen[quad[0].generator_id]
    assert best.n_games == 3
    # Textbook Elo, K=32, applied loser by loser: 1000 -> 1016 -> 1031.264 -> 1045.828.
    assert round(best.elo, 6) == 1045.82782
    assert sorted(round(by_gen[o.generator_id].elo, 6) for o in quad[1:]) == [
        984.0,
        984.736307,
        985.435873,
    ]
    assert _elo_sum(db) == pytest.approx(4000.0, abs=1e-9)
    assert [o.n_comparisons for o in quad] == [3, 1, 1, 1]
    close_db(db)


_vote_rows = st.lists(
    st.tuples(
        st.integers(0, 3),  # task
        st.integers(0, 3),  # generator in slot a
        st.integers(0, 3),  # generator in slot b
        st.sampled_from(["a", "b", "tie", "bad"]),
        st.integers(0, 2),  # voter
    ),
    min_size=0,
    max_size=25,
)


def _cast(db, c, outs, tasks, gens, rows):
    for ti, ga, gb, winner, voter_i in rows:
        t = tasks[ti]
        vote(
            db,
            outs[(t.id, gens[ga].id)],
            outs[(t.id, gens[gb].id)],
            c,
            winner,
            session=f"v{voter_i}",
        )


def _admissible(rows):
    """The comparisons any board may count: not 'bad', not a generator against itself."""
    return [r for r in rows if r[3] != "bad" and r[1] != r[2]]


@SLOW
@given(_vote_rows)
def test_head_to_head_is_antisymmetric_and_conserves_the_matches_bt_fits(rows):
    """`head_to_head_record` (the model page) and `_matches_for_scope` (the Bradley-Terry fit)
    read one scan of the same votes. For every pair of generators, G's wins against O are O's
    losses against G and their ties and games agree; summed over all generators, the decisive
    wins are the fit's decisive matches, games are twice the admissible comparisons, and the
    fit with ties splits each tie into one win each way."""
    db, c, _cats, gens, tasks, outs = _arena(4, n_tasks=4)
    _cast(db, c, outs, tasks, gens, rows)
    gids = [g.id for g in gens]
    rec = {g: {r["opponent_id"]: r for r in service.head_to_head_record(db, g)} for g in gids}
    adm = _admissible(rows)
    for g in gids:
        for o, r in rec[g].items():
            mirror = rec[o][g]
            assert (r["wins"], r["losses"], r["ties"], r["games"]) == (
                mirror["losses"],
                mirror["wins"],
                mirror["ties"],
                mirror["games"],
            )
            assert r["games"] == sum(1 for x in adm if {gids[x[1]], gids[x[2]]} == {g, o})
    decisive, _ = service._matches_for_scope(db, c.id, include_ties=False)
    with_ties, groups = service._matches_for_scope(db, c.id)
    n_ties = sum(1 for x in adm if x[3] == "tie")
    assert len(decisive) == len(adm) - n_ties
    assert len(with_ties) == len(decisive) + 2 * n_ties == len(groups)
    assert sum(r["wins"] for g in gids for r in rec[g].values()) == len(decisive)
    assert sum(r["games"] for g in gids for r in rec[g].values()) == 2 * len(adm)
    close_db(db)


def test_head_to_head_positive_control():
    """g0 beats g1 twice, ties once; a self-match and a 'bad' are not counted anywhere."""
    db, c, _cats, gens, tasks, outs = _arena(4, n_tasks=4)
    _cast(
        db,
        c,
        outs,
        tasks,
        gens,
        [
            (0, 0, 1, "a", 0),
            (1, 1, 0, "b", 1),
            (2, 0, 1, "tie", 0),
            (3, 0, 0, "a", 0),
            (0, 0, 1, "bad", 2),
        ],
    )
    g0, g1 = gens[0].id, gens[1].id
    assert service.head_to_head_record(db, g0) == [
        {"opponent_id": g1, "wins": 2, "losses": 0, "ties": 1, "games": 3, "win_pct": 2.5 / 3}
    ]
    assert service.head_to_head_record(db, g1) == [
        {"opponent_id": g0, "wins": 0, "losses": 2, "ties": 1, "games": 3, "win_pct": 0.5 / 3}
    ]
    matches, _ = service._matches_for_scope(db, c.id)
    assert matches == [(g0, g1), (g0, g1), (g0, g1), (g1, g0)]
    close_db(db)


_KINGDOM_CATS = ("plants", "synthetic-plants", "fungi", "animals")


@SLOW
@given(_vote_rows)
def test_kingdoms_partition_the_global_board(rows):
    """Every category slug here is mapped to exactly one kingdom (`kingdoms.KINGDOM_OF`), so the
    kingdom-scoped match lists, which `/leaderboard?kingdom=` fits, must partition the
    all-kingdoms list: same multiset, nothing counted twice, nothing dropped. The same holds
    for the players each scope ranks."""
    db, c, _cats, gens, tasks, outs = _arena(4, n_tasks=4, cat_slugs=_KINGDOM_CATS)
    _cast(db, c, outs, tasks, gens, rows)
    global_matches, _ = service._matches_for_scope(db, c.id)
    union: list[tuple[int, int]] = []
    players: set[int] = set()
    for k in kingdoms.KINGDOMS:
        ids = kingdoms.category_ids_for_kingdom(db, k)
        m, g = service._matches_for_scope(db, c.id, category_ids=ids)
        assert len(m) == len(g)
        union += m
        players |= set(service._players_for_scope(db, category_ids=ids))
    assert sorted(union) == sorted(global_matches)
    assert players == set(service._players_for_scope(db))
    close_db(db)


def test_kingdom_partition_positive_control():
    """Two votes in two kingdoms, one in a category no kingdom maps: the kingdoms split the
    first two, and only the global board sees the third."""
    db, c, _cats, gens, tasks, outs = _arena(
        2, n_tasks=3, cat_slugs=("synthetic-plants", "fungi", "unmapped")
    )
    _cast(db, c, outs, tasks, gens, [(0, 0, 1, "a", 0), (1, 1, 0, "a", 0), (2, 0, 1, "a", 0)])
    g0, g1 = gens[0].id, gens[1].id
    plants = kingdoms.category_ids_for_kingdom(db, "plants")
    fungi = kingdoms.category_ids_for_kingdom(db, "fungi")
    assert service._matches_for_scope(db, c.id, category_ids=plants)[0] == [(g0, g1)]
    assert service._matches_for_scope(db, c.id, category_ids=fungi)[0] == [(g1, g0)]
    assert service._matches_for_scope(db, c.id, category_ids=set())[0] == []
    assert service._matches_for_scope(db, c.id)[0] == [(g0, g1), (g1, g0), (g0, g1)]
    close_db(db)


@SLOW
@given(_vote_rows.filter(lambda r: len(_admissible(r)) > 0), st.integers(0, 10_000))
def test_a_slot_swap_does_not_move_the_board(rows, seed):
    """Which slot an output was shown in is randomized (`pick_pair`), so it must not matter: a
    database where every comparison's outputs are swapped and its winner flipped must give the
    same matches, the same bootstrap groups, the same cached `Rating` rows after
    `recompute_scope`, and Bradley-Terry scores whose mean is the scale's base (the fit
    normalizes strengths to geometric mean 1)."""
    flip = {"a": "b", "b": "a", "tie": "tie", "bad": "bad"}
    boards = []
    for variant in (rows, [(t, b, a, flip[w], v) for t, a, b, w, v in rows]):
        db, c, _cats, gens, tasks, outs = _arena(4, n_tasks=4)
        _cast(db, c, outs, tasks, gens, variant)
        random.seed(seed)
        service.recompute_scope(db, c, None)
        cached = {
            r.generator_id: (r.bt_score, r.bt_lower, r.bt_upper, r.n_games)
            for r in db.query(Rating).all()
        }
        boards.append((service._matches_for_scope(db, c.id), cached))
        close_db(db)
    (m0, g0), cached0 = boards[0]
    (m1, g1), cached1 = boards[1]
    # A tie is split into (a, b), (b, a) in slot order, so the list order may differ; the
    # multiset, and which bootstrap cluster each match is in, may not.
    assert sorted(zip(g0, m0)) == sorted(zip(g1, m1))
    assert cached0.keys() == cached1.keys()
    for gid, row in cached0.items():
        assert cached1[gid][3] == row[3]
        assert cached1[gid][:3] == pytest.approx(row[:3], abs=1e-6)
    scores = [v[0] for v in cached0.values()]
    assert len(scores) == 4
    assert sum(scores) / len(scores) == pytest.approx(ranking.BT_BASE, abs=1e-6)
    assert sum(v[3] for v in cached0.values()) == 2 * len(m0)


def test_slot_swap_positive_control():
    """The swap is not a no-op on the votes: slot a's winner becomes slot b's, and the fit
    still credits the same generator, with a real gap between winner and loser."""
    db, c, _cats, gens, tasks, outs = _arena(2, n_tasks=1)
    _cast(db, c, outs, tasks, gens, [(0, 1, 0, "b", 0)] * 3)
    service.recompute_scope(db, c, None)
    by_gen = {r.generator_id: r for r in db.query(Rating).all()}
    g0, g1 = gens[0].id, gens[1].id
    assert service._matches_for_scope(db, c.id)[0] == [(g0, g1)] * 3
    assert by_gen[g0].bt_score > 1000.0 > by_gen[g1].bt_score
    assert by_gen[g0].bt_score + by_gen[g1].bt_score == pytest.approx(2000.0, abs=1e-9)
    assert (by_gen[g0].n_games, by_gen[g1].n_games) == (3, 3)
    close_db(db)


_STAT_ROWS = st.lists(
    st.tuples(
        st.integers(0, 4),  # task (tasks 0..3 active, one per kingdom category; 4 retired)
        st.integers(0, 2),  # generator in slot a
        st.integers(0, 2),  # generator in slot b
        st.sampled_from(["a", "b", "tie", "bad"]),
        st.booleans(),  # a gold attention check
    ),
    max_size=15,
)


def _kingdom_db(rows, hidden: set[int], cat_slugs=_KINGDOM_CATS):
    """Tasks over the given categories plus one retired task, one output per generator per
    task (the outputs listed in `hidden` withdrawn), and the votes `rows` describes."""
    import datetime as dt

    db = new_db()
    c = crit(db)
    cats = [cat(db, s) for s in cat_slugs]
    gens = [gen(db, f"g{i}", paradigm=_PARADIGM) for i in range(3)]
    tasks = [task(db, cats[i % len(cats)]) for i in range(len(cat_slugs))]
    tasks.append(task(db, cats[0], active=False))
    outs = {}
    n = 0
    for t in tasks:
        for g in gens:
            o = out(db, t, g, source=f"src{n % 3}:x")
            if n in hidden:
                o.hidden_at = dt.datetime(2026, 1, 1)
            outs[(t.id, g.id)] = o
            n += 1
    db.flush()
    for ti, ga, gb, winner, gold in rows:
        t = tasks[min(ti, len(tasks) - 1)]
        vote(db, outs[(t.id, gens[ga].id)], outs[(t.id, gens[gb].id)], c, winner, is_gold=gold)
    db.flush()
    return db


@SLOW
@given(_STAT_ROWS, st.sets(st.integers(0, 14), max_size=4))
def test_kingdom_scoped_counts_add_up_to_the_all_kingdoms_count_in_every_module(rows, hidden):
    """Three modules each scope a count by kingdom through `kingdoms`: the scope bar
    (`service.kingdom_scope_stats`: tasks, votes), the /dataset page
    (`dataset.dataset_composition`: outputs, and its own by-kingdom bar) and the export
    (`dataset.build_preference_records`: votes). With every category mapped to a kingdom, each
    count summed over the kingdoms must equal its all-kingdoms count, and the all-kingdoms
    by-kingdom bar must equal each kingdom's own total."""
    from app import dataset

    db = _kingdom_db(rows, hidden)
    ids = {k: kingdoms.category_ids_for_kingdom(db, k) for k in kingdoms.KINGDOMS}

    every = service.kingdom_scope_stats(db, "all")
    per = [service.kingdom_scope_stats(db, k) for k in kingdoms.KINGDOMS]
    assert every["tasks"] == sum(p["tasks"] for p in per) == len(_KINGDOM_CATS)
    assert every["votes"] == sum(p["votes"] for p in per) == len(rows)

    comp_all = dataset.dataset_composition(db)
    comp = {k: dataset.dataset_composition(db, ids[k]) for k in kingdoms.KINGDOMS}
    assert comp_all["n_outputs"] == sum(c_["n_outputs"] for c_ in comp.values())
    assert {b["key"]: b["count"] for b in comp_all["by_kingdom"]} == {
        k: comp[k]["n_outputs"] for k in kingdoms.KINGDOMS
    }
    assert comp_all["n_outputs"] == len([i for i in range(12) if i not in hidden])

    export_all = dataset.build_preference_records(db)
    export_ids = sorted(
        r["comparison_id"]
        for k in kingdoms.KINGDOMS
        for r in dataset.build_preference_records(db, kingdom=k)["votes"]
    )
    assert export_ids == sorted(r["comparison_id"] for r in export_all["votes"])
    assert export_all["n_votes"] == len(export_all["votes"])
    close_db(db)


def test_kingdom_scoped_counts_positive_control():
    """One vote in each of two kingdoms, one gold vote, one vote on a withdrawn output: the
    scope bar counts all four, the export ships the two clean ones, each in its own kingdom."""
    from app import dataset

    db = _kingdom_db(
        [(0, 0, 1, "a", False), (2, 1, 2, "b", False), (3, 0, 1, "a", True), (1, 0, 1, "a", False)],
        hidden={3},  # task 1's first output
    )
    assert service.kingdom_scope_stats(db, "plants")["votes"] == 2
    assert service.kingdom_scope_stats(db, "fungi")["votes"] == 1
    assert service.kingdom_scope_stats(db, "animals")["votes"] == 1
    assert service.kingdom_scope_stats(db, "all")["votes"] == 4
    plants = dataset.build_preference_records(db, kingdom="plants")["votes"]
    fungi = dataset.build_preference_records(db, kingdom="fungi")["votes"]
    assert [(r["category"], r["generator_a"], r["generator_b"], r["winner"]) for r in plants] == [
        ("plants", "g0", "g1", "a")
    ]
    assert [(r["category"], r["winner"]) for r in fungi] == [("fungi", "b")]
    assert dataset.build_preference_records(db, kingdom="animals")["n_votes"] == 0
    assert dataset.build_preference_records(db)["n_votes"] == 2
    comp = dataset.dataset_composition(db)
    assert comp["n_outputs"] == 11
    assert [b["count"] for b in comp["by_kingdom"]] == [5, 3, 3]
    close_db(db)


# ======================================================================== licence gates

_LICENCE_LABELS = st.one_of(
    st.none(),
    st.sampled_from(
        sorted(licensing.REDISTRIBUTABLE_LICENSES)
        + [
            "by",
            "by-sa",
            "by-nc",
            "by-nd",
            "cc0",
            "CC-BY 4.0",
            "cc by-nc 4.0",
            "CC-BY-NC-ND 4.0",
            "All rights reserved",
            "",
            "odbl-1.0",
            "public domain",
            "CC0 1.0 (Sketchfab, a)",
        ]
    ),
    st.text(max_size=12),
)
_SOURCES = st.sampled_from(
    sorted(public_export.HARD_EXCLUDE_SOURCES)
    + [
        "bio3d-arena",
        "commissioned",
        "agentic:x",
        "procedural:lpy",
        "api:tripo",
        "recon:sam",
        "frontier:other",
        "found:sketchfab",
        "crops3d",
        "objaverse",
    ]
)


@SLOW
@given(st.lists(st.tuples(_SOURCES, _LICENCE_LABELS), min_size=1, max_size=12))
def test_export_postures_nest_and_the_redistribute_set_passes_the_licence_gate(outputs):
    """`public_export` decides a bundle in two steps that call `licensing` separately: the
    posture filter narrows the include set, and `check_licenses` raises on any output it
    cannot clear. The redistribute set must be inside the display set, must contain no
    hard-excluded source, and must pass `check_licenses` (a posture that lets through an
    output the gate then refuses would abort every redistribute export)."""
    db = new_db()
    t = task(db, cat(db, "plants"))
    g = gen(db, "g0")
    ids = {out(db, t, g, source=s, license=lic).id for s, lic in outputs}
    kept = {}
    for posture in ("redistribute", "display"):
        inc = public_export.IncludeSet(output_ids=set(ids))
        public_export.filter_include_for_posture(db, inc, posture, gated=set())
        kept[posture] = inc.output_ids
    assert kept["redistribute"] <= kept["display"] <= ids
    public_export.check_licenses(db, kept["redistribute"])
    for oid in kept["redistribute"]:
        o = db.get(ModelOutput, oid)
        assert o.source not in public_export.HARD_EXCLUDE_SOURCES
        assert not public_export.is_commercial_model(o.source)
        assert public_export.is_own_output(o.source) or (
            licensing.normalize_license(o.license) in licensing.REDISTRIBUTABLE_LICENSES
        )
    close_db(db)


def test_export_postures_positive_control():
    """Each posture keeps and drops what it should, and the gate refuses what redistribute
    dropped for its licence."""
    db = new_db()
    t = task(db, cat(db, "plants"))
    g = gen(db, "g0")
    own = out(db, t, g, source="commissioned", license=None).id
    odbl = out(db, t, g, source="found:x", license="odbl 1.0").id
    nc = out(db, t, g, source="found:x", license="by-nc").id
    api = out(db, t, g, source="api:tripo", license=None).id
    xfrog = out(db, t, g, source="found:xfrog", license="CC0").id
    kept = {}
    for posture in ("redistribute", "display"):
        inc = public_export.IncludeSet(output_ids={own, odbl, nc, api, xfrog})
        public_export.filter_include_for_posture(db, inc, posture, gated={odbl})
        kept[posture] = inc.output_ids
    assert kept == {"redistribute": {own}, "display": {own, api}}
    inc = public_export.IncludeSet(output_ids={odbl})
    public_export.filter_include_for_posture(db, inc, "redistribute", gated=set())
    assert inc.output_ids == {odbl}  # 'odbl 1.0' normalizes to the allowlisted 'ODbL-1.0'
    with pytest.raises(public_export.LicenseError) as e:
        public_export.check_licenses(db, {own, nc})
    assert str(e.value) == f"output {nc}: non-redistributable license 'by-nc'"
    close_db(db)


@pytest.mark.parametrize("code", sorted(sourcing._SKETCHFAB_SHORT_CODES))
def test_sketchfab_codes_get_one_answer_from_sourcing_and_licensing(code):
    """`scripts/source_objaverse.py` keeps a crop set "clean CC" with `sourcing.public_safe`;
    the export gate later asks `licensing.normalize_license(x) in REDISTRIBUTABLE_LICENSES`. On
    the Sketchfab short codes both modules claim to understand, the two must agree, or a set
    sourced as public-safe is refused at export (or the reverse)."""
    allow = licensing.normalize_license(code) in licensing.REDISTRIBUTABLE_LICENSES
    assert sourcing.public_safe(code) is allow
    assert sourcing.classify_license(code) == "host"
    assert allow is (code in {"by", "by-sa", "cc0"})  # positive and negative control in one


@pytest.mark.parametrize(
    "slug,ds", sorted({**sourcing.SCAN_DATASETS, **sourcing.VOLUMETRIC_DATASETS}.items())
)
def test_scan_dataset_licences_get_one_answer_from_sourcing_and_licensing(slug, ds):
    """The licence string each scan dataset is registered with is read by both gates."""
    allow = licensing.normalize_license(ds["license"]) in licensing.REDISTRIBUTABLE_LICENSES
    assert sourcing.public_safe(ds["license"]) is allow
    assert allow is (slug != "crops3d")  # the one NC-ND dataset, kept internal


def test_hidden_and_excluded_sets_nest_across_config_and_export():
    """`public_export` says its hard excludes cover what `config` hides from the app; a source
    or generator hidden from every page must never be publishable either."""
    assert config.APP_HIDDEN_SOURCES <= public_export.HARD_EXCLUDE_SOURCES
    assert public_export.PUBLIC_EXCLUDED_GENERATORS <= config.APP_HIDDEN_GENERATOR_SLUGS
    # Positive control: the inclusion is strict in both cases, so it is a real constraint.
    assert public_export.HARD_EXCLUDE_SOURCES - config.APP_HIDDEN_SOURCES == {
        "procedural:demeter",
        "procedural:agrigen",
    }
    assert config.APP_HIDDEN_GENERATOR_SLUGS - public_export.PUBLIC_EXCLUDED_GENERATORS == {
        "trellis",
        "hunyuan3d",
    }


def test_every_ingestable_format_is_stored_with_its_own_content_type():
    """`ingest.ALLOWED_FORMATS` is what an upload may be; `storage.content_type_for` is what S3
    serves it as. An accepted format with no entry would be served as octet-stream, which a
    browser downloads instead of handing to the viewer."""
    from app import ingest, storage

    for ext in sorted(ingest.ALLOWED_FORMATS):
        for spelled in (ext, ext.upper()):
            assert storage.content_type_for(f"uploads/x.{spelled}") != "application/octet-stream"
    assert storage.content_type_for("uploads/x.glb") == "model/gltf-binary"
    assert storage.content_type_for("uploads/x.ply") == "application/octet-stream"  # control


_BOARD_SLUGS = st.sampled_from(
    sorted(__import__("app.variants", fromlist=["FAMILY_OF"]).FAMILY_OF) + ["a", "b", "c"]
)


@FAST
@given(
    st.lists(
        st.tuples(_BOARD_SLUGS, st.integers(800, 1200), st.integers(0, 150), st.integers(0, 30)),
        max_size=10,
        unique_by=lambda r: r[0],
    )
)
def test_variant_nesting_conserves_rows_and_ranks_only_the_top_level(raw):
    """`variants.nest_variants` folds re-hosts under one representative and re-ranks with
    `ranking.rank_by_ci`. No row may be lost or duplicated, each family appears once at the top
    with its highest-scoring member, and the ranks are exactly the CI ranks of the top level."""
    from app import variants

    rows = [
        {
            "slug": s,
            "bt_score": float(sc),
            "bt_lower": float(sc - w),
            "bt_upper": float(sc + w),
            "n_games": n,
        }
        for s, sc, w, n in raw
    ]
    top = variants.nest_variants([dict(r) for r in rows])
    flat = [r["slug"] for r in top] + [c["slug"] for r in top for c in r.get("children", [])]
    assert sorted(flat) == sorted(r["slug"] for r in rows)
    fams = [variants.family_of(r["slug"]) for r in top]
    assert len(fams) == len(set(fams))
    for r in top:
        assert all(c["bt_score"] <= r["bt_score"] for c in r.get("children", []))
        assert all(
            variants.family_of(c["slug"]) == variants.family_of(r["slug"])
            for c in r.get("children", [])
        )
        assert all(
            c["podium"] is False and c["variant_of"] == r["slug"] for c in r.get("children", [])
        )
    assert [r["rank"] for r in top] == ranking.rank_by_ci(
        [(r["bt_lower"], r["bt_upper"]) for r in top]
    )
    assert [r["bt_score"] for r in top] == sorted((r["bt_score"] for r in top), reverse=True)


def test_variant_nesting_positive_control():
    from app import variants

    rows = [
        {
            "slug": "fal:trellis",
            "bt_score": 1100.0,
            "bt_lower": 1090.0,
            "bt_upper": 1110.0,
            "n_games": 5,
        },
        {
            "slug": "replicate:trellis",
            "bt_score": 1200.0,
            "bt_lower": 1150.0,
            "bt_upper": 1250.0,
            "n_games": 5,
        },
        {"slug": "a", "bt_score": 900.0, "bt_lower": 880.0, "bt_upper": 920.0, "n_games": 5},
    ]
    top = variants.nest_variants(rows)
    assert [(r["slug"], r["rank"], r["podium"]) for r in top] == [
        ("replicate:trellis", 1, True),
        ("a", 2, True),
    ]
    assert [c["slug"] for c in top[0]["children"]] == ["fal:trellis"]


# ============================================ texture audit -> stored flag -> Mode-A board


def _flag_like_the_script(o: ModelOutput, glb: bytes) -> None:
    """What scripts/flag_untextured.py stores for one output: the texture_audit verdict as
    meta_json["untextured"], kept beside the row's other keys."""
    meta = json.loads(o.meta_json) if o.meta_json else {}
    if texture_audit.is_geometry_only_glb(glb):
        meta["untextured"] = True
    else:
        meta.pop("untextured", None)
    o.meta_json = json.dumps(meta)


@SLOW
@given(st.lists(st.lists(st.booleans(), min_size=1, max_size=3), min_size=3, max_size=3))
def test_a_generator_leaves_the_board_iff_every_output_audits_colourless(coloured):
    """texture_audit (reads the GLB) -> the flag the script stores -> sourcing (reads the flag)
    -> service.untextured_generator_ids -> the Bradley-Terry match list and player set. A
    generator is out of Mode-A exactly when every one of its outputs renders as a flat blob;
    one coloured output keeps it in, and its votes count."""
    db = new_db()
    c = crit(db)
    k = cat(db, "plants")
    gens = [gen(db, f"g{i}") for i in range(3)]
    cloud = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    rgba = np.array([[200, 30, 30, 255]] * 3, dtype=np.uint8)
    tasks = {}
    outs_by_gen: dict[int, list[ModelOutput]] = {g.id: [] for g in gens}
    for gi, flags in enumerate(coloured):
        for ti, has_colour in enumerate(flags):
            if ti not in tasks:
                tasks[ti] = task(db, k)
            o = out(db, tasks[ti], gens[gi])
            _flag_like_the_script(o, array_to_glb(cloud, rgba if has_colour else None))
            outs_by_gen[gens[gi].id].append(o)
    db.flush()
    for ti, t in tasks.items():
        here = [o for g in gens for o in outs_by_gen[g.id] if o.task_id == t.id]
        for a, b in zip(here, here[1:]):
            vote(db, a, b, c, "a")
    expected_out = {gens[gi].id for gi, flags in enumerate(coloured) if not any(flags)}
    assert service.untextured_generator_ids(db) == expected_out
    players = set(service._players_for_scope(db))
    assert players == {g.id for g in gens} - expected_out
    for w, loser in service._matches_for_scope(db, c.id)[0]:
        assert w in players and loser in players
    close_db(db)


def test_untextured_pipeline_positive_control():
    """g0 has only colourless clouds, g1 one coloured among colourless ones: g0 leaves the
    board with its votes, g1 stays."""
    db = new_db()
    c = crit(db)
    k = cat(db, "plants")
    g0, g1 = gen(db, "g0"), gen(db, "g1")
    cloud = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    rgba = np.array([[200, 30, 30, 255]] * 3, dtype=np.uint8)
    t1, t2 = task(db, k), task(db, k)
    a1, a2 = out(db, t1, g0), out(db, t2, g0)
    b1, b2 = out(db, t1, g1), out(db, t2, g1)
    for o, col in ((a1, None), (a2, None), (b1, rgba), (b2, None)):
        _flag_like_the_script(o, array_to_glb(cloud, col))
    assert [json.loads(o.meta_json) for o in (a1, a2, b1, b2)] == [
        {"untextured": True},
        {"untextured": True},
        {},
        {"untextured": True},
    ]
    vote(db, a1, b1, c, "a")
    assert service.untextured_generator_ids(db) == {g0.id}
    assert service._matches_for_scope(db, c.id)[0] == []
    assert service._players_for_scope(db) == [g1.id]
    close_db(db)


def _one_vote_board(meta_json: str):
    """g0 beats g1 once; g1's output carries `meta_json`. Returns the BT match list."""
    db = new_db()
    c = crit(db)
    t = task(db, cat(db, "plants"))
    a = out(db, t, gen(db, "g0"))
    b = out(db, t, gen(db, "g1"), meta_json=meta_json)
    vote(db, a, b, c, "a")
    try:
        return service._matches_for_scope(db, c.id)[0], (a.generator_id, b.generator_id)
    finally:
        close_db(db)


def test_an_unreadable_meta_json_is_left_out_of_the_board_pass_not_raised():
    """The documented behaviour #311 built: one output whose meta_json does not parse is
    logged and counts neither way, and the board is still computed."""
    matches, (g0, g1) = _one_vote_board("{")
    assert matches == [(g0, g1)]
    assert _one_vote_board('{"untextured": true}')[0] == []  # control: a real flag excludes


@pytest.mark.xfail(
    strict=True,
    raises=AttributeError,
    reason=(
        "sourcing.is_untextured_output calls .get on any parsed meta_json, so a JSON non-object "
        "('null', '[]', '3') raises AttributeError past untextured_flag and aborts every Mode-A "
        "board pass"
    ),
)
def test_a_meta_json_that_parses_to_a_non_object_is_left_out_like_an_unparseable_one():
    """`untextured_flag` promises None for "an output whose meta_json cannot be read", so a
    batch pass skips that one row. A meta_json that parses to something other than an object
    has no flags to read either; it must be handled like the unparseable row above, not take
    down `untextured_generator_ids` and with it /leaderboard, recompute, /api/next and the
    judge work lists."""
    for meta_json in ("null", "[]", "3", '"x"'):
        matches, (g0, g1) = _one_vote_board(meta_json)
        assert matches == [(g0, g1)], meta_json


def test_the_ballot_lod_url_reads_the_flag_the_export_stamps():
    """The export stamps meta_json["lod"] on rows it built an LOD for; the ballot advertises
    /media/o/{id}.lod.glb only for those, and only for GLBs (mesh_lod.is_lod_candidate)."""
    from types import SimpleNamespace as NS

    from app.routes.vote import _arena_lod_url

    assert _arena_lod_url(NS(id=7, asset_format="glb", meta_json='{"lod": true}')) == (
        "/media/o/7.lod.glb"
    )
    assert _arena_lod_url(NS(id=7, asset_format="pdb", meta_json='{"lod": true}')) is None
    for unflagged in ('{"lod": false}', "{}", "", "{", "[]", "null"):
        assert _arena_lod_url(NS(id=7, asset_format="glb", meta_json=unflagged)) is None


@pytest.mark.xfail(
    strict=True,
    raises=AttributeError,
    reason=(
        "routes/vote._arena_lod_url calls .get on a meta_json that parses to a scalar "
        "('3', '\"x\"', 'true'), so every ballot that draws the output 500s instead of "
        "falling back to the full mesh"
    ),
)
def test_a_scalar_meta_json_falls_back_to_the_full_mesh():
    """Its docstring: "A missing or unparseable flag yields None, so the ballot silently keeps
    today's behaviour of fetching the full mesh." It already does for '{', '[]' and 'null'
    (control above); a scalar has no flag either."""
    from types import SimpleNamespace as NS

    from app.routes.vote import _arena_lod_url

    for scalar in ("3", '"x"', "true"):
        assert _arena_lod_url(NS(id=7, asset_format="glb", meta_json=scalar)) is None, scalar
