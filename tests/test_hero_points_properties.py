"""Hypothesis properties of `app/hero_points.py`, the hero point-cloud bake helpers.

Each property is one the module's docstrings state or its callers rely on:

- the GLB readers return exactly the VEC3 positions (and in-range triangles) that were packed,
  and refuse anything else with a ValueError;
- every cleaning step (`remove_outliers`, `largest_component`, `crop_base`) returns a subset
  of its input rows, in order, and never invents a point;
- `largest_component` answers the same for a cloud and for that cloud with every point twinned
  (the 2026-12-15 bug: twins drove eps to 0);
- `normalize` centres the bounding box and makes the largest half-extent 1;
- `sample_surface` puts every point inside the bounding box of the triangles it samples;
- `prepare_cloud` returns at most `target` finite points in [-1, 1], rounded as asked.

Derandomized and bounded like tests/test_property_fuzz.py, so a run is the same every time.
No GPU, Blender, subprocess or network is touched.
"""

from __future__ import annotations

import json
import math
import struct

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import hero_points as hp

PROPS = settings(
    max_examples=120,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

# float32-exact coordinates, so a packed GLB reads back equal.
_coord = st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False, width=32)
_vec3 = st.tuples(_coord, _coord, _coord)
# small integer grid: exact twins and exact distances turn up often.
_grid3 = st.tuples(st.integers(-6, 6), st.integers(-6, 6), st.integers(-6, 6))


def _glb(js: dict, binb: bytes) -> bytes:
    body = json.dumps(js).encode()
    body += b" " * (-len(body) % 4)
    return (
        struct.pack("<III", 0x46546C67, 2, 28 + len(body) + len(binb))
        + struct.pack("<II", len(body), 0x4E4F534A)
        + body
        + struct.pack("<II", len(binb), 0x004E4942)
        + binb
    )


def _rows(a: np.ndarray) -> list[tuple]:
    return [tuple(r) for r in a.tolist()]


def _is_ordered_subset(sub: np.ndarray, full: np.ndarray) -> bool:
    it = iter(_rows(full))
    return all(any(r == f for f in it) for r in _rows(sub))


# ------------------------------------------------------------------ GLB readers


@PROPS
@given(st.lists(st.lists(_vec3, min_size=1, max_size=12), min_size=1, max_size=4))
def test_points_arrays_reads_back_every_primitive_s_packed_positions(prims):
    binb, accessors, views, primitives = b"", [], [], []
    for i, verts in enumerate(prims):
        views.append({"byteOffset": len(binb)})
        accessors.append(
            {"bufferView": i, "componentType": 5126, "count": len(verts), "type": "VEC3"}
        )
        primitives.append({"attributes": {"POSITION": i}, "mode": 0})
        binb += struct.pack(f"<{3 * len(verts)}f", *(c for v in verts for c in v))
    js = {"meshes": [{"primitives": primitives}], "accessors": accessors, "bufferViews": views}
    out = hp.points_arrays(_glb(js, binb))
    assert out.dtype == np.float64
    assert out.tolist() == [list(v) for verts in prims for v in verts]


@PROPS
@given(st.lists(_vec3, min_size=1, max_size=12), st.data())
def test_mesh_arrays_reads_back_packed_positions_and_triangles(verts, data):
    n = len(verts)
    tris = data.draw(
        st.lists(st.tuples(*[st.integers(0, n - 1)] * 3), min_size=0, max_size=10), label="tris"
    )
    flat = [i for t in tris for i in t]
    pos = struct.pack(f"<{3 * n}f", *(c for v in verts for c in v))
    idx = struct.pack(f"<{len(flat)}I", *flat)
    js = {
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": len(flat), "type": "SCALAR"},
        ],
        "bufferViews": [{"byteOffset": 0}, {"byteOffset": len(pos)}],
    }
    P, T = hp.mesh_arrays(_glb(js, pos + idx))
    assert P.tolist() == [list(v) for v in verts]
    assert T.reshape(-1, 3).tolist() == [list(t) for t in tris]


@PROPS
@given(
    st.sampled_from(["SCALAR", "VEC2", "VEC3", "VEC4"]),
    st.sampled_from([5120, 5121, 5122, 5123, 5125, 5126]),
    st.integers(0, 6),
    st.integers(0, 64),
    st.integers(0, 16),
)
def test_a_position_accessor_of_any_shape_reads_as_three_columns_or_is_refused(
    ptype, ctype, count, binlen, offset
):
    js = {
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [{"bufferView": 0, "componentType": ctype, "count": count, "type": ptype}],
        "bufferViews": [{"byteOffset": offset}],
    }
    data = _glb(js, bytes(range(binlen)))
    for reader in (hp.points_arrays, hp.mesh_arrays):
        try:
            out = reader(data)
        except ValueError:
            continue
        pts = out if reader is hp.points_arrays else out[0]
        assert pts.ndim == 2 and pts.shape == (count, 3)


# ------------------------------------------------------------- cleaning steps


@PROPS
@given(st.lists(_grid3, min_size=0, max_size=80), st.integers(1, 6), st.floats(0.5, 4.0))
def test_remove_outliers_keeps_an_ordered_non_empty_subset(rows, k, ratio):
    pts = np.array(rows, dtype=float).reshape(-1, 3)
    out = hp.remove_outliers(pts, k=k, ratio=ratio)
    assert _is_ordered_subset(out, pts)
    assert (len(out) > 0) == (len(pts) > 0)


@PROPS
@given(st.lists(_grid3, min_size=2, max_size=80), st.sampled_from([1.0, 1.5, 3.0, 6.0]))
def test_largest_component_keeps_an_ordered_subset(rows, eps_mult):
    pts = np.array(rows, dtype=float)
    out = hp.largest_component(pts, eps_mult=eps_mult, min_size=1)
    assert 0 < len(out) <= len(pts)
    assert _is_ordered_subset(out, pts)


@PROPS
@given(
    st.lists(_grid3, min_size=2, max_size=60),
    st.integers(2, 4),
    st.sampled_from([1.0, 1.5, 3.0, 6.0]),
)
def test_largest_component_is_the_same_for_a_cloud_and_its_twinned_copy(rows, times, eps_mult):
    pts = np.array(rows, dtype=float)
    once = hp.largest_component(pts, eps_mult=eps_mult, min_size=1)
    twinned = hp.largest_component(np.repeat(pts, times, axis=0), eps_mult=eps_mult, min_size=1)
    assert twinned.tolist() == np.repeat(once, times, axis=0).tolist()


@PROPS
@given(
    st.lists(_grid3, min_size=0, max_size=60),
    st.floats(0.0, 0.95),
    st.sampled_from([None, 0, 1, 2]),
)
def test_crop_base_keeps_an_ordered_subset_inside_the_uncropped_band(rows, frac, up_axis):
    pts = np.array(rows, dtype=float).reshape(-1, 3)
    out = hp.crop_base(pts, frac, up_axis)
    assert _is_ordered_subset(out, pts)
    if len(pts) == 0 or frac == 0:
        assert out is pts
        return
    ax = int(np.argmax(np.ptp(pts, 0))) if up_axis is None else up_axis
    lo, hi = pts[:, ax].min(), pts[:, ax].max()
    cut = frac * (hi - lo)
    v = out[:, ax]
    # One end is cropped by `cut`, the other end is kept whole.
    assert ((v >= lo + cut).all() and (hi in v)) or ((v <= hi - cut).all() and (lo in v))


# ------------------------------------------------------- normalize / sampling


@PROPS
@given(st.lists(_vec3, min_size=1, max_size=60))
def test_normalize_centres_the_box_and_makes_the_largest_half_extent_one(rows):
    pts = np.array(rows, dtype=float)
    out = hp.normalize(pts)
    assert out.shape == pts.shape
    if np.ptp(pts, 0).max() == 0:
        assert (out == 0).all()
        return
    assert math.isclose(float(np.abs(out).max()), 1.0, rel_tol=1e-12)
    assert np.allclose(out.max(0) + out.min(0), 0.0, atol=1e-9)


@PROPS
@given(
    st.lists(_grid3, min_size=3, max_size=12),
    st.data(),
    st.integers(1, 200),
    st.integers(0, 2**31),
)
def test_sample_surface_stays_in_the_sampled_triangles_box_and_repeats_by_seed(rows, data, n, seed):
    P = np.array(rows, dtype=float)
    m = len(P)
    tris = np.array(
        data.draw(
            st.lists(st.tuples(*[st.integers(0, m - 1)] * 3), min_size=1, max_size=8),
            label="tris",
        )
    )
    try:
        out = hp.sample_surface(P, tris, n, seed)
    except ValueError as e:
        assert "zero surface area" in str(e)
        return
    used = P[np.unique(tris)]
    assert out.shape == (n, 3)
    assert (out >= used.min(0) - 1e-9).all() and (out <= used.max(0) + 1e-9).all()
    assert out.tolist() == hp.sample_surface(P, tris, n, seed).tolist()


@settings(PROPS, max_examples=40)
@given(
    st.lists(_grid3, min_size=20, max_size=120),
    st.integers(5, 60),
    st.integers(0, 4),
    st.booleans(),
)
def test_prepare_cloud_is_bounded_finite_and_rounded(rows, target, decimals, isolate):
    pts = np.array(rows, dtype=float)
    cloud = hp.prepare_cloud(pts, None, target=target, decimals=decimals, isolate_main=isolate)
    assert 0 < len(cloud) <= target
    json.dumps(cloud, allow_nan=False)  # what the bake script writes must be valid JSON
    for p in cloud:
        assert len(p) == 3
        for c in p:
            assert -1.0 <= c <= 1.0
            assert round(c, decimals) == c
