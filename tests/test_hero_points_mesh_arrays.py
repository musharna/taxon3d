"""Exact-value tests for `hero_points.mesh_arrays` (#195).

`mesh_arrays` reads a reconstruction mesh: for every triangle-mode primitive with a POSITION
accessor, its first three position columns and its triangles (its index accessor, or its
vertices in order when it has none), each primitive's indices shifted past the vertices of
the primitives before it. Its tests read one primitive, so the nightly left 25 of its 101
mutants alive: which primitives are skipped (another mode, no attributes, no POSITION), that
a skip goes on to the next primitive, the running vertex offset, the integer dtype of the
triangles, the bound at exactly the vertex count, an empty index accessor, the stacking axis
and every message could change with no test failing.

Each GLB below is packed with `struct` from literal numbers, each result is compared whole
(dtype and every value) and each refusal compares its type and whole message beside a mesh
that reads.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from app import hero_points as hp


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


def _f(rows: list[list[float]]) -> bytes:
    return struct.pack(f"<{sum(map(len, rows))}f", *(v for r in rows for v in r))


# Three primitives of 3, 4 and 3 vertices. B's positions are VEC4 (the fourth column must be
# dropped); C has no index accessor, so its triangle is its three vertices in order.
_A = [[0.5, -1.0, 2.0], [1.5, 0.25, -4.0], [-0.5, 8.0, 0.0]]
_B = [[3.0, 1.0, 1.0, 99.0], [0.0, -2.5, 6.0, -99.0], [7.0, 7.5, -7.0, 5.0], [1.0, 2.0, 3.0, 4.0]]
_C = [[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]
_BIN = (
    _f(_A)  # 0..36
    + _f(_B)  # 36..100
    + _f(_C)  # 100..136
    + struct.pack("<3H", 2, 0, 1)  # 136..142: A's triangle
    + struct.pack("<6H", 0, 1, 2, 2, 3, 0)  # 142..154: B's two triangles
)
_ACCESSORS = [
    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
    {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC4"},
    {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3"},
    {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"},
    {"bufferView": 4, "componentType": 5123, "count": 6, "type": "SCALAR"},
]
_VIEWS = [{"byteOffset": o} for o in (0, 36, 100, 136, 142)]

PRIM_A = {"attributes": {"POSITION": 0}, "indices": 3, "mode": 4}
PRIM_B = {"attributes": {"POSITION": 1, "COLOR_0": 2}, "indices": 4}
PRIM_C = {"attributes": {"POSITION": 2}}


def _doc(*meshes: list, accessors: list = _ACCESSORS) -> dict:
    return {
        "meshes": [{"primitives": prims} for prims in meshes],
        "accessors": accessors,
        "bufferViews": _VIEWS,
    }


def _read(js: dict, binb: bytes = _BIN) -> tuple[np.ndarray, np.ndarray]:
    return hp.mesh_arrays(_glb(js, binb))


def _assert_three_primitives(positions: np.ndarray, triangles: np.ndarray) -> None:
    assert positions.dtype == np.float64
    assert positions.tolist() == [*_A, *(row[:3] for row in _B), *_C]
    assert triangles.dtype == np.dtype(int)  # indices into `positions`, not floats
    # A's vertices are 0-2, B's 3-6 and C's 7-9: each primitive is shifted past those before
    assert triangles.tolist() == [[2, 0, 1], [3, 4, 5], [5, 6, 3], [7, 8, 9]]


def _assert_a_mesh_reads() -> None:
    """The positive control beside every refusal: one primitive reads exactly."""
    positions, triangles = _read(_doc([PRIM_A]))
    assert positions.tolist() == _A
    assert triangles.tolist() == [[2, 0, 1]]


# ------------------------------------------------------------------ what a read returns


def test_every_triangle_primitive_is_stacked_with_its_indices_shifted_past_the_ones_before():
    _assert_three_primitives(*_read(_doc([PRIM_A], [PRIM_B, PRIM_C])))


@pytest.mark.parametrize(
    "skipped",
    [
        {"attributes": {"POSITION": 0}, "mode": 0},  # POINTS
        {"attributes": {"POSITION": 0}, "indices": 3, "mode": 1},  # LINES
        {"attributes": {"POSITION": 1}, "mode": 5},  # TRIANGLE_STRIP: not read as a list
        {"indices": 3},  # no attributes at all
        {"attributes": {"COLOR_0": 0}, "indices": 3},  # no POSITION
    ],
)
def test_a_primitive_that_is_not_a_triangle_list_with_positions_is_skipped_and_the_rest_read(
    skipped,
):
    # first, between and last: a skip moves on to the next primitive and shifts nothing
    _assert_three_primitives(*_read(_doc([skipped, PRIM_A], [PRIM_B, skipped], [PRIM_C])))


def test_a_primitive_with_an_empty_index_accessor_adds_its_vertices_and_no_triangle():
    empty = {"bufferView": 3, "componentType": 5123, "count": 0, "type": "SCALAR"}
    js = _doc([PRIM_A, {**PRIM_C, "indices": 5}, PRIM_A], accessors=[*_ACCESSORS, empty])
    positions, triangles = _read(js)
    assert positions.tolist() == [*_A, *_C, *_A]
    assert triangles.dtype == np.dtype(int)
    assert triangles.tolist() == [[2, 0, 1], [8, 6, 7]]

    # and alone: its vertices, and a (0, 3) array of triangles
    positions, triangles = _read(_doc([{**PRIM_C, "indices": 5}], accessors=[*_ACCESSORS, empty]))
    assert positions.tolist() == _C
    assert triangles.dtype == np.dtype(int)
    assert triangles.shape == (0, 3)


# ------------------------------------------------------------------ refusals, by message


def _with_indices(code: str, values: list[int], component: int) -> tuple[dict, bytes]:
    """A's positions with these indices in place of its own."""
    binb = _f(_A) + struct.pack(f"<{len(values)}{code}", *values)
    accessors = [
        _ACCESSORS[0],
        {"bufferView": 1, "componentType": component, "count": len(values), "type": "SCALAR"},
    ]
    js = {
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": accessors,
        "bufferViews": [{"byteOffset": 0}, {"byteOffset": 36}],
    }
    return js, binb


@pytest.mark.parametrize(
    ("code", "values", "component"),
    [
        ("H", [0, 1, 3], 5123),  # 3 is one past the last of three vertices
        ("I", [0, 1, 2, 2, 1, 70000], 5125),
        ("b", [0, -1, 2], 5120),  # int8: a negative index, which Python would wrap
        ("H", [3], 5123),  # one index, and out of range: the range is checked first
    ],
)
def test_a_triangle_index_outside_its_primitive_is_refused(code, values, component):
    _assert_a_mesh_reads()
    # the same layout with the largest index that is in range reads
    js, binb = _with_indices(code, [0, 1, 2], component)
    assert _read(js, binb)[1].tolist() == [[0, 1, 2]]

    js, binb = _with_indices(code, values, component)
    with pytest.raises(hp.MalformedGLB) as refused:
        _read(js, binb)
    assert str(refused.value) == (
        "malformed GLB: triangle index outside its primitive's POSITION accessor"
    )


@pytest.mark.parametrize("values", [[0, 1, 2, 0], [0], [2, 1], [0, 1, 2, 2, 1]])
def test_an_index_count_that_is_not_a_multiple_of_three_is_refused(values):
    _assert_a_mesh_reads()
    js, binb = _with_indices("H", [0, 1, 2, 2, 1, 0], 5123)
    assert _read(js, binb)[1].tolist() == [[0, 1, 2], [2, 1, 0]]

    js, binb = _with_indices("H", values, 5123)
    with pytest.raises(hp.MalformedGLB) as refused:
        _read(js, binb)
    assert str(refused.value) == (
        f"malformed GLB: {len(values)} triangle indices is not a multiple of 3"
    )


@pytest.mark.parametrize(
    "meshes",
    [
        [],
        [[]],
        [[{"attributes": {"POSITION": 0}, "mode": 0}]],
        [[{"indices": 3}], [{"attributes": {"NORMAL": 0}, "indices": 3, "mode": 4}]],
    ],
)
def test_a_glb_with_no_triangle_primitive_is_refused_by_name(meshes):
    _assert_a_mesh_reads()
    with pytest.raises(ValueError) as refused:
        _read(_doc(*meshes))
    assert type(refused.value) is ValueError  # nothing to read, which is not malformed
    assert str(refused.value) == "no triangle primitives in GLB"
