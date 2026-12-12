"""Exact-value tests for `hero_points.points_arrays` (#195).

`points_arrays` reads a baked GT scan: every primitive's POSITION accessor, first three
columns, stacked in file order. Its tests read one primitive of a shipped scan (skipped on
CI, the data dir is gitignored) or a single triangle, so the nightly left 9 of its 35 mutants
alive: a primitive with no `attributes`, a position wider than three, the stacking axis of
two primitives and the whole "no POSITION" refusal could change with no test failing.

Each GLB below is packed with `struct` from literal numbers and each result is compared
whole, dtype and every value.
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


# Three VEC3 points, then two VEC4 points whose fourth column must be dropped, then two
# RGBA colours: three accessors, each behind its own view.
_P3 = [[0.5, -1.0, 2.0], [1.5, 0.25, -4.0], [-0.5, 8.0, 0.0]]
_P4 = [[3.0, 1.0, 1.0, 99.0], [0.0, -2.5, 6.0, -99.0]]
_RGBA = [[255, 0, 0, 255], [0, 128, 0, 255]]
_BIN = (
    struct.pack("<9f", *(v for p in _P3 for v in p))
    + struct.pack("<8f", *(v for p in _P4 for v in p))
    + struct.pack("<8B", *(v for c in _RGBA for v in c))
)
_ACCESSORS = [
    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
    {"bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC4"},
    {"bufferView": 2, "componentType": 5121, "count": 2, "type": "VEC4"},
]
_VIEWS = [{"byteOffset": 0}, {"byteOffset": 36}, {"byteOffset": 68}]


def _doc(*meshes: list) -> dict:
    return {
        "meshes": [{"primitives": prims} for prims in meshes],
        "accessors": _ACCESSORS,
        "bufferViews": _VIEWS,
    }


def test_every_primitive_s_positions_are_stacked_in_file_order_three_columns_each():
    js = _doc(
        [{"indices": 0}],  # no attributes: skipped
        [{"attributes": {"POSITION": 1}}, {"attributes": {"COLOR_0": 2}}],  # colour only: skipped
        [{"attributes": {"POSITION": 0, "COLOR_0": 2}, "mode": 0}],
    )
    out = hp.points_arrays(_glb(js, _BIN))
    assert out.dtype == np.float64
    assert out.shape == (5, 3)
    assert out.tolist() == [[3.0, 1.0, 1.0], [0.0, -2.5, 6.0], *_P3]


def test_one_primitive_is_read_as_it_is():
    out = hp.points_arrays(_glb(_doc([{"attributes": {"POSITION": 0}}]), _BIN))
    assert out.dtype == np.float64
    assert out.tolist() == _P3


@pytest.mark.parametrize(
    "meshes",
    [
        [],
        [[]],
        [[{"indices": 0}]],
        [[{"attributes": {}}], [{"attributes": {"COLOR_0": 2, "NORMAL": 0}}]],
    ],
)
def test_a_glb_with_no_position_accessor_is_refused_by_name(meshes):
    assert hp.points_arrays(_glb(_doc([{"attributes": {"POSITION": 0}}]), _BIN)).tolist() == _P3
    with pytest.raises(ValueError) as refused:
        hp.points_arrays(_glb(_doc(*meshes), _BIN))
    assert type(refused.value) is ValueError  # nothing to read, which is not malformed
    assert str(refused.value) == "no POSITION data in GLB"
