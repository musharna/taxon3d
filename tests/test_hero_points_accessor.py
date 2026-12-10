"""Exact-value tests for `hero_points._accessor` (#195).

`_accessor` is the one place the hero bake turns a glTF accessor into numbers. accessors[idx]
names a bufferView; the view's byte offset plus the accessor's own says where its data starts
in the GLB's BIN chunk; `type`, `componentType` and `count` say how many values of which
width to read from there. Until now it was reached only through the public readers, by tests
that asked for a triangle of the right shape or for *some* "malformed GLB" error, so the
nightly left 35 of its 133 mutants alive: an accessor's own byteOffset, a bufferView without
one, the whole byteStride refusal and every name an error gives could change with no test
failing.

Each buffer below is packed with `struct` from literal numbers, never by the numpy calls
under test, and each result is compared whole: dtype, shape and every value. Each refusal
sits beside a read that succeeds, and its message is compared exactly: `pytest.raises(match=)`
is a regex search, which a mangled name still passes.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
import trimesh

from app import hero_points as hp

# glTF componentType -> (struct code, twelve values). The values sit on each type's limits,
# so reading them with another width or signedness gives other numbers (-1 as uint8 is 255),
# and every float is exact in float32, so widening it to float64 changes nothing.
_COMPONENTS = {
    5120: ("b", [-128, -1, 0, 1, 127, -2, 3, -4, 5, -6, 7, -8]),
    5121: ("B", [0, 1, 127, 128, 255, 2, 3, 4, 5, 6, 7, 8]),
    5122: ("h", [-32768, -1, 0, 1, 32767, -2, 300, -400, 5, -6, 7, -8]),
    5123: ("H", [0, 1, 32767, 32768, 65535, 2, 300, 400, 5, 6, 7, 8]),
    5125: ("I", [0, 1, 65535, 65536, 2147483648, 4294967295, 3, 4, 5, 6, 7, 8]),
    5126: (
        "f",
        [0.0, -1.5, 2.25, 1024.125, -0.0078125, 16777216.0, 3.0, -4.0, 5.5, -6.5, 7.75, -8.0],
    ),
}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _rows(values: list, width: int) -> list[list[float]]:
    return [[float(v) for v in values[r : r + width]] for r in range(0, len(values), width)]


def _flat(rows: list[list[float]]) -> list[float]:
    return [v for row in rows for v in row]


# ------------------------------------------------------------------ what a read returns


@pytest.mark.parametrize("kind", list(_WIDTHS))
@pytest.mark.parametrize("component", list(_COMPONENTS))
def test_each_component_type_and_width_is_read_as_its_own_rows_of_float64(component, kind):
    code, values = _COMPONENTS[component]
    width = _WIDTHS[kind]
    js = {
        "accessors": [
            {"bufferView": 0, "componentType": component, "count": 12 // width, "type": kind}
        ],
        "bufferViews": [{"byteOffset": 0}],
    }
    out = hp._accessor(js, struct.pack(f"<12{code}", *values), 0)
    assert out.dtype == np.float64  # tolist() alone cannot tell 1 from 1.0
    assert out.shape == (12 // width, width)
    assert out.tolist() == _rows(values, width)


# Ten float32 values, each its index plus a half: a read that starts at any other value, or
# a byte off, gives other numbers.
_TEN = struct.pack("<10f", *(i + 0.5 for i in range(10)))


@pytest.mark.parametrize(
    ("view", "accessor", "first"),
    [
        ({}, {}, 0),  # glTF: an absent byteOffset is 0, on the view and on the accessor
        ({"byteOffset": 0}, {"byteOffset": 0}, 0),
        ({"byteOffset": 8}, {}, 2),
        ({}, {"byteOffset": 12}, 3),
        ({"byteOffset": 12}, {"byteOffset": 8}, 5),  # 12 - 8 and 8 + 8 read too: other values
        ({"byteOffset": 4}, {"byteOffset": 20}, 6),  # ends on the buffer's last byte
    ],
)
def test_the_data_starts_at_the_view_offset_plus_the_accessor_offset(view, accessor, first):
    js = {
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC2", **accessor}
        ],
        "bufferViews": [view],
    }
    out = hp._accessor(js, _TEN, 0)
    assert out.dtype == np.float64
    assert out.tolist() == [[first + 0.5, first + 1.5], [first + 2.5, first + 3.5]]


@pytest.mark.parametrize(("kind", "width"), list(_WIDTHS.items()))
def test_an_accessor_of_no_elements_is_an_empty_array_of_its_width(kind, width):
    accessor = {"bufferView": 0, "componentType": 5126, "count": 0, "type": kind}
    # from an empty BIN chunk, from the start of a full one, and from its very end
    for binb, view in ((b"", {}), (_TEN, {}), (_TEN, {"byteOffset": len(_TEN)})):
        out = hp._accessor({"accessors": [accessor], "bufferViews": [view]}, binb, 0)
        assert out.dtype == np.float64
        assert out.shape == (0, width)


def _split_glb(data: bytes) -> tuple[dict, bytes]:
    """The JSON and BIN chunks of a GLB, split here and not by `hero_points._parse_glb`, so
    this file stands on `_accessor` alone."""
    assert data[:4] == b"glTF"
    json_len, json_kind = struct.unpack_from("<II", data, 12)
    assert json_kind == 0x4E4F534A  # "JSON"
    bin_len, bin_kind = struct.unpack_from("<II", data, 20 + json_len)
    assert bin_kind == 0x004E4942  # "BIN\0"
    start = 28 + json_len
    return json.loads(data[20 : 20 + json_len]), data[start : start + bin_len]


def _starts(js: dict, *accessors: int) -> list[int]:
    """Where each accessor's bufferView starts, as the writer recorded it."""
    views = [js["bufferViews"][js["accessors"][i]["bufferView"]] for i in accessors]
    return [view.get("byteOffset", 0) for view in views]


def test_glbs_written_by_trimesh_read_back_as_the_arrays_they_were_written_from():
    """The buffers above are laid out by this file. These two are laid out by trimesh, which
    writes the GT scans (`points_convert.array_to_glb`) and the converted meshes the bake
    reads, and are checked against trimesh's own arrays: a layout that this file and the
    reader both got wrong cannot pass here."""
    # a triangle mesh: uint32 indices and float32 positions
    mesh = trimesh.creation.box(extents=(1, 2, 4))  # corners at ±0.5, ±1, ±2: exact in float32
    js, binb = _split_glb(mesh.export(file_type="glb"))
    primitive = js["meshes"][0]["primitives"][0]
    position, indices = primitive["attributes"]["POSITION"], primitive["indices"]
    assert max(_starts(js, position, indices)) > 0  # one of the two is not at byte 0

    vertices = hp._accessor(js, binb, position)
    assert vertices.dtype == np.float64
    assert vertices.shape == (8, 3)
    assert vertices.tolist() == mesh.vertices.tolist()
    corners = hp._accessor(js, binb, indices)
    assert corners.dtype == np.float64
    assert corners.shape == (36, 1)
    assert corners.tolist() == [[float(i)] for i in mesh.faces.ravel()]

    # a coloured point cloud, the form of a GT scan: float32 positions and uint8 RGBA
    points = [
        [0.5, -1.0, 2.0],
        [1.5, 0.25, -4.0],
        [-0.5, 8.0, 0.0],
        [3.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
    ]
    rgba = [[255, 0, 0, 255], [0, 128, 0, 255], [1, 2, 3, 4], [250, 251, 252, 253], [9, 8, 7, 6]]
    cloud = trimesh.PointCloud(np.array(points), colors=np.array(rgba, np.uint8))
    js, binb = _split_glb(cloud.export(file_type="glb"))
    attributes = js["meshes"][0]["primitives"][0]["attributes"]
    assert max(_starts(js, attributes["POSITION"], attributes["COLOR_0"])) > 0

    assert hp._accessor(js, binb, attributes["POSITION"]).tolist() == points
    colours = hp._accessor(js, binb, attributes["COLOR_0"])
    assert colours.dtype == np.float64
    assert colours.shape == (5, 4)
    assert colours.tolist() == [[float(c) for c in row] for row in rgba]


# ------------------------------------------------------------------ byteStride

# Three vertices, each a position and a normal.
_P = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
_N = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
_VEC3 = {"componentType": 5126, "count": 3, "type": "VEC3"}


def test_an_interleaved_view_is_refused_and_the_same_vertices_tightly_packed_are_read():
    # Tightly packed: every position, then every normal. A view may state its stride all
    # the same, and 12 bytes is exactly one float32 VEC3.
    tight = struct.pack("<18f", *_flat(_P), *_flat(_N))
    js = {
        "accessors": [{"bufferView": 0, **_VEC3}, {"bufferView": 1, **_VEC3}],
        "bufferViews": [{"byteOffset": 0, "byteStride": 12}, {"byteOffset": 36, "byteStride": 12}],
    }
    assert hp._accessor(js, tight, 0).tolist() == _P
    assert hp._accessor(js, tight, 1).tolist() == _N

    # Interleaved: position, normal, position, normal ... in one view, 24 bytes a vertex.
    interleaved = struct.pack("<18f", *(v for p, n in zip(_P, _N) for v in p + n))
    js = {
        "accessors": [{"bufferView": 0, **_VEC3}, {"bufferView": 0, "byteOffset": 12, **_VEC3}],
        "bufferViews": [{"byteOffset": 0, "byteStride": 24}],
    }
    for idx in (0, 1):
        with pytest.raises(ValueError) as refused:
            hp._accessor(js, interleaved, idx)
        assert type(refused.value) is ValueError  # unsupported, which is not malformed
        assert str(refused.value) == (
            f"interleaved GLB not supported (byteStride=24); accessor {idx} is strided"
        )

    # What the refusal is for: with no stride to say otherwise, the same bytes read as a
    # position, a normal and a position, and nothing downstream could tell.
    js["bufferViews"] = [{"byteOffset": 0}]
    assert hp._accessor(js, interleaved, 0).tolist() == [_P[0], _N[0], _P[1]]


@pytest.mark.parametrize(
    ("component", "kind", "element", "others"),
    [
        # one element is the component's bytes times the type's width. The other strides
        # include one component alone, the bytes divided by the width where that is a
        # whole number, and the element as if its components were 8-byte floats.
        (5126, "VEC3", 12, [4, 11, 13, 24]),  # 4-byte floats x 3
        (5123, "VEC2", 4, [1, 2, 3, 5, 8, 16]),  # 2-byte shorts x 2
        (5123, "SCALAR", 2, [1, 3, 4, 8]),
        (5121, "VEC4", 4, [1, 3, 5, 8, 32]),  # single bytes x 4
        (5125, "VEC2", 8, [2, 4, 7, 9, 16]),  # 4-byte ints x 2
    ],
)
def test_a_stride_is_tight_only_when_it_is_the_size_of_one_element(
    component, kind, element, others
):
    code, values = _COMPONENTS[component]
    width = _WIDTHS[kind]
    binb = struct.pack(f"<12{code}", *values)

    def js(stride: int) -> dict:
        return {
            "accessors": [
                {"bufferView": 0, "componentType": component, "count": 12 // width, "type": kind}
            ],
            "bufferViews": [{"byteOffset": 0, "byteStride": stride}],
        }

    assert hp._accessor(js(element), binb, 0).tolist() == _rows(values, width)
    for stride in others:
        with pytest.raises(ValueError) as refused:
            hp._accessor(js(stride), binb, 0)
        assert type(refused.value) is ValueError
        assert str(refused.value) == (
            f"interleaved GLB not supported (byteStride={stride}); accessor 0 is strided"
        )


# ------------------------------------------------------------------ refusals, by name

# A triangle the way an exporter lays one out: three float32 positions (36 bytes), then its
# three uint16 indices (6 bytes), each behind a bufferView of its own. The refusals below
# each change one thing about the index accessor (1) or its view (1), so every message has
# to name accessor 1 and not merely the first.
_TRIANGLE = [[0.5, 0.0, -1.0], [2.0, 0.25, 8.0], [-3.5, 4.0, 1.5]]
_ORDER = [[2.0], [0.0], [1.0]]
_BIN = struct.pack("<9f", *_flat(_TRIANGLE)) + struct.pack("<3H", 2, 0, 1)
_POSITION = {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}
_INDICES = {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
_VIEWS = [{"byteOffset": 0, "byteLength": 36}, {"byteOffset": 36, "byteLength": 6}]


def _doc(accessor: dict | None = None, view: dict | None = None) -> dict:
    """The triangle's glTF, with its index accessor or that accessor's view replaced."""
    return {
        "accessors": [_POSITION, _INDICES if accessor is None else accessor],
        "bufferViews": [_VIEWS[0], _VIEWS[1] if view is None else view],
    }


def _without(d: dict, key: str) -> dict:
    return {k: v for k, v in d.items() if k != key}


def _assert_the_triangle_reads() -> None:
    """The positive control of every refusal below: the well-formed document, which each
    refused one is a single edit away from, reads exactly."""
    position, order = hp._accessor(_doc(), _BIN, 0), hp._accessor(_doc(), _BIN, 1)
    assert position.dtype == order.dtype == np.float64
    assert position.tolist() == _TRIANGLE
    assert order.tolist() == _ORDER


def _refusal(js: dict, idx) -> str:
    with pytest.raises(hp.MalformedGLB) as refused:
        hp._accessor(js, _BIN, idx)
    return str(refused.value)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"accessors": {"1": _INDICES}}, "malformed GLB: glTF.accessors is not an array"),
        (
            # an entry the read does not need is checked too
            {"accessors": [_POSITION, _INDICES, "a third"]},
            "malformed GLB: glTF.accessors[2] is not a dict",
        ),
        ({"bufferViews": 7}, "malformed GLB: glTF.bufferViews is not an array"),
        ({"bufferViews": [*_VIEWS, None]}, "malformed GLB: glTF.bufferViews[2] is not a dict"),
    ],
)
def test_accessors_and_bufferviews_must_be_arrays_of_objects(edit, message):
    _assert_the_triangle_reads()
    assert _refusal({**_doc(), **edit}, 1) == message


@pytest.mark.parametrize(
    ("js", "idx", "message"),
    [
        (_doc(), 2, "malformed GLB: accessor 2 is not an index into 2 entries"),
        # Python would read -1 as the last accessor and True as accessors[1]
        (_doc(), -1, "malformed GLB: accessor -1 is not an index into 2 entries"),
        (_doc(), True, "malformed GLB: accessor True is not an index into 2 entries"),
        (_doc(), "1", "malformed GLB: accessor '1' is not an index into 2 entries"),
        (
            {"bufferViews": _VIEWS},  # no accessors at all
            0,
            "malformed GLB: accessor 0 is not an index into 0 entries",
        ),
        (
            _doc(accessor={**_INDICES, "bufferView": 2}),
            1,
            "malformed GLB: accessors[1].bufferView 2 is not an index into 2 entries",
        ),
        (
            _doc(accessor={**_INDICES, "bufferView": -1}),
            1,
            "malformed GLB: accessors[1].bufferView -1 is not an index into 2 entries",
        ),
        (
            # no bufferView: in glTF all zeros, or sparse or Draco data. Not read as any.
            _doc(accessor=_without(_INDICES, "bufferView")),
            1,
            "malformed GLB: accessors[1].bufferView None is not an index into 2 entries",
        ),
        (
            {"accessors": [_POSITION, _INDICES]},  # no bufferViews at all
            1,
            "malformed GLB: accessors[1].bufferView 1 is not an index into 0 entries",
        ),
    ],
)
def test_an_index_outside_its_array_is_refused_and_never_wraps_around(js, idx, message):
    _assert_the_triangle_reads()
    assert _refusal(js, idx) == message


@pytest.mark.parametrize(
    ("view_offset", "accessor_offset", "shown"),
    [
        (-2, 0, "(-2, 0)"),
        (36, -2, "(36, -2)"),
        (36.0, 0, "(36.0, 0)"),
        (36, "0", "(36, '0')"),
        (None, 0, "(None, 0)"),  # a null offset is not an absent one
        (36, True, "(36, True)"),
        ([36], 0, "([36], 0)"),
    ],
)
def test_a_byte_offset_that_is_not_a_non_negative_integer_is_refused(
    view_offset, accessor_offset, shown
):
    _assert_the_triangle_reads()
    # the same two fields, well formed
    good = _doc(accessor={**_INDICES, "byteOffset": 2}, view={"byteOffset": 34})
    assert hp._accessor(good, _BIN, 1).tolist() == _ORDER

    bad = _doc(
        accessor={**_INDICES, "byteOffset": accessor_offset}, view={"byteOffset": view_offset}
    )
    assert _refusal(bad, 1) == f"malformed GLB: accessors[1] byte offsets {shown}"


@pytest.mark.parametrize(
    "accessor",
    [
        {**_INDICES, "type": "MAT4"},  # a real glTF type, and not one this reader takes
        {**_INDICES, "type": "scalar"},
        {**_INDICES, "type": ""},
        {**_INDICES, "type": 1},
        {**_INDICES, "type": None},
        {**_INDICES, "type": ["SCALAR"]},  # unhashable: `in` alone would be a TypeError
        {**_INDICES, "type": {"SCALAR": 1}},
        _without(_INDICES, "type"),
    ],
)
def test_a_type_that_is_not_scalar_to_vec4_is_refused(accessor):
    _assert_the_triangle_reads()
    assert _refusal(_doc(accessor=accessor), 1) == "malformed GLB: accessors[1].type"


@pytest.mark.parametrize(
    ("accessor", "shown"),
    [
        ({**_INDICES, "componentType": 5124}, "5124"),  # GL_INT: glTF has no signed 32-bit
        ({**_INDICES, "componentType": 5130}, "5130"),  # GL_DOUBLE
        ({**_INDICES, "componentType": 0}, "0"),
        ({**_INDICES, "componentType": 5123.0}, "5123.0"),  # equal to a key, and not an int
        ({**_INDICES, "componentType": "5123"}, "'5123'"),
        ({**_INDICES, "componentType": True}, "True"),
        ({**_INDICES, "componentType": [5123]}, "[5123]"),  # unhashable
        (_without(_INDICES, "componentType"), "None"),
    ],
)
def test_a_component_type_outside_the_six_this_reader_takes_is_refused(accessor, shown):
    _assert_the_triangle_reads()
    assert _refusal(_doc(accessor=accessor), 1) == (
        f"malformed GLB: accessors[1].componentType {shown}"
    )


@pytest.mark.parametrize(
    ("accessor", "shown"),
    [
        ({**_INDICES, "count": -1}, "-1"),
        ({**_INDICES, "count": 3.0}, "3.0"),
        ({**_INDICES, "count": "3"}, "'3'"),
        ({**_INDICES, "count": True}, "True"),
        ({**_INDICES, "count": [3]}, "[3]"),
        (_without(_INDICES, "count"), "None"),
    ],
)
def test_a_count_that_is_not_a_non_negative_integer_is_refused(accessor, shown):
    _assert_the_triangle_reads()
    assert _refusal(_doc(accessor=accessor), 1) == f"malformed GLB: accessors[1].count {shown}"


# ------------------------------------------------------------------ a range the chunk lacks


@pytest.mark.parametrize(
    ("accessor", "view", "message"),
    [
        (
            {**_INDICES, "count": 4},  # one index too many
            _VIEWS[1],
            "malformed GLB: accessors[1] needs 8 bytes from byte 36 of a 42-byte BIN chunk",
        ),
        (
            {**_INDICES, "byteOffset": 2},  # the three indices, starting two bytes late
            _VIEWS[1],
            "malformed GLB: accessors[1] needs 6 bytes from byte 38 of a 42-byte BIN chunk",
        ),
        (
            _INDICES,
            {"byteOffset": 43},  # a view that starts past the chunk's end
            "malformed GLB: accessors[1] needs 6 bytes from byte 43 of a 42-byte BIN chunk",
        ),
        (
            {**_INDICES, "count": 0},  # and nothing to read there either
            {"byteOffset": 43},
            "malformed GLB: accessors[1] needs 0 bytes from byte 43 of a 42-byte BIN chunk",
        ),
        (
            {**_INDICES, "count": 2**61},
            _VIEWS[1],
            "malformed GLB: accessors[1] needs 4611686018427387904 bytes from byte 36"
            " of a 42-byte BIN chunk",
        ),
        (
            # past what a C ssize_t holds, where numpy raised OverflowError, not ValueError
            {**_INDICES, "count": 10**30},
            _VIEWS[1],
            "malformed GLB: accessors[1] needs 2000000000000000000000000000000 bytes"
            " from byte 36 of a 42-byte BIN chunk",
        ),
        (
            _INDICES,
            {"byteOffset": 10**30},
            "malformed GLB: accessors[1] needs 6 bytes from byte"
            " 1000000000000000000000000000000 of a 42-byte BIN chunk",
        ),
    ],
    ids=[
        "one-index-too-many",
        "two-bytes-late",
        "view-past-the-end",
        "nothing-to-read-past-the-end",
        "count-2**61",
        "count-10**30",
        "offset-10**30",
    ],
)
def test_an_accessor_the_bin_chunk_does_not_hold_is_refused_by_name(accessor, view, message):
    # The positive control is the tightest fit there is: the indices are the chunk's last
    # six bytes, 36 to 42 of 42, and they read.
    assert len(_BIN) == 42
    _assert_the_triangle_reads()
    assert _refusal(_doc(accessor=accessor, view=view), 1) == message


def _glb(js: dict, binb: bytes) -> bytes:
    """A whole GLB file: header, JSON chunk, BIN chunk."""
    body = json.dumps(js).encode()
    body += b" " * (-len(body) % 4)
    return (
        struct.pack("<III", 0x46546C67, 2, 28 + len(body) + len(binb))
        + struct.pack("<II", len(body), 0x4E4F534A)
        + body
        + struct.pack("<II", len(binb), 0x004E4942)
        + binb
    )


@pytest.mark.parametrize("reader", [hp.points_arrays, hp.mesh_arrays])
def test_a_glb_file_whose_accessor_outruns_its_bin_chunk_is_malformed_to_both_readers(reader):
    """The same refusal from the bytes of a file, through the two readers the bake calls:
    json.loads gives a count of thirty digits back as an int, and it reached numpy as one."""

    def glb(count: int) -> bytes:
        js = {
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "accessors": [{**_POSITION, "count": count}],
            "bufferViews": [_VIEWS[0]],
        }
        return _glb(js, _BIN[:36])

    if reader is hp.points_arrays:
        assert reader(glb(3)).tolist() == _TRIANGLE
    else:
        positions, triangles = reader(glb(3))
        assert positions.tolist() == _TRIANGLE
        assert triangles.tolist() == [[0, 1, 2]]

    for count, size in ((10**30, "12000000000000000000000000000000"), (4, "48")):
        with pytest.raises(hp.MalformedGLB) as refused:
            reader(glb(count))
        assert str(refused.value) == (
            f"malformed GLB: accessors[0] needs {size} bytes from byte 0 of a 36-byte BIN chunk"
        )
