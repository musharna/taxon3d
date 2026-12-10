"""What `mesh_lod.triangle_count` returns, by value.

`check_lod` refuses an LOD that kept under 2% of its source's triangles, and both numbers in that
comparison come from this function. Its own two tests shared one fixture, in which `indices` and
`POSITION` named the same accessor and every primitive said `"mode": 4`; the texture-tier tests
reached it too, and compared its count only with itself. Nothing could then tell an indexed
primitive from one without indices, the default mode from a stated one, or a skipped primitive
from a counted one, and 44 of the function's 75 mutants survived the nightly (#195).

Each test here writes a glTF JSON chunk out in full and compares the count to a number that
follows from it by hand. The base fixture is a cube as exporters write it: 24 vertices (four per
face, so that each face keeps its own normal) and 36 indices. 36 // 3 is 12 triangles; a count
taken from the vertex accessor would be 24 // 3 = 8, so neither path can pass for the other.

Every assertion that something adds NO triangles sits beside one, in the same test, where the
same document with that one field put right adds them: a function that returned 0 for
everything would fail each of them.
"""

from __future__ import annotations

import json
import struct

import pytest

from app import mesh_lod

_VERTICES = {"componentType": 5126, "type": "VEC3", "count": 24}
_INDICES = {"componentType": 5123, "type": "SCALAR", "count": 36}

#: The cube against `accessors == [_VERTICES, _INDICES]`. It states no mode.
_CUBE = {"attributes": {"POSITION": 0}, "indices": 1}


def _glb(doc: dict) -> bytes:
    """A GLB with a JSON chunk and nothing else. `triangle_count` reads no further."""
    raw = json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    header = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(raw))
    return header + struct.pack("<II", len(raw), 0x4E4F534A) + raw


def _count(doc: dict) -> int:
    return mesh_lod.triangle_count(_glb(doc))


def _cube_file(*primitives: dict) -> dict:
    """One mesh holding `primitives`, in a file whose accessors are the cube's two."""
    return {
        "asset": {"version": "2.0"},
        "accessors": [_VERTICES, _INDICES],
        "meshes": [{"primitives": list(primitives)}],
    }


# --------------------------------------------------------------------------- what is counted


def test_an_indexed_primitive_has_a_third_as_many_triangles_as_indices():
    """Not as vertices: the cube's 24 vertices would make 8."""
    assert _count(_cube_file(_CUBE)) == 12
    # Accessor 0 is a reference like any other: the same cube with its two accessors swapped.
    swapped = {
        "accessors": [_INDICES, _VERTICES],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 1}, "indices": 0}]}],
    }
    assert _count(swapped) == 12


def test_a_primitive_with_no_indices_has_a_third_as_many_triangles_as_vertices():
    """Without `indices` the vertices are drawn in order, three to a triangle."""
    assert _count(_cube_file({"attributes": {"POSITION": 0}})) == 8
    # POSITION need not be accessor 0. Accessor 1 holds 36 elements, so this is 12.
    assert _count(_cube_file({"attributes": {"POSITION": 1}})) == 12


def test_a_primitive_that_states_no_mode_is_a_triangle_list():
    """glTF's default mode is 4, TRIANGLES, and exporters leave the default out."""
    assert "mode" not in _CUBE
    assert _count(_cube_file(_CUBE)) == 12
    assert _count(_cube_file({**_CUBE, "mode": 4})) == 12


@pytest.mark.parametrize("mode", [0, 1, 2, 3], ids=["POINTS", "LINES", "LINE_LOOP", "LINE_STRIP"])
def test_points_and_lines_hold_no_triangles(mode):
    """The hero scans are POINTS files, and a wireframe overlay is a LINES primitive: neither
    has a surface to decimate, whatever its accessors hold.

    Modes 5 and 6 (TRIANGLE_STRIP, TRIANGLE_FAN) are left out on purpose. They do hold
    triangles and the function counts none for them (`# only TRIANGLES`); the PR that added
    this file reports that instead of pinning it here as the expected answer.
    """
    assert _count(_cube_file({**_CUBE, "mode": mode})) == 0
    assert _count(_cube_file({"attributes": {"POSITION": 0}, "mode": mode})) == 0
    # The same two primitives as triangle lists.
    assert _count(_cube_file({**_CUBE, "mode": 4})) == 12
    assert _count(_cube_file({"attributes": {"POSITION": 0}, "mode": 4})) == 8


def test_a_skipped_primitive_does_not_end_its_mesh():
    """A mesh can carry an outline beside its surface. The surface counts on either side of
    the outline, and so does the mesh after it."""
    outline = {**_CUBE, "mode": 1}
    assert _count(_cube_file(outline, _CUBE)) == 12
    assert _count(_cube_file(_CUBE, outline)) == 12
    assert _count(_cube_file(_CUBE, outline, _CUBE)) == 24
    two_meshes = _cube_file(outline)
    two_meshes["meshes"].append({"primitives": [_CUBE]})
    assert _count(two_meshes) == 12


def test_triangles_add_up_across_primitives_and_meshes():
    """Four primitives of 12, 8, 7 and 100 triangles. No two subsets of those have the same
    sum, so a primitive dropped, counted twice or taken as the running total changes 127."""
    doc = {
        "accessors": [_VERTICES, _INDICES, {"count": 300}, {"count": 21}],
        "meshes": [
            {
                "primitives": [
                    {"attributes": {"POSITION": 0}, "indices": 1},  # 36 // 3 = 12
                    {"attributes": {"POSITION": 0}},  # 24 // 3 = 8
                ]
            },
            {
                "primitives": [
                    {"attributes": {"POSITION": 3}},  # 21 // 3 = 7
                    {"attributes": {"POSITION": 3}, "indices": 2},  # 300 // 3 = 100
                ]
            },
        ],
    }
    assert _count(doc) == 127
    # The same four with each mesh's primitives in the other order.
    for mesh in doc["meshes"]:
        mesh["primitives"].reverse()
    assert _count(doc) == 127


def test_the_count_is_whole_triangles_rounded_down():
    """Compared as text. `36 / 3` is 12.0, and `12.0 == 12` is true, so a count that became a
    float would pass every `==` in this file while `check_lod` printed "12.0 of 1,234.0
    triangles"."""

    def indexed(n: int) -> int:
        return _count({"accessors": [{"count": n}], "meshes": [{"primitives": [{"indices": 0}]}]})

    def unindexed(n: int) -> int:
        prim = {"attributes": {"POSITION": 0}}
        return _count({"accessors": [{"count": n}], "meshes": [{"primitives": [prim]}]})

    counts = (0, 1, 2, 3, 4, 5, 6, 36, 37, 38, 39)
    whole = ["0", "0", "0", "1", "1", "1", "2", "12", "12", "12", "13"]
    assert [str(indexed(n)) for n in counts] == whole
    assert [str(unindexed(n)) for n in counts] == whole


# --------------------------------------------------------------------------- what is left out


def test_a_file_with_no_meshes_has_no_triangles():
    """`meshes` is optional: a file of cameras, lights or empty nodes is valid glTF."""
    doc = {"asset": {"version": "2.0"}, "accessors": [_VERTICES, _INDICES]}
    assert _count(doc) == 0
    assert _count({"asset": {"version": "2.0"}}) == 0
    assert _count({**doc, "meshes": []}) == 0
    assert _count({**doc, "meshes": [{"primitives": [_CUBE]}]}) == 12


def test_a_mesh_with_no_primitives_adds_nothing_and_the_next_mesh_still_counts():
    doc = _cube_file(_CUBE)
    doc["meshes"].insert(0, {"name": "empty"})
    assert _count(doc) == 12
    doc["meshes"][0]["primitives"] = [_CUBE]
    assert _count(doc) == 24


def test_a_primitive_with_neither_indices_nor_position_adds_nothing():
    """No `attributes` at all, or attributes without POSITION: there is no accessor to take a
    count from. The primitive after it is still counted."""
    bare = {"material": 0}
    normals_only = {"attributes": {"NORMAL": 0}}
    assert _count(_cube_file(bare)) == 0
    assert _count(_cube_file(normals_only)) == 0
    assert _count(_cube_file(bare, normals_only, _CUBE)) == 12
    # Each of the two with POSITION given.
    assert _count(_cube_file({**bare, "attributes": {"POSITION": 0}})) == 8
    assert _count(_cube_file({"attributes": {"NORMAL": 0, "POSITION": 0}})) == 8


def test_an_accessor_that_states_no_count_adds_nothing():
    """On both paths: as the index accessor of an indexed primitive, and as the POSITION
    accessor of one without indices."""
    doc = {
        "accessors": [{"type": "VEC3"}, {"type": "SCALAR"}, _VERTICES, _INDICES],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    }
    assert _count(doc) == 0
    doc["meshes"][0]["primitives"] = [{"attributes": {"POSITION": 0}}]
    assert _count(doc) == 0
    # The same two primitives against the accessors that do state one, after the two above.
    doc["meshes"][0]["primitives"] = [
        {"attributes": {"POSITION": 0}, "indices": 1},
        {"attributes": {"POSITION": 0}},
        {"attributes": {"POSITION": 2}, "indices": 3},
        {"attributes": {"POSITION": 2}},
    ]
    assert _count(doc) == 12 + 8


def test_a_file_with_no_accessors_has_nothing_to_count():
    """The cube's primitive refers to accessors 0 and 1 of a file that lists none."""
    doc = {"asset": {"version": "2.0"}, "meshes": [{"primitives": [_CUBE]}]}
    assert _count(doc) == 0
    assert _count({**doc, "accessors": []}) == 0
    assert _count({**doc, "accessors": [_VERTICES, _INDICES]}) == 12


def test_a_reference_past_the_last_accessor_names_no_accessor():
    """The cube's file has accessors 0 and 1, so 2 is the first number that names none.

    `indices` that names no accessor leaves the primitive counted as one without indices: from
    its vertices, or not at all when POSITION names none either.
    """
    assert _count(_cube_file({"attributes": {"POSITION": 0}, "indices": 2})) == 8
    assert _count(_cube_file({"attributes": {"POSITION": 0}, "indices": 99})) == 8
    assert _count(_cube_file({"indices": 2})) == 0
    assert _count(_cube_file({"attributes": {"POSITION": 2}})) == 0
    assert _count(_cube_file({"attributes": {"POSITION": 2}, "indices": 2})) == 0
    assert _count(_cube_file({"attributes": {"POSITION": 99}, "indices": 99})) == 0
    # 1 is the last accessor, and is read on both paths.
    assert _count(_cube_file({"attributes": {"POSITION": 2}, "indices": 1})) == 12
    assert _count(_cube_file({"attributes": {"POSITION": 1}})) == 12


# --------------------------------------------------------------------------- negative references


def _with_a_spare_accessor(prim: dict) -> dict:
    """The cube's file with a third accessor, of 300 elements, that belongs to no primitive."""
    return {
        "accessors": [_VERTICES, _INDICES, {"count": 300}],
        "meshes": [{"primitives": [prim]}],
    }


def test_a_negative_reference_is_not_read_from_the_end_of_the_accessors():
    """Python reads `accessors[-1]` from the END of the list, and the check that a reference
    named an accessor had only an upper bound. So -1 passed for "the last accessor": the 300
    spare elements were counted as 100 triangles of this primitive, on either path.

    A negative number names no accessor, the same as a number past the end.
    """
    assert _count(_with_a_spare_accessor({"attributes": {"POSITION": 0}, "indices": -1})) == 8
    assert _count(_with_a_spare_accessor({"indices": -1})) == 0
    assert _count(_with_a_spare_accessor({"attributes": {"POSITION": -1}})) == 0
    assert _count(_with_a_spare_accessor({"attributes": {"POSITION": -1}, "indices": -1})) == 0
    # The spare accessor is still read by its own number, 2, and the cube by its own two.
    assert _count(_with_a_spare_accessor({"attributes": {"POSITION": 0}, "indices": 2})) == 100
    assert _count(_with_a_spare_accessor({"attributes": {"POSITION": 2}})) == 100
    assert _count(_with_a_spare_accessor(_CUBE)) == 12


def test_a_negative_reference_past_the_start_of_the_accessors_does_not_raise():
    """-4 in a file of three accessors, and any negative number in a file of none, escaped as
    a bare IndexError from inside the count."""
    assert _count(_with_a_spare_accessor({"attributes": {"POSITION": 0}, "indices": -4})) == 8
    assert _count(_with_a_spare_accessor({"attributes": {"POSITION": -4}})) == 0
    no_accessors = {"meshes": [{"primitives": [{"attributes": {"POSITION": -1}, "indices": -1}]}]}
    assert _count(no_accessors) == 0
    # The same file shape with references that exist.
    assert _count(_with_a_spare_accessor(_CUBE)) == 12
    assert _count(_with_a_spare_accessor({"attributes": {"POSITION": 0}})) == 8
