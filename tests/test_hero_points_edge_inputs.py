"""Edge inputs the 2026-12-15 review of `app/hero_points.py` found handled wrongly.

Each regression test below was seen failing on the code before its fix, and each sits beside a
positive control that the valid input still reads the same:

- `largest_component` took eps from the median distance to the nearest *other point*. In a
  cloud where most points have an exact twin (mesh vertices split at seams, a scan with
  repeated returns) that median is 0, so eps was 0, only twins were linked, and one twin
  pair or quad was "the largest component": 1,200 points of one connected cloud became 4.
- `points_arrays` / `mesh_arrays` sliced POSITION to `[:, :3]`, which cannot widen a VEC2 or
  SCALAR accessor, so they returned a (N, 2) or (N, 1) "positions" array that every later
  step refused with an error naming nothing in the file.
- `_parse_glb` let a deeply nested JSON chunk raise `RecursionError`, which is not the
  `ValueError` every GLB reader here refuses a bad file with.
"""

from __future__ import annotations

import json
import struct
import types

import numpy as np
import pytest

from app import hero_points as hp


def _glb(js: dict, binb: bytes) -> bytes:
    body = json.dumps(js).encode()
    body += b" " * (-len(body) % 4)
    return _raw_glb(body, binb)


def _raw_glb(body: bytes, binb: bytes) -> bytes:
    return (
        struct.pack("<III", 0x46546C67, 2, 28 + len(body) + len(binb))
        + struct.pack("<II", len(body), 0x4E4F534A)
        + body
        + struct.pack("<II", len(binb), 0x004E4942)
        + binb
    )


# ------------------------------------------------------------ largest_component: twins


def _grid(n: int) -> np.ndarray:
    """n points one unit apart on the x axis: one component at any eps_mult >= 1."""
    return np.array([[float(i), 0.0, 0.0] for i in range(n)])


def test_a_connected_cloud_whose_every_point_has_a_twin_is_kept_whole():
    pts = np.repeat(_grid(60), 2, axis=0)  # every point twice
    out = hp.largest_component(pts)
    assert out.tolist() == pts.tolist()


def test_twins_do_not_hide_the_gap_between_two_specimens():
    # 40 points and 20 points, one unit apart within each run and 20 units between the runs,
    # every point doubled. Distinct spacing is 1, so eps is 6: the runs stay apart and the
    # 40-point run (80 rows with its twins) is the one kept.
    big, small = _grid(40), _grid(20) + [59.0, 0.0, 0.0]
    pts = np.repeat(np.concatenate([big, small]), 2, axis=0)
    out = hp.largest_component(pts)
    assert out.tolist() == np.repeat(big, 2, axis=0).tolist()


def test_a_minority_of_twins_leaves_the_result_as_it_was():
    # Positive control: a few twins never moved the median, so the split is unchanged.
    big, small = _grid(40), _grid(20) + [59.0, 0.0, 0.0]
    pts = np.concatenate([big, big[:5], small])
    out = hp.largest_component(pts)
    assert out.tolist() == np.concatenate([big, big[:5]]).tolist()


def test_a_cloud_of_one_repeated_point_is_returned_as_it_is():
    pts = np.zeros((60, 3))
    assert hp.largest_component(pts) is pts


def test_prepare_cloud_isolating_a_scan_of_twinned_points_keeps_the_scan():
    # One connected scan, every point three times: isolating its main component must be a
    # no-op, so the cloud is the one the same scan gives with isolation off.
    pts = np.repeat(_grid(60), 3, axis=0)
    isolated = hp.prepare_cloud(pts, None, isolate_main=True)
    assert len(isolated) > 100
    assert isolated == hp.prepare_cloud(pts, None)


# ------------------------------------------------------ POSITION with fewer than 3 columns


def _one_triangle(ptype: str, ncomp: int) -> bytes:
    values = [float(i) for i in range(3 * ncomp)]
    js = {
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": ptype}],
        "bufferViews": [{}],
    }
    return _glb(js, struct.pack(f"<{len(values)}f", *values))


@pytest.mark.parametrize("ptype,ncomp", [("VEC2", 2), ("SCALAR", 1)])
@pytest.mark.parametrize("reader", [hp.points_arrays, hp.mesh_arrays])
def test_a_position_accessor_narrower_than_vec3_is_a_malformed_glb(reader, ptype, ncomp):
    with pytest.raises(hp.MalformedGLB, match=r"accessors\[0\].*POSITION.*" + ptype):
        reader(_one_triangle(ptype, ncomp))


@pytest.mark.parametrize("ptype,ncomp", [("VEC3", 3), ("VEC4", 4)])
def test_a_vec3_or_wider_position_is_still_read_as_three_columns(ptype, ncomp):
    data = _one_triangle(ptype, ncomp)
    expect = [[float(r * ncomp + c) for c in range(3)] for r in range(3)]
    assert hp.points_arrays(data).tolist() == expect
    P, T = hp.mesh_arrays(data)
    assert P.tolist() == expect
    assert T.tolist() == [[0, 1, 2]]


def test_a_narrow_position_is_refused_even_beside_a_good_primitive():
    # One file, two primitives: a VEC3 and a VEC2. Before, np.concatenate refused the pair
    # with a shape message that named neither; now the VEC2 accessor is named.
    vec3 = struct.pack("<9f", *range(9))
    vec2 = struct.pack("<6f", *range(6))
    js = {
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0}}, {"attributes": {"POSITION": 1}}]}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
        ],
        "bufferViews": [{"byteOffset": 0}, {"byteOffset": 36}],
    }
    for reader in (hp.points_arrays, hp.mesh_arrays):
        with pytest.raises(hp.MalformedGLB, match=r"accessors\[1\]"):
            reader(_glb(js, vec3 + vec2))


def test_a_narrow_non_position_attribute_is_still_ignored():
    # Positive control: only POSITION is held to VEC3; a TEXCOORD_0 (VEC2) is never read.
    pos = struct.pack("<9f", *range(9))
    uv = struct.pack("<6f", *range(6))
    js = {
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
        ],
        "bufferViews": [{"byteOffset": 0}, {"byteOffset": 36}],
    }
    assert hp.points_arrays(_glb(js, pos + uv)).shape == (3, 3)


# ------------------------------------------------------------- deeply nested JSON chunk


@pytest.mark.parametrize("reader", [hp.points_arrays, hp.mesh_arrays])
def test_a_json_chunk_nested_past_the_parser_s_depth_is_a_malformed_glb(reader, monkeypatch):
    # How deep json.loads goes before it raises RecursionError is the interpreter's call, not a
    # fixed number: on CPython 3.14 the limit is the C stack, and the guardrails job's 3.14 parsed
    # this 100k-deep chunk whole (so the reader saw a list and said "not an object"). Make the
    # parser give up here the way it does past its depth, whatever that depth is on this machine.
    def past_the_parser_s_depth(s, *args, **kwargs):
        raise RecursionError("maximum recursion depth exceeded while decoding a JSON array")

    monkeypatch.setattr(hp, "json", types.SimpleNamespace(loads=past_the_parser_s_depth))
    depth = 100_000
    body = b"[" * depth + b"]" * depth
    with pytest.raises(hp.MalformedGLB, match="nested"):
        reader(_raw_glb(body, b""))


def test_a_json_chunk_nested_a_little_is_still_parsed_and_judged_by_shape():
    # Positive control: shallow nesting reaches the shape check as before.
    body = b"[" * 50 + b"]" * 50
    with pytest.raises(hp.MalformedGLB, match="not an object"):
        hp.points_arrays(_raw_glb(body, b""))
