"""Property tests for `app.volume_convert`: the invariants every volume keeps, over generated
volumes rather than hand-picked ones. Derandomized, like tests/test_property_fuzz.py, so a run on
CI sees the same examples as a run here.

- The TIFF and NIfTI readers hand back exactly the voxels written, as float32, and the spacing
  the file states.
- A directory of numbered slices is stacked by number, whatever order the files were written in.
- `volume_to_glb` either raises VolumeConvertError or returns a GLB whose JSON chunk is JSON,
  within the face budget or with a warning that says it is not. Nothing else escapes it.
- Undecimated, every vertex lies inside the scanned box. (The quadric decimator moves vertices
  to where they best fit the faces it merged, which can be a little outside it.)
- A surface around voxels that do not touch the volume's edge is closed and faces outward:
  its signed volume is positive.
- Voxel spacing scales the surface axis by axis and changes nothing else.
- A threshold outside the open range (min, max) of the voxels is refused, whatever it is.

No network, subprocess, Blender or GPU: each example writes a few small files to a temporary
directory.
"""

from __future__ import annotations

import contextlib
import io
import json
import struct
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import tifffile
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from app.volume_convert import VolumeConvertError, _load_volume, volume_to_glb

PROPERTY = settings(derandomize=True, max_examples=40, deadline=None, database=None)
_DTYPES = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}  # glTF componentType


def _shapes(low=1, high=5):
    return st.tuples(*(st.integers(low, high) for _ in range(3)))


def _write_stack(path, voxels):
    tifffile.imwrite(str(path), voxels, photometric="minisblack")
    return str(path)


def _gltf(glb):
    """(the JSON chunk parsed strictly, vertices, faces) of a GLB."""
    magic, version, total = struct.unpack_from("<4sII", glb, 0)
    assert (magic, version, total) == (b"glTF", 2, len(glb))
    (json_len,) = struct.unpack_from("<I", glb, 12)

    def not_json(constant):
        raise AssertionError(f"{constant} in the GLB's JSON chunk")

    doc = json.loads(glb[20 : 20 + json_len], parse_constant=not_json)
    (bin_len,) = struct.unpack_from("<I", glb, 20 + json_len)
    blob = glb[28 + json_len : 28 + json_len + bin_len]

    def read(index):
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        count = accessor["count"] * (3 if accessor["type"] == "VEC3" else 1)
        return np.frombuffer(blob, _DTYPES[accessor["componentType"]], count, start).reshape(-1, 3)

    (mesh,) = doc["meshes"]
    (primitive,) = mesh["primitives"]
    return doc, read(primitive["attributes"]["POSITION"]), read(primitive["indices"])


def _signed_volume(vertices, faces):
    a, b, c = (vertices[faces[:, k]].astype(np.float64) for k in range(3))
    return float(np.einsum("ij,ij->", a, np.cross(b, c))) / 6


# --- the readers ----------------------------------------------------------------------------


@PROPERTY
@given(hnp.arrays(np.uint16, _shapes()))
def test_a_tiff_stack_loads_back_voxel_for_voxel(voxels):
    with tempfile.TemporaryDirectory() as tmp:
        vol, spacing = _load_volume(_write_stack(Path(tmp) / "scan.tif", voxels))
    assert vol.dtype == np.float32
    assert vol.shape == voxels.shape
    assert np.array_equal(vol, voxels)
    assert spacing == (1.0, 1.0, 1.0)


_ZOOM = st.floats(2.0**-10, 2.0**10, allow_nan=False, allow_infinity=False, width=32)


@PROPERTY
@given(hnp.arrays(np.int16, _shapes()), st.tuples(_ZOOM, _ZOOM, _ZOOM))
def test_a_nifti_loads_back_with_its_header_zooms_as_spacing(voxels, zooms):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "scan.nii.gz"
        nib.save(nib.Nifti1Image(voxels, np.diag([*zooms, 1.0])), str(path))
        vol, spacing = _load_volume(str(path))
    assert vol.dtype == np.float32
    assert np.array_equal(vol, voxels)
    assert spacing == tuple(float(np.float32(z)) for z in zooms)


@PROPERTY
@given(st.permutations(range(1, 13)), st.sampled_from([".tif", ".tiff", ".TIF"]))
def test_numbered_slices_stack_by_number_whatever_order_they_were_written_in(order, ext):
    with tempfile.TemporaryDirectory() as tmp:
        for k in order:
            _write_stack(Path(tmp) / f"slice{k}{ext}", np.full((2, 2), k, np.uint8))
        vol, _ = _load_volume(tmp)
    assert vol[:, 0, 0].tolist() == list(range(1, 13))


# --- volume_to_glb --------------------------------------------------------------------------


# Mostly levels inside 0..255, so most examples convert; now and then one at or past an end.
_OUTCOME_THRESHOLD = st.one_of(
    st.none(), st.floats(1, 254, allow_nan=False), st.sampled_from([-10.0, 0.0, 255.0, 300.0])
)


# Volumes with some contrast: a flat one has its own pinned refusal (test_volume_to_glb.py).
_CONTRAST = hnp.arrays(np.uint8, _shapes(2, 6), elements=st.sampled_from([0, 40, 200, 255])).filter(
    lambda a: a.min() < a.max()
)


@PROPERTY
@given(_CONTRAST, _OUTCOME_THRESHOLD, st.integers(1, 400), st.integers(1, 2))
def test_a_volume_converts_to_a_valid_glb_within_its_budget_or_is_refused(
    voxels, threshold, max_faces, step_size
):
    printed = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(printed):
        path = _write_stack(Path(tmp) / "scan.tif", voxels)
        try:
            glb = volume_to_glb(path, threshold=threshold, max_faces=max_faces, step_size=step_size)
        except VolumeConvertError as refused:
            assert str(refused).startswith(f"{path}: ")
            return
    doc, vertices, faces = _gltf(glb)
    assert 1 <= len(faces)
    assert np.isfinite(vertices).all()
    assert faces.max() < len(vertices)
    if len(faces) <= max_faces:
        assert printed.getvalue() == ""
    else:
        assert printed.getvalue() == (
            f"WARNING: {path}: mesh exceeds face budget after decimation "
            f"({len(faces)} faces > {max_faces} limit); returning over-budget mesh\n"
        )
    # The accessor bounds a viewer frames the model by are the vertices' own.
    (primitive,) = doc["meshes"][0]["primitives"]
    position = doc["accessors"][primitive["attributes"]["POSITION"]]
    assert position["min"] == vertices.min(axis=0).tolist()
    assert position["max"] == vertices.max(axis=0).tolist()


@PROPERTY
@given(_CONTRAST, st.one_of(st.none(), st.floats(1, 254, allow_nan=False)))
def test_an_undecimated_surface_lies_inside_the_scanned_box(voxels, threshold):
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_stack(Path(tmp) / "scan.tif", voxels)
        try:
            glb = volume_to_glb(path, threshold=threshold)  # 200,000 faces: never decimated here
        except VolumeConvertError:
            return
    _, vertices, _ = _gltf(glb)
    assert (vertices >= 0).all()
    assert (vertices <= np.array(voxels.shape) - 1).all()


_INTERIOR = hnp.arrays(np.bool_, (4, 4, 4), elements=st.booleans()).filter(lambda a: a.any())


@PROPERTY
@given(_INTERIOR)
def test_a_surface_away_from_the_edges_is_closed_and_faces_out_of_the_bright_voxels(bright):
    voxels = np.zeros((6, 6, 6), np.uint8)
    voxels[1:5, 1:5, 1:5] = np.where(bright, 255, 0)
    with tempfile.TemporaryDirectory() as tmp:
        glb = volume_to_glb(_write_stack(Path(tmp) / "scan.tif", voxels), threshold=127.5)
    _, vertices, faces = _gltf(glb)
    # Closed: every edge is shared by exactly two triangles, once in each direction.
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    directed = {tuple(e) for e in edges.tolist()}
    assert len(directed) == len(edges)
    assert all((b, a) in directed for a, b in directed)
    # Outward: the volume the triangles enclose, as listed, is positive.
    assert _signed_volume(vertices, faces) > 0


_SPACING = st.sampled_from([0.25, 0.5, 1.0, 2.0, 4.0])


@PROPERTY
@given(
    hnp.arrays(np.uint8, (4, 4, 4), elements=st.sampled_from([0, 255])).filter(
        lambda a: 0 < a.sum() < 255 * a.size
    ),
    st.tuples(_SPACING, _SPACING, _SPACING),
)
def test_voxel_spacing_scales_each_axis_and_nothing_else(voxels, zooms):
    with tempfile.TemporaryDirectory() as tmp:
        unit = Path(tmp) / "unit.nii"
        scaled = Path(tmp) / "scaled.nii"
        nib.save(nib.Nifti1Image(voxels, np.eye(4)), str(unit))
        nib.save(nib.Nifti1Image(voxels, np.diag([*zooms, 1.0])), str(scaled))
        _, unit_vertices, unit_faces = _gltf(volume_to_glb(str(unit), threshold=127.5))
        _, vertices, faces = _gltf(volume_to_glb(str(scaled), threshold=127.5))
    assert np.array_equal(faces, unit_faces)
    # Powers of two: the scaled coordinates are exact in float32.
    assert np.array_equal(vertices, unit_vertices * np.array(zooms, np.float32))


@PROPERTY
@given(
    hnp.arrays(np.uint8, (3, 3, 3), elements=st.integers(10, 200)).filter(
        lambda a: a.min() < a.max()
    ),
    st.data(),
)
def test_a_threshold_outside_the_open_range_of_the_voxels_is_refused(voxels, data):
    low, high = float(voxels.min()), float(voxels.max())
    threshold = data.draw(
        st.one_of(
            st.floats(max_value=low, allow_nan=False),
            st.floats(min_value=high, allow_nan=False),
            st.just(float("nan")),
        )
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = _write_stack(Path(tmp) / "scan.tif", voxels)
        try:
            volume_to_glb(path, threshold=threshold)
        except VolumeConvertError as refused:
            assert str(refused) == f"{path}: threshold {threshold} outside volume range"
        else:
            raise AssertionError(f"threshold {threshold} outside [{low}, {high}] converted")
