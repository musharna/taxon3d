"""Inputs `app.volume_convert` took as a volume when they were not one, or refused for the wrong
reason (deep review, 2026-12-15).

Each regression sits beside a positive control that converts. No network, subprocess, Blender or
GPU is involved: every input is a few small files written to tmp_path.

- A single 2-D colour `.tif` (a photo, a preview image) has the shape (rows, columns, 3) and
  was read as a stack of three slices, so it came back as a mesh of nonsense. The slice-directory
  reader already refuses colour slices.
- A NIfTI header whose voxel size is NaN or infinite (nibabel repairs a zero or a negative one,
  not these) gave marching cubes that spacing, and the GLB came back with NaN or Infinity in its
  JSON chunk: not JSON, so no viewer can open it, returned as a success.
- A volume holding NaN voxels, with a threshold well inside its values, was refused as
  "threshold ... outside volume range": NaN poisons min() and max(), so no threshold could pass.
- A sub-directory whose name ends in .tif, inside a directory of slices, was read as a slice and
  the whole volume was refused as unreadable.
"""

from __future__ import annotations

import json
import os
import struct
import warnings

import nibabel as nib
import numpy as np
import pytest
import tifffile
import trimesh

from app.volume_convert import VolumeConvertError, _load_volume, volume_to_glb

UNIT = (1.0, 1.0, 1.0)


def _lone_voxel(shape=(5, 5, 5), at=(2, 2, 2), value=255, dtype=np.uint8):
    voxels = np.zeros(shape, dtype)
    voxels[at] = value
    return voxels


def _stack(path, voxels):
    tifffile.imwrite(str(path), voxels, photometric="minisblack")
    return str(path)


def _nifti(path, voxels, pixdim):
    """A NIfTI whose header says `pixdim` for the voxel sizes, whatever the affine says."""
    image = nib.Nifti1Image(voxels, np.eye(4))
    image.header["pixdim"][1:4] = pixdim
    nib.save(image, str(path))
    return str(path)


def _gltf_json(glb):
    """The GLB's JSON chunk, parsed as JSON: NaN and Infinity are not JSON, so they raise."""
    (length,) = struct.unpack_from("<I", glb, 12)

    def not_json(constant):
        raise ValueError(f"{constant} is not JSON")

    return json.loads(glb[20 : 20 + length], parse_constant=not_json)


def _refusal(call, *args, **kwargs):
    with pytest.raises(VolumeConvertError) as refused:
        call(*args, **kwargs)
    return str(refused.value)


# --- a 2-D colour TIFF is not a volume ------------------------------------------------------


@pytest.mark.parametrize("samples", [3, 4], ids=["rgb", "rgba"])
def test_a_colour_image_tiff_is_refused_not_read_as_three_slices(tmp_path, samples):
    photo = tmp_path / "preview.tif"
    pixels = np.random.default_rng(0).integers(0, 256, (6, 7, samples), dtype=np.uint8)
    tifffile.imwrite(str(photo), pixels, photometric="rgb")

    said = f"{photo}: expected a 3-D greyscale TIFF stack, got a colour image of shape (6, 7, {samples})"
    assert _refusal(_load_volume, str(photo)) == said
    assert _refusal(volume_to_glb, str(photo)) == said

    # The same numbers written as a greyscale stack of six slices are a volume, and load.
    stack = _stack(tmp_path / "stack.tif", pixels)
    vol, spacing = _load_volume(stack)
    assert (vol.dtype, vol.tolist(), spacing) == (np.float32, pixels.tolist(), UNIT)


def test_a_three_slice_stack_tifffile_stores_as_planar_rgb_still_loads(tmp_path):
    # Left to guess, tifffile stores a (3, rows, columns) uint8 array as one planar RGB image.
    # Read back it is the array as written, slices first: that is a stack, and stays one.
    path = tmp_path / "three.tif"
    voxels = np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        tifffile.imwrite(str(path), voxels)
    with tifffile.TiffFile(str(path)) as tif:
        assert tif.series[0].axes == "SYX"
    vol, spacing = _load_volume(str(path))
    assert (vol.tolist(), spacing) == (voxels.tolist(), UNIT)


def test_an_unreadable_tiff_is_still_refused_in_tifffiles_words(tmp_path):
    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"not a tiff")
    with pytest.raises(tifffile.TiffFileError) as cause:
        tifffile.imread(str(bad))
    with pytest.raises(VolumeConvertError) as refused:
        _load_volume(str(bad))
    assert str(refused.value) == f"{bad}: unreadable TIFF: {cause.value}"
    assert type(refused.value.__cause__) is tifffile.TiffFileError


# --- a voxel size that is not a number ------------------------------------------------------


@pytest.mark.parametrize(
    "pixdim, said",
    [
        ((1.0, 1.0, float("nan")), "(1.0, 1.0, nan)"),
        ((1.0, float("inf"), 1.0), "(1.0, inf, 1.0)"),
        ((float("-inf"), 2.0, 1.0), "(inf, 2.0, 1.0)"),  # nibabel hands back its absolute value
    ],
)
def test_a_nifti_whose_voxel_size_is_not_finite_is_refused(tmp_path, pixdim, said):
    path = _nifti(tmp_path / "scan.nii", _lone_voxel(dtype=np.float32), pixdim)
    message = f"{path}: voxel sizes {said} in the NIfTI header are not finite"
    assert _refusal(_load_volume, path) == message
    assert _refusal(volume_to_glb, path, threshold=127.5) == message


def test_a_nifti_with_finite_voxel_sizes_converts_to_a_glb_that_is_json(tmp_path):
    path = _nifti(tmp_path / "scan.nii", _lone_voxel(dtype=np.float32), (0.5, 2.0, 4.0))
    assert _load_volume(path)[1] == (0.5, 2.0, 4.0)
    glb = volume_to_glb(path, threshold=127.5)
    gltf = _gltf_json(glb)
    (primitive,) = gltf["meshes"][0]["primitives"]
    accessor = gltf["accessors"][primitive["attributes"]["POSITION"]]  # a box around (1, 4, 8)
    assert (accessor["min"], accessor["max"]) == ([0.75, 3.0, 6.0], [1.25, 5.0, 10.0])


# --- NaN voxels -----------------------------------------------------------------------------


@pytest.mark.parametrize("threshold", [127.5, None], ids=["given", "otsu"])
def test_a_volume_with_nan_voxels_is_refused_for_them_not_for_its_threshold(tmp_path, threshold):
    voxels = _lone_voxel(dtype=np.float32)
    voxels[0, 0, 0] = voxels[4, 4, 4] = np.nan
    path = _stack(tmp_path / "masked.tif", voxels)
    said = f"{path}: 2 of 125 voxels are NaN, so no iso-level can be placed among them"
    assert _refusal(volume_to_glb, path, threshold=threshold) == said

    everywhere = _stack(tmp_path / "nan.tif", np.full((3, 3, 3), np.nan, np.float32))
    assert _refusal(volume_to_glb, everywhere, threshold=threshold) == (
        f"{everywhere}: 27 of 27 voxels are NaN, so no iso-level can be placed among them"
    )

    # Without them the volume converts at that threshold: a whole octahedron of 8 faces.
    finite = _stack(tmp_path / "finite.tif", _lone_voxel(dtype=np.float32))
    glb = volume_to_glb(finite, threshold=threshold)
    assert len(trimesh.load(trimesh.util.wrap_as_stream(glb), file_type="glb").triangles) == 8


# --- a directory among the slices -----------------------------------------------------------


def _slices(directory, count=3):
    directory.mkdir()
    for k in range(count):
        _stack(directory / f"s{k}.tif", np.full((2, 3), 10 * k, np.uint8))
    return [np.full((2, 3), 10 * k).tolist() for k in range(count)]


def test_a_sub_directory_named_like_a_slice_is_not_read_as_one(tmp_path):
    scan = tmp_path / "scan"
    expected = _slices(scan)
    assert _load_volume(str(scan))[0].tolist() == expected  # control: slices alone

    (scan / "thumbnails.tif").mkdir()
    vol, spacing = _load_volume(str(scan))
    assert (vol.tolist(), spacing) == (expected, UNIT)


def test_a_slice_that_is_a_broken_link_still_refuses_the_volume(tmp_path):
    # Leaving a slice out would stack the rest as if it were never taken: the volume must fail.
    scan = tmp_path / "scan"
    _slices(scan)
    os.symlink(tmp_path / "gone.tif", scan / "s3.tif")
    refused = _refusal(_load_volume, str(scan))
    assert refused.startswith(f"{scan}: unreadable TIFF slices: ")
    assert "gone.tif" in refused


# --- one bad volume in a batch --------------------------------------------------------------


def test_a_batch_skips_each_bad_volume_and_hosts_the_good_one(tmp_path):
    from app.database import SessionLocal, init_db
    from app.models import Category, Task
    from scripts.source_volumetric import ingest_volumetric

    init_db()
    title = "volume_convert review — batch scoping"
    db = SessionLocal()
    try:
        category = db.query(Category).filter_by(slug="plants").first()
        if category is None:
            category = Category(slug="plants", name="Plants")
            db.add(category)
            db.flush()
        db.add(Task(category_id=category.id, title=title, prompt="p"))
        db.commit()

        good = _stack(tmp_path / "a_good.tif", _lone_voxel())
        photo = tmp_path / "b_photo.tif"
        tifffile.imwrite(str(photo), _lone_voxel((6, 7, 3), (3, 3, 1)), photometric="rgb")
        nan_size = _nifti(tmp_path / "c_nan.nii", _lone_voxel(dtype=np.float32), (1, 1, np.nan))
        masked = _lone_voxel(dtype=np.float32)
        masked[0, 0, 0] = np.nan
        nan_voxel = _stack(tmp_path / "d_masked.tif", masked)

        report = ingest_volumetric(
            db,
            [good, str(photo), nan_size, nan_voxel],
            dataset="ipk-barley-mri",
            to_glb=lambda p: volume_to_glb(p, threshold=127.5),
            task_title=title,
            limit=10,
        )
    finally:
        db.close()
    assert report == {
        "hosted": 1,
        "skipped": 3,
        "errors": 0,
        "by_depiction": {"root_system": 1},
    }


# --- a marching-cubes result with no faces --------------------------------------------------


def test_marching_cubes_returning_no_faces_is_refused_as_an_empty_surface(tmp_path, monkeypatch):
    # scikit-image raises rather than return an empty surface today; the guard is for a version
    # that returns one, and it names the threshold that found nothing.
    from skimage import measure

    path = _stack(tmp_path / "voxel.tif", _lone_voxel())
    real = measure.marching_cubes

    def no_faces(*args, **kwargs):
        verts, _faces, normals, values = real(*args, **kwargs)
        return verts, np.zeros((0, 3), np.int64), normals, values

    monkeypatch.setattr(measure, "marching_cubes", no_faces)
    assert _refusal(volume_to_glb, path, threshold=127.5) == (
        f"{path}: empty surface at threshold 127.5"
    )
    monkeypatch.undo()
    assert len(_gltf_json(volume_to_glb(path, threshold=127.5))["meshes"]) == 1
