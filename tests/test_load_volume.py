"""`volume_convert._load_volume`, pinned to exact values (nightly mutation survivors, #195).

`_load_volume` is the reader behind `volume_to_glb`: it turns a NIfTI file, a multipage TIFF or a
directory of TIFF slices into a float32 volume and its voxel spacing. The six tests that reached
it (test_volume_convert.py) each call `volume_to_glb` and check that a mesh with faces comes
back, or that some `VolumeConvertError` is raised. The nightly mutation run left 43 of the
function's 75 mutants alive under them: no test passed a directory of slices, a `.nii.gz` or a
`.tiff`, and none looked at the array's values or dtype, at the spacing, or at what a refusal
says.

Every test here calls the loader itself and compares whole values: the array voxel by voxel, its
dtype, the spacing and the type of each of its numbers, and a refusal's whole message. A test
that expects a refusal also loads a valid input, so it cannot pass by refusing everything.

No network, subprocess, Blender or GPU is involved: each input is a few small files written to
tmp_path with the same libraries the loader reads them with.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest
import tifffile
from nibabel.cifti2 import cifti2_axes

from app.volume_convert import VolumeConvertError, _load_volume

UNIT = (1.0, 1.0, 1.0)

# The voxels of `_ramp(2, 3, 4)`, written out: two pages of three rows of four.
RAMP_2X3X4 = [
    [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
    [[12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]],
]
# The voxels of `_slice(1)`, `_slice(2)` and `_slice(3)`.
SLICE_1 = [[10, 11, 12], [13, 14, 15]]
SLICE_2 = [[20, 21, 22], [23, 24, 25]]
SLICE_3 = [[30, 31, 32], [33, 34, 35]]


def _voxels(k):
    """The voxels of `_slice(k)`, for stacks too long to write out."""
    return [[10 * k, 10 * k + 1, 10 * k + 2], [10 * k + 3, 10 * k + 4, 10 * k + 5]]


def _ramp(*shape, dtype=np.uint16):
    """An integer volume in which every voxel differs: a swapped axis or a lost page shows."""
    return np.arange(int(np.prod(shape)), dtype=dtype).reshape(shape)


def _slice(k):
    """Slice `k` of a stack, 2 rows by 3 columns: six values that no other slice holds."""
    return (k * 10 + np.arange(6, dtype=np.uint16)).reshape(2, 3)


def _write_tiff(path, array):
    """Write `array` as grayscale pages: a 3-D array becomes a stack, one page per first index.

    Left to itself tifffile stores a small array whose last axis is 3 or 4 long as one RGB(A)
    image, which is not the z-stack these tests mean.
    """
    tifffile.imwrite(str(path), array, photometric="minisblack")


def _write_cifti(path, *shape):
    """Write a CIFTI-2 file of `shape`: values per named map and brain structure, no voxel grid.

    The last two axes are three named maps over two grey-matter voxels; a third, leading axis is
    a time series of that.
    """
    grey = np.zeros((2, 2, 2), dtype=bool)
    grey[0, 0, 0] = grey[1, 1, 1] = True
    axes = [
        cifti2_axes.ScalarAxis(["a", "b", "c"]),
        cifti2_axes.BrainModelAxis.from_mask(grey, affine=np.eye(4), name="thalamus_left"),
    ]
    if len(shape) == 3:
        axes.insert(0, cifti2_axes.SeriesAxis(start=0, step=1, size=shape[0]))
    nib.save(nib.Cifti2Image(_ramp(*shape, dtype=np.float32), header=axes), str(path))


def _check(loaded, voxels, spacing):
    """The loader's whole return value: a float32 array of exactly `voxels`, and `spacing`.

    The dtype is asserted on its own because the comparison of values cannot see it (an integer
    array's 3 equals 3.0), and likewise the type of each spacing number.
    """
    vol, got_spacing = loaded
    assert isinstance(vol, np.ndarray)
    assert vol.dtype == np.float32
    assert vol.tolist() == voxels
    assert type(got_spacing) is tuple
    assert got_spacing == spacing
    assert [type(s) for s in got_spacing] == [float, float, float]


def _refusal(path):
    """The VolumeConvertError the loader raises for `path`."""
    with pytest.raises(VolumeConvertError) as refused:
        _load_volume(str(path))
    return refused.value


@pytest.mark.parametrize("name", ["scan.tif", "scan.tiff", "SCAN.TIF", "Scan.Tiff", "scan.v2.tif"])
def test_a_tiff_stack_loads_page_by_page_as_float32_with_unit_spacing(tmp_path, name):
    path = tmp_path / name
    _write_tiff(path, _ramp(2, 3, 4))  # stored as uint16
    _check(_load_volume(str(path)), RAMP_2X3X4, UNIT)


@pytest.mark.parametrize(
    "name", ["brain.nii", "brain.nii.gz", "BRAIN.NII", "BRAIN.NII.GZ", "sub-01.T1w.nii.gz"]
)
@pytest.mark.parametrize("image", [nib.Nifti1Image, nib.Nifti2Image])
def test_a_nifti_loads_as_float32_with_its_header_zooms_as_spacing(tmp_path, name, image):
    path = tmp_path / name
    # Three different zooms, each exact in the float32 a NIfTI-1 header stores them as.
    affine = np.diag([0.5, 1.25, 2.0, 1.0])
    nib.save(image(_ramp(2, 3, 4, dtype=np.int16), affine), str(path))
    _check(_load_volume(str(path)), RAMP_2X3X4, (0.5, 1.25, 2.0))


@pytest.mark.parametrize("ext", [".tif", ".tiff"])
def test_a_directory_of_slices_is_stacked_in_name_order_as_float32_with_unit_spacing(tmp_path, ext):
    # Written out of order, beside files that are not slices.
    for name, k in [("z002", 3), ("z000", 1), ("z001", 2)]:
        _write_tiff(tmp_path / f"{name}{ext}", _slice(k))
    (tmp_path / "notes.txt").write_text("not a slice")
    (tmp_path / "z003.png").write_bytes(b"not a slice either")
    _check(_load_volume(str(tmp_path)), [SLICE_1, SLICE_2, SLICE_3], UNIT)


def test_numbered_slices_are_stacked_by_number_whether_or_not_their_names_are_padded(tmp_path):
    # Regression: slices were sorted as text, so s10, s11 and s12 were stacked between s1 and s2
    # and the volume came out scrambled, with no error.
    padded, bare, fields = tmp_path / "padded", tmp_path / "bare", tmp_path / "fields"
    for directory in (padded, bare, fields):
        directory.mkdir()
    for k in [12, 3, 7, 1, 10, 5, 9, 2, 11, 6, 4, 8]:  # written in no order at all
        _write_tiff(padded / f"s{k:03d}.tif", _slice(k))
        _write_tiff(bare / f"s{k}.tif", _slice(k))
    in_scan_order = [_voxels(k) for k in range(1, 13)]
    _check(_load_volume(str(padded)), in_scan_order, UNIT)  # control: text order is scan order
    _check(_load_volume(str(bare)), in_scan_order, UNIT)

    # Every number in a name counts, not only the last one: run 2 comes before run 10, and
    # within a run slice 9 before slice 10.
    names = ["r2_s9.tif", "r2_s10.tif", "r10_s9.tif", "r10_s10.tif"]
    for k in [3, 1, 4, 2]:
        _write_tiff(fields / names[k - 1], _slice(k))
    _check(_load_volume(str(fields)), [_voxels(k) for k in (1, 2, 3, 4)], UNIT)


def test_tif_and_tiff_slices_in_one_directory_are_stacked_together_by_name(tmp_path):
    # Regression: every .tif was stacked before any .tiff, so `mixed` came out s2, s4, s1, s3.
    alike, mixed = tmp_path / "alike", tmp_path / "mixed"
    alike.mkdir()
    mixed.mkdir()
    for k in [3, 2, 4, 1]:
        _write_tiff(alike / f"s{k}.tif", _slice(k))
        _write_tiff(mixed / (f"s{k}.tif" if k % 2 == 0 else f"s{k}.tiff"), _slice(k))
    in_scan_order = [_voxels(k) for k in (1, 2, 3, 4)]
    _check(_load_volume(str(alike)), in_scan_order, UNIT)  # control: one extension
    _check(_load_volume(str(mixed)), in_scan_order, UNIT)


def test_slices_are_found_whatever_the_case_of_their_extension(tmp_path):
    # Regression: a directory of .TIF slices was refused as holding "no .tif/.tiff slices",
    # though a single file named .TIF loaded.
    lower, upper = tmp_path / "lower", tmp_path / "upper"
    lower.mkdir()
    upper.mkdir()
    for stem, ext, k in [("s002", ".tif", 2), ("s003", ".tiff", 3), ("s001", ".tif", 1)]:
        _write_tiff(lower / f"{stem}{ext}", _slice(k))
        _write_tiff(upper / f"{stem}{ext}".upper(), _slice(k))
    _write_tiff(upper / "s004.Tif", _slice(4))
    _check(_load_volume(str(lower)), [SLICE_1, SLICE_2, SLICE_3], UNIT)  # control
    _check(_load_volume(str(upper)), [SLICE_1, SLICE_2, SLICE_3, _voxels(4)], UNIT)


def test_names_that_differ_only_in_padding_are_stacked_in_one_fixed_order(tmp_path):
    # s1, s01, s001 ... all count as slice 1. Their order must not be whatever order the disk
    # lists them in, so the name as text decides: more padding first.
    paddings = [3, 1, 6, 2, 5, 4]  # written in no order at all
    for width in paddings:
        _write_tiff(tmp_path / f"s{1:0{width}d}.tif", _slice(width))
    _check(_load_volume(str(tmp_path)), [_voxels(w) for w in (6, 5, 4, 3, 2, 1)], UNIT)


def test_a_directory_without_slices_is_refused_by_name_until_it_holds_one(tmp_path):
    message = f"{tmp_path}: no .tif/.tiff slices in directory"
    assert str(_refusal(tmp_path)) == message  # empty
    (tmp_path / "notes.txt").write_text("not a slice")
    assert str(_refusal(tmp_path)) == message  # holding only other files

    _write_tiff(tmp_path / "z000.tif", _slice(1))
    _check(_load_volume(str(tmp_path)), [SLICE_1], UNIT)


def test_an_unreadable_slice_is_refused_in_the_readers_words_and_loads_once_replaced(tmp_path):
    _write_tiff(tmp_path / "z000.tif", _slice(1))
    bad = tmp_path / "z001.tif"
    bad.write_bytes(b"not a tiff")
    with pytest.raises(tifffile.TiffFileError) as cause:  # what tifffile says of that file
        tifffile.imread(str(bad))
    refused = _refusal(tmp_path)
    assert str(refused) == f"{tmp_path}: unreadable TIFF slices: {cause.value}"
    assert type(refused.__cause__) is tifffile.TiffFileError

    _write_tiff(bad, _slice(2))
    _check(_load_volume(str(tmp_path)), [SLICE_1, SLICE_2], UNIT)


def test_slices_of_different_sizes_are_refused_and_load_once_they_match(tmp_path):
    _write_tiff(tmp_path / "z000.tif", _slice(1))
    _write_tiff(tmp_path / "z001.tif", _ramp(4, 4))
    with pytest.raises(ValueError) as cause:  # what numpy says of stacking the two
        np.stack([_slice(1), _ramp(4, 4)])
    refused = _refusal(tmp_path)
    assert str(refused) == f"{tmp_path}: unreadable TIFF slices: {cause.value}"
    assert type(refused.__cause__) is ValueError

    _write_tiff(tmp_path / "z001.tif", _slice(2))
    _check(_load_volume(str(tmp_path)), [SLICE_1, SLICE_2], UNIT)


@pytest.mark.parametrize(
    "array, photometric, files, said",
    [
        (_ramp(2, 3, 3, dtype=np.uint8), "rgb", 2, "(2, 2, 3, 3)"),
        (_ramp(2, 3, 4), "minisblack", 1, "(1, 2, 3, 4)"),
        (_ramp(5), None, 2, "(2, 5)"),  # tifffile reads a 1-D array back as it was written
    ],
    ids=["colour slices", "a multipage stack in a directory", "1-D slices"],
)
def test_slices_that_are_not_2d_are_refused_with_the_stacks_shape_and_2d_ones_load(
    tmp_path, array, photometric, files, said
):
    # Regression: whatever the files held was stacked and returned, so colour slices and a
    # multipage stack lying in a directory came back as 4-D arrays, not as a volume.
    odd, flat = tmp_path / "odd", tmp_path / "flat"
    odd.mkdir()
    flat.mkdir()
    for k in range(files):
        tifffile.imwrite(str(odd / f"s{k}.tif"), array, photometric=photometric)
    assert str(_refusal(odd)) == f"{odd}: expected 2-D TIFF slices, got a stack of shape {said}"

    for k in (1, 2):
        _write_tiff(flat / f"s{k}.tif", _slice(k))
    _check(_load_volume(str(flat)), [SLICE_1, SLICE_2], UNIT)


def test_an_unreadable_nifti_is_refused_in_nibabels_words_and_a_valid_one_loads(tmp_path):
    bad = tmp_path / "bad.nii"
    bad.write_bytes(b"not a nifti")
    with pytest.raises(nib.filebasedimages.ImageFileError) as cause:  # nibabel, on that file
        nib.load(str(bad))
    refused = _refusal(bad)
    assert str(refused) == f"{bad}: unreadable NIfTI: {cause.value}"
    assert type(refused.__cause__) is nib.filebasedimages.ImageFileError

    missing = tmp_path / "missing.nii.gz"
    with pytest.raises(FileNotFoundError) as cause:
        nib.load(str(missing))
    refused = _refusal(missing)
    assert str(refused) == f"{missing}: unreadable NIfTI: {cause.value}"
    assert type(refused.__cause__) is FileNotFoundError

    nib.save(nib.Nifti1Image(_ramp(2, 3, 4, dtype=np.int16), np.eye(4)), str(missing))
    _check(_load_volume(str(missing)), RAMP_2X3X4, UNIT)


@pytest.mark.parametrize(
    "shape, said",
    [
        ((6,), "(6,)"),
        ((2, 3), "(2, 3)"),
        ((2, 3, 4, 1), "(2, 3, 4, 1)"),
        ((2, 3, 4, 5), "(2, 3, 4, 5)"),
    ],
)
def test_a_nifti_that_is_not_3d_is_refused_with_its_shape_and_a_3d_one_loads(tmp_path, shape, said):
    # Regression: the loader returned these arrays as they were, the 1-D and 2-D ones with a
    # unit spacing it made up, and marching cubes was left to refuse them.
    affine = np.diag([0.5, 1.25, 2.0, 1.0])
    flat = tmp_path / "flat.nii"
    nib.save(nib.Nifti1Image(_ramp(*shape, dtype=np.int16), affine), str(flat))
    assert str(_refusal(flat)) == f"{flat}: expected a 3-D NIfTI volume, got shape {said}"

    volume = tmp_path / "volume.nii"
    nib.save(nib.Nifti1Image(_ramp(2, 3, 4, dtype=np.int16), affine), str(volume))
    _check(_load_volume(str(volume)), RAMP_2X3X4, (0.5, 1.25, 2.0))


@pytest.mark.parametrize("shape", [(3, 2), (4, 3, 2)])
def test_a_cifti_file_is_refused_in_nibabels_words_and_a_nifti_volume_loads(tmp_path, shape):
    # Regression: a CIFTI-2 file is named .nii and nibabel opens it, but its header has no voxel
    # sizes to give. Asking for them raised an AttributeError that left the loader as it was,
    # not as a VolumeConvertError, whether the file held two axes or three.
    cifti = tmp_path / "map.dscalar.nii"
    _write_cifti(cifti, *shape)
    with pytest.raises(AttributeError) as cause:  # nibabel, asked for that file's voxel sizes
        nib.load(str(cifti)).header.get_zooms()
    refused = _refusal(cifti)
    assert str(refused) == f"{cifti}: unreadable NIfTI: {cause.value}"
    assert type(refused.__cause__) is AttributeError

    volume = tmp_path / "volume.nii"
    nib.save(nib.Nifti1Image(_ramp(2, 3, 4, dtype=np.int16), np.eye(4)), str(volume))
    _check(_load_volume(str(volume)), RAMP_2X3X4, UNIT)


def test_an_unreadable_tiff_is_refused_in_tifffiles_words_and_a_valid_one_loads(tmp_path):
    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"not a tiff")
    with pytest.raises(tifffile.TiffFileError) as cause:  # tifffile, on that file
        tifffile.imread(str(bad))
    refused = _refusal(bad)
    assert str(refused) == f"{bad}: unreadable TIFF: {cause.value}"
    assert type(refused.__cause__) is tifffile.TiffFileError

    missing = tmp_path / "missing.tiff"
    with pytest.raises(FileNotFoundError) as cause:
        tifffile.imread(str(missing))
    refused = _refusal(missing)
    assert str(refused) == f"{missing}: unreadable TIFF: {cause.value}"
    assert type(refused.__cause__) is FileNotFoundError

    _write_tiff(missing, _ramp(2, 3, 4))
    _check(_load_volume(str(missing)), RAMP_2X3X4, UNIT)


@pytest.mark.parametrize("shape, said", [((2, 3), "(2, 3)"), ((2, 3, 4, 5), "(2, 3, 4, 5)")])
def test_a_tiff_that_is_not_3d_is_refused_with_its_shape_and_a_3d_one_loads(tmp_path, shape, said):
    flat = tmp_path / "flat.tif"
    _write_tiff(flat, _ramp(*shape))
    assert str(_refusal(flat)) == f"{flat}: expected a 3-D TIFF stack, got shape {said}"

    stack = tmp_path / "stack.tif"
    _write_tiff(stack, _ramp(2, 3, 4))
    _check(_load_volume(str(stack)), RAMP_2X3X4, UNIT)


@pytest.mark.parametrize("name", ["scan.xyz", "scan", "scan.gz", "scan.tif.gz", "scan.nii.bak"])
def test_a_name_the_loader_does_not_take_is_refused_and_the_same_file_loads_as_tif(tmp_path, name):
    path = tmp_path / name
    _write_tiff(path, _ramp(2, 3, 4))  # a good TIFF stack, under a name not taken
    unsupported = f"{path}: unsupported volume format (need .nii/.nii.gz/.tif/.tiff)"
    assert str(_refusal(path)) == unsupported

    taken = tmp_path / "scan.tif"
    taken.write_bytes(path.read_bytes())
    _check(_load_volume(str(taken)), RAMP_2X3X4, UNIT)
