"""Convert a volumetric scan (CT / micro-CT / X-ray / MRI) to a surface-mesh GLB for
<model-viewer>. The volumetric sibling of mesh_convert.py (meshes) and points_convert.py
(point clouds): here the data is a 3-D intensity volume, so we threshold it to an occupancy
field and extract an iso-surface with marching cubes. trimesh + numpy were already deps;
scikit-image / nibabel / tifffile are added for this modality.

Reads a NIfTI (.nii/.nii.gz; voxel spacing from the affine) or a TIFF z-stack (.tif/.tiff,
a single multipage file OR a directory of slices; isotropic unit spacing). Other formats raise
VolumeConvertError — add a reader when a dataset needs it (DICOM/RAW are deliberately deferred).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


class VolumeConvertError(Exception):
    """Raised when a volume cannot be converted to a renderable surface-mesh GLB."""


def _load_volume(src_path: str) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Return (3-D float array, (z,y,x) voxel spacing). Dispatch by extension.

    A directory is a stack of TIFF slices: every .tif/.tiff in it, in the order the names count.
    Whatever is not a readable 3-D volume raises VolumeConvertError.
    """
    p = Path(src_path)
    suffixes = "".join(p.suffixes).lower()
    if p.is_dir():
        import tifffile

        # Every slice, whatever the case of its extension and .tif and .tiff together, in the
        # order tifffile's own sequence reader takes them: by name, each run of digits read as a
        # number (s2 before s10). Sorted as text first, so that names which tie (s01, s1) keep
        # one order instead of whatever order the disk lists them in.
        # A sub-directory is never a slice, whatever its name. Anything else that is named like
        # one is read, a broken link included: leaving a slice out would stack the rest as if it
        # had never been taken.
        names = sorted(
            f.name
            for f in p.glob("*")
            if f.name.lower().endswith((".tif", ".tiff")) and not f.is_dir()
        )
        slices = [p / name for name in tifffile.natural_sorted(names)]
        if not slices:
            raise VolumeConvertError(f"{src_path}: no .tif/.tiff slices in directory")
        try:
            vol = np.stack([tifffile.imread(str(s)) for s in slices])
        except Exception as e:  # noqa: BLE001
            raise VolumeConvertError(f"{src_path}: unreadable TIFF slices: {e}") from e
        if vol.ndim != 3:
            raise VolumeConvertError(
                f"{src_path}: expected 2-D TIFF slices, got a stack of shape {vol.shape}"
            )
        return vol.astype(np.float32), (1.0, 1.0, 1.0)
    if suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):
        import nibabel as nib

        try:
            img = nib.load(src_path)
            # The voxel sizes are read here too: nibabel also opens .nii files that hold no voxel
            # grid (CIFTI-2), and their header has none to give.
            zooms = img.header.get_zooms()
            vol = np.asarray(img.get_fdata(), dtype=np.float32)
        except Exception as e:  # noqa: BLE001
            raise VolumeConvertError(f"{src_path}: unreadable NIfTI: {e}") from e
        if vol.ndim != 3:
            raise VolumeConvertError(
                f"{src_path}: expected a 3-D NIfTI volume, got shape {vol.shape}"
            )
        spacing = tuple(float(z) for z in zooms)  # one zoom per axis, so three
        # nibabel repairs a zero or negative voxel size as it loads the header, not a NaN or an
        # infinite one. Marching cubes would scale the surface by it, and the GLB's JSON would
        # carry NaN or Infinity, which is not JSON: no viewer could open it.
        if not all(np.isfinite(spacing)):
            raise VolumeConvertError(
                f"{src_path}: voxel sizes {spacing} in the NIfTI header are not finite"
            )
        return vol, spacing
    if suffixes.endswith(".tif") or suffixes.endswith(".tiff"):
        import tifffile

        try:
            # What tifffile.imread reads (the first series), with the axes tifffile gives it.
            with tifffile.TiffFile(src_path) as tif:
                axes = tif.series[0].axes
                vol = np.asarray(tif.asarray(), dtype=np.float32)
        except Exception as e:  # noqa: BLE001
            raise VolumeConvertError(f"{src_path}: unreadable TIFF: {e}") from e
        if vol.ndim != 3:
            raise VolumeConvertError(
                f"{src_path}: expected a 3-D TIFF stack, got shape {vol.shape}"
            )
        if axes.endswith("S"):
            # A 2-D colour image (rows, columns, RGB[A]) has three axes too, but its last one is
            # the colour of each pixel, not a column of voxels. The slice-directory reader
            # refuses colour slices the same way, by their shape.
            raise VolumeConvertError(
                f"{src_path}: expected a 3-D greyscale TIFF stack, "
                f"got a colour image of shape {vol.shape}"
            )
        return vol, (1.0, 1.0, 1.0)
    raise VolumeConvertError(
        f"{src_path}: unsupported volume format (need .nii/.nii.gz/.tif/.tiff)"
    )


def volume_to_glb(
    src_path: str,
    *,
    threshold: float | None = None,
    max_faces: int = 200_000,
    step_size: int = 1,
) -> bytes:
    """Load a 3-D volume and export a marching-cubes surface-mesh GLB.

    threshold: iso-level. None → Otsu (skimage.filters.threshold_otsu). For low-contrast MRI
    a caller-supplied absolute level is often better; the mesh is threshold-dependent and so is
    an approximate, honest surface, not a polished asset. Its triangles face out of the voxels
    above the level: counter-clockwise seen from the darker side, which is glTF's front face.
    max_faces: quadric-decimate above this budget so the GLB stays web-viable. At least 1.
    step_size: marching-cubes downsample stride (>1 for very large volumes).

    Raises VolumeConvertError on unsupported format, unreadable/flat volume, NaN voxels or voxel
    sizes, a 2-D colour TIFF, or empty surface.
    """
    from skimage import filters, measure

    if max_faces < 1:
        # A surface has at least one face, so none could meet this budget. Said here, before
        # any work: the decimator would hand back no faces for 0 and raise a ValueError of its
        # own below that.
        raise VolumeConvertError(f"{src_path}: max_faces={max_faces} leaves no surface")

    vol, spacing = _load_volume(src_path)
    # NaN compares false with everything, so it makes min() and max() NaN: no threshold could
    # pass the range check below, and Otsu's histogram has no range. Said here, for what it is.
    n_nan = int(np.count_nonzero(np.isnan(vol)))
    if n_nan:
        raise VolumeConvertError(
            f"{src_path}: {n_nan} of {vol.size} voxels are NaN, "
            "so no iso-level can be placed among them"
        )
    if vol.size == 0 or float(vol.min()) == float(vol.max()):
        raise VolumeConvertError(f"{src_path}: flat/empty volume, no surface to extract")

    if threshold is None:
        try:
            threshold = float(filters.threshold_otsu(vol))
        except ValueError as e:
            raise VolumeConvertError(f"{src_path}: cannot auto-threshold: {e}") from e
    if not (float(vol.min()) < threshold < float(vol.max())):
        raise VolumeConvertError(f"{src_path}: threshold {threshold} outside volume range")

    # Run marching cubes, then adaptively coarsen step_size if the face budget is exceeded.
    # fast_simplification (trimesh's simplify_quadric_decimation backend) hits a topological
    # floor on marching-cubes meshes and cannot reliably halve face counts; increasing step_size
    # at the source is the reliable path to the budget.
    _step = step_size
    while True:
        try:
            verts, faces, _normals, _vals = measure.marching_cubes(
                vol, level=threshold, spacing=spacing, step_size=_step
            )
        except (ValueError, RuntimeError) as e:
            if _step > step_size:
                # A coarser grid can step over the whole object (a thin sheet, a stack of
                # fewer slices than the stride). That is no verdict on the volume: the stride
                # before found its surface, so keep that one and let the decimator have it.
                break
            raise VolumeConvertError(f"{src_path}: marching cubes produced no surface: {e}") from e
        if len(faces) == 0:
            raise VolumeConvertError(f"{src_path}: empty surface at threshold {threshold}")
        if len(faces) <= max_faces or _step > 8:
            break
        _step += 1

    # skimage lists each triangle's corners clockwise as seen from the darker side (its
    # left-hand rule); glTF's front face is the counter-clockwise one. Reversed here, so the
    # surface faces out of the voxels above the threshold: a viewer culls back faces, and
    # would otherwise draw the scan inside out.
    mesh = trimesh.Trimesh(vertices=verts, faces=faces[:, ::-1], process=False)
    if len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
    if len(mesh.faces) == 0:
        # Only the decimator does this, on a budget so small that it collapses every face.
        # Checked on the mesh: exported, it is not empty bytes but a GLB with no mesh in it.
        raise VolumeConvertError(f"{src_path}: max_faces={max_faces} leaves no surface")
    if len(mesh.faces) > max_faces:
        print(
            f"WARNING: {src_path}: mesh exceeds face budget after decimation "
            f"({len(mesh.faces)} faces > {max_faces} limit); returning over-budget mesh",
            flush=True,
        )
    return mesh.export(file_type="glb")
