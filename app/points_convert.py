# app/points_convert.py
"""Convert a scan-dataset point cloud (.ply/.pcd/.xyz, or a mesh used as points) to a
glTF POINTS GLB for <model-viewer>.

The mirror of app/mesh_convert.py, which REJECTS point clouds. Here we embrace them:
the points ARE the data, so we render them faithfully (no surface reconstruction).
trimesh.PointCloud exports primitive mode 0 (POINTS), which model-viewer's three.js
core renders. trimesh + numpy are already dependencies.
"""

from __future__ import annotations

import logging

import numpy as np
import trimesh

log = logging.getLogger(__name__)

# Largest finite float32: a glTF POSITION is float32, so a coordinate past this is inf in the GLB.
_F32_MAX = float(np.finfo(np.float32).max)


class PointsConvertError(Exception):
    """Raised when an asset has no usable vertices to render as a point cloud."""


def _as_xyz(verts) -> np.ndarray:
    """`verts` as a float (N,3) array with N >= 1, or PointsConvertError naming the shape.
    Both entry points index columns 0..2 and reduce over rows, so a (N,1)/(N,2)/1-D or empty
    array has no point cloud in it; it used to surface as a bare numpy IndexError."""
    verts = np.asarray(verts, dtype=float)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise PointsConvertError(f"expected an (N,3) vertex array, got shape {verts.shape}")
    if len(verts) == 0:
        raise PointsConvertError("no vertices, nothing to render")
    return verts


def stand_up_z(verts: np.ndarray) -> np.ndarray:
    """Rotate a +Z-up cloud into the +Y-up convention <model-viewer> expects.

    (x, y, z) → (x, z, −y) (a −90° rotation about X, Z→Y), then recentre on the bbox
    centre so the plant stands up at the origin instead of lying on its side. The single
    source of the up-axis convention, shared by ingest, GT bake, and the reorient fix.
    """
    verts = _as_xyz(verts)
    verts = np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]])
    return verts - (verts.min(axis=0) + verts.max(axis=0)) / 2.0


def array_to_glb(
    verts: np.ndarray,
    colors: np.ndarray | None = None,
    *,
    max_points: int = 200_000,
    seed: int = 0,
    up_axis: str | None = None,
) -> bytes:
    """Export an (N,3) vertex array (+optional colours) as a glTF POINTS GLB.

    Shared core for points_to_glb / npy_to_glb / the reorient migration. up_axis="z"
    applies stand_up_z; None or "y" (glTF's own up-axis) keeps coordinates as-is; any other
    value raises PointsConvertError rather than being read as None. Clouds above max_points are
    randomly subsampled (fixed seed → reproducible); colours ride along the subsample.
    Points with no finite float32 position (NaN, inf, beyond float32's range) are dropped
    with their colours and logged; a cloud with none left raises PointsConvertError.
    """
    verts = _as_xyz(verts)
    # max_points sizes the subsample: 0 exported an empty cloud that trimesh cannot bound,
    # and a negative one reached numpy's choice(). A cloud needs at least one point.
    if isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)):
        raise PointsConvertError(f"max_points must be an int, got {max_points!r}")
    if max_points < 1:
        raise PointsConvertError(f"max_points must be >= 1, got {max_points}")
    # Only "z" turns the cloud; every other value used to keep it as-is, so "Z" or "x" left a
    # Z-up scan lying on its side with no error.
    if not (up_axis is None or (isinstance(up_axis, str) and up_axis in ("y", "z"))):
        raise PointsConvertError(f"up_axis must be None, 'y' or 'z', got {up_axis!r}")
    if colors is not None:
        colors = np.asarray(colors)
        if len(colors) != len(verts):
            colors = None

    # The GLB stores float32 positions and their bounds as JSON numbers. A point with no finite
    # float32 position (a scan's NaN dropout, inf, or a float64 past float32's range) made those
    # bounds a bare NaN/Infinity, which no browser parses, so it lost the whole cloud; under
    # up_axis="z" its NaN bound also turned one coordinate of every point to NaN. Such a point
    # is not part of the cloud: it is dropped with its colour and counted, and the rest written.
    keep = (np.abs(verts) <= _F32_MAX).all(axis=1)
    if not keep.all():
        if not keep.any():
            raise PointsConvertError("no point has a finite float32 position, nothing to render")
        log.warning(
            "dropped %d of %d points with no finite float32 position", (~keep).sum(), len(keep)
        )
        verts = verts[keep]
        if colors is not None:
            colors = colors[keep]

    if up_axis == "z":
        verts = stand_up_z(verts)

    if len(verts) > max_points:
        idx = np.random.RandomState(seed).choice(len(verts), size=max_points, replace=False)
        verts = verts[idx]
        if colors is not None:
            colors = colors[idx]

    cloud = trimesh.PointCloud(verts, colors=colors)
    glb = cloud.export(file_type="glb")
    if not glb:
        raise PointsConvertError("empty GLB export")
    return glb


def points_to_glb(
    src_path: str, *, max_points: int = 200_000, seed: int = 0, up_axis: str | None = None
) -> bytes:
    """Load a point-cloud asset and export a glTF POINTS GLB.

    Raises PointsConvertError if the asset has no vertices. A mesh source is accepted —
    its vertices become the point set (still faithful to the scan). Clouds larger than
    max_points are randomly subsampled (fixed seed → reproducible) so the GLB stays
    web-renderable; vertex colours, when present, are preserved through the subsample, and a
    source with none gives points with none.

    up_axis: source up-axis. Default None keeps coordinates as-is. "z" handles +Z-up scans
    (e.g. Crops3D field LiDAR) by rotating −90° about X (Z→Y) and recentring, so the plant
    stands up in the +Y-up <model-viewer> instead of lying on its side.
    """
    loaded = trimesh.load(src_path)  # NOT force="mesh" — keep the cloud
    verts = getattr(loaded, "vertices", None)
    if verts is None or len(verts) == 0:
        raise PointsConvertError(f"{src_path}: no vertices, nothing to render")
    verts = np.asarray(verts, dtype=float)

    colors = None
    if getattr(loaded, "colors", None) is not None and len(loaded.colors) == len(verts):
        colors = np.asarray(loaded.colors)
    else:
        # A mesh's colours. ColorVisuals answers vertex_colors with trimesh's default grey for
        # every vertex when the file has none, so it is read only when colours are defined.
        visual = getattr(loaded, "visual", None)
        if isinstance(visual, trimesh.visual.ColorVisuals) and visual.defined:
            colors = np.asarray(visual.vertex_colors)

    return array_to_glb(verts, colors, max_points=max_points, seed=seed, up_axis=up_axis)


def npy_to_glb(
    src_path: str, *, max_points: int = 200_000, seed: int = 0, up_axis: str | None = None
) -> bytes:
    """Load an (N,3) .npy point cloud (e.g. a scorer GT scan) and export a POINTS GLB.

    GT bundle clouds are plain coordinate arrays with no colour; up_axis="z" stands them
    upright (all bio3d GT bundles are +Z-up). Raises PointsConvertError on a non-(N,3) array.
    """
    # The shape is checked before anything casts to float (array_to_glb does): an (N,) array
    # of x/y/z records cannot be cast, so casting first raised numpy's TypeError instead.
    arr = np.asarray(np.load(src_path))
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise PointsConvertError(f"{src_path}: expected (N,3) array, got shape {arr.shape}")
    return array_to_glb(arr, None, max_points=max_points, seed=seed, up_axis=up_axis)
