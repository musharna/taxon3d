"""Procedural GLB asset generation for demo/seed data.

Builds simple, visibly-distinct biological-ish meshes with trimesh and exports
them to GLB so the arena viewer has real 3D content out of the box. Geometry is
varied deterministically by a seed so different generators produce different
shapes for the same task.

This is demo scaffolding — real deployments upload generator outputs via /admin.
"""

from __future__ import annotations

import contextlib
import operator
import os
import secrets
from pathlib import Path

import numpy as np
import trimesh


def _color(rgb: tuple[int, int, int]) -> list[int]:
    return [rgb[0], rgb[1], rgb[2], 255]


def _jitter(mesh: trimesh.Trimesh, scale: float, rng: np.random.Generator) -> None:
    """Displace vertices by small random noise — makes 'organic' variation."""
    mesh.vertices += rng.normal(0.0, scale, size=mesh.vertices.shape)


def _write_glb(scene: trimesh.Scene, out_path: Path) -> None:
    """Write ``scene`` to ``out_path`` as GLB, all at once or not at all.

    The bytes go to a temporary file beside ``out_path`` that replaces it only once complete,
    so a write that fails part-way (a full disk, a file-size quota) leaves the previous asset
    in place and no temporary file behind, and a reader never sees a half-written GLB.
    """
    data = scene.export(file_type="glb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # A plain exclusive open, not mkstemp: the file gets the umask's mode, as before, where
    # mkstemp would make every published asset 0600. The name is short and fixed-length so
    # any out_path name the filesystem accepts still has room for its temporary file.
    tmp = out_path.parent / f".assets_gen.{secrets.token_hex(8)}.tmp"
    f = open(tmp, "xb")  # opened before the try: a name collision must not unlink another's file
    try:
        with f:
            f.write(data)
        os.replace(tmp, out_path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def build_asset(shape: str, seed: int, out_path: Path) -> dict:
    """Build a GLB for the given biological shape and seed. Returns provenance meta.

    ``seed`` must be a non-negative integer (``TypeError`` / ``ValueError`` otherwise); it is
    checked before anything is written, and the same ``(shape, seed)`` always writes the same
    bytes. An unrecognised ``shape`` builds the generic blob.
    """
    # Checked first: np.random.default_rng would read None as "seed from OS entropy" and a
    # list as a seed sequence, writing a GLB before the int() in the meta below could refuse it.
    seed = int(operator.index(seed))
    rng = np.random.default_rng(seed)
    scene = trimesh.Scene()

    if shape == "cell":
        body = trimesh.creation.icosphere(subdivisions=rng.integers(2, 4), radius=1.0)
        _jitter(body, 0.03, rng)
        body.visual.vertex_colors = _color((120, 200, 140))
        scene.add_geometry(body, node_name="membrane")
        # nucleus
        nucleus = trimesh.creation.icosphere(subdivisions=2, radius=0.4)
        nucleus.apply_translation([0.2, 0.1, 0.0])
        nucleus.visual.vertex_colors = _color((90, 110, 200))
        scene.add_geometry(nucleus, node_name="nucleus")

    elif shape == "flower":
        # central receptacle
        center = trimesh.creation.icosphere(subdivisions=2, radius=0.35)
        center.visual.vertex_colors = _color((230, 200, 70))
        scene.add_geometry(center, node_name="center")
        n_petals = int(rng.integers(5, 9))
        hue = rng.choice([(220, 90, 120), (200, 120, 220), (240, 150, 80)])
        for i in range(n_petals):
            ang = 2 * np.pi * i / n_petals
            petal = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
            petal.apply_scale([0.55, 0.22, 0.9])
            _jitter(petal, 0.02, rng)
            petal.apply_translation([0.7 * np.cos(ang), 0.0, 0.7 * np.sin(ang)])
            petal.visual.vertex_colors = _color(tuple(int(x) for x in hue))
            scene.add_geometry(petal, node_name=f"petal_{i}")

    elif shape == "root":
        # a stem with branching roots (cylinders)
        for i in range(int(rng.integers(4, 8))):
            length = float(rng.uniform(0.8, 1.6))
            seg = trimesh.creation.cylinder(
                radius=rng.uniform(0.04, 0.1), height=length, sections=8
            )
            seg.visual.vertex_colors = _color((180, 150, 110))
            ang = rng.uniform(0, 2 * np.pi)
            tilt = rng.uniform(-0.6, 0.6)
            T = trimesh.transformations.rotation_matrix(tilt, [np.cos(ang), 0, np.sin(ang)])
            seg.apply_transform(T)
            seg.apply_translation([rng.uniform(-0.3, 0.3), -length / 2, rng.uniform(-0.3, 0.3)])
            scene.add_geometry(seg, node_name=f"root_{i}")

    elif shape == "protein":
        # a backbone path of spheres (residues) joined by bonds
        n = int(rng.integers(8, 16))
        pts = np.cumsum(rng.normal(0, 0.4, size=(n, 3)), axis=0)
        for i, p in enumerate(pts):
            res = trimesh.creation.icosphere(subdivisions=1, radius=0.18)
            res.apply_translation(p)
            res.visual.vertex_colors = _color((200, 80, 80) if i % 2 else (80, 160, 200))
            scene.add_geometry(res, node_name=f"res_{i}")

    elif shape == "molecule":
        # a few atoms with bonds
        n = int(rng.integers(3, 6))
        centers = rng.uniform(-0.8, 0.8, size=(n, 3))
        for i, c in enumerate(centers):
            atom = trimesh.creation.icosphere(subdivisions=2, radius=rng.uniform(0.2, 0.35))
            atom.apply_translation(c)
            atom.visual.vertex_colors = _color((220, 220, 230) if i == 0 else (200, 100, 60))
            scene.add_geometry(atom, node_name=f"atom_{i}")

    else:  # generic blob fallback
        body = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        _jitter(body, 0.08, rng)
        body.visual.vertex_colors = _color((160, 160, 180))
        scene.add_geometry(body, node_name="blob")

    _write_glb(scene, out_path)
    vtx = int(sum(len(g.vertices) for g in scene.geometry.values()))
    return {"shape": shape, "seed": seed, "vertices": vtx, "generated": True}


def build_degenerate(out_path: Path) -> dict:
    """A deliberately bad asset (a single tiny triangle) for gold attention checks.

    Valid GLB (passes ingestion) but obviously worse than any real output to a
    human — the 'wrong' answer in a calibration pair.
    """
    verts = np.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0], [0.0, 0.08, 0.0]])
    faces = np.array([[0, 1, 2]])
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.visual.vertex_colors = _color((110, 110, 110))
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="degenerate")
    _write_glb(scene, out_path)
    return {"degenerate": True, "vertices": 3, "generated": True}
