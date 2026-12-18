"""Hypothesis properties for ``app.mesh_subject``'s documented invariants.

The module docstring and the two strip entry points promise:

* ``scenery_plane_names`` returns distinct names of the scene's own geometry,
  in scene order, each a scenery-named triangle mesh of at most ``_FACE_CAP``
  faces, at most ``_MAX_CANDIDATE_PLANES`` of them, and never everything a
  node places (it does not empty the scene). It never raises, whatever
  geometry types (mesh, lines, points, empty) a GLB loads as.
* The verdict is judged in world space by ratios and fractions, so it does not
  change when the whole scene is scaled by a power of two or moved by whole
  units (both exact in floating point on integer coordinates).
* ``_is_flat_horizontal`` treats the two horizontal axes alike and does not
  depend on scale; ``_world_bounds_by_geom`` contains every placed vertex.
* ``strip_named_geometry_from_glb`` strips exactly the requested names that are
  present, once each, in the caller's order; a dry run or a skip leaves the
  file's bytes alone, and an applied strip leaves exactly the rest on disk.

Derandomized and bounded like ``tests/test_property_fuzz.py``: the same run
every time, no example database, a few seconds. trimesh only; no Blender, no
subprocess, no network.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import trimesh
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import mesh_subject

_SETTINGS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=150,
    suppress_health_check=[HealthCheck.too_slow],
)
_IO_SETTINGS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=40,
    suppress_health_check=[HealthCheck.too_slow],
)

_SCENERY = ["Plane", "plane", "Ground", "SOIL", "Floor.001", "Terrain.2", "Backdrop", "Dirt"]
_ANATOMY = ["Body", "Cap", "Wing_Fore_L", "Stem", "Plane_1", "Petal.003", "Planet", "Soil\n"]

_names = st.one_of(st.sampled_from(_SCENERY), st.sampled_from(_ANATOMY), st.text(max_size=8))
_coord = st.integers(min_value=-6, max_value=6)


@st.composite
def _box_bounds(draw):
    lo = [draw(_coord) for _ in range(3)]
    hi = [lo[i] + draw(st.integers(min_value=0, max_value=8)) for i in range(3)]
    return np.array(lo, dtype=float), np.array(hi, dtype=float)


def _quad_mesh(lo, hi) -> trimesh.Trimesh:
    (x0, y, z0), (x1, _, z1) = lo, hi
    return trimesh.Trimesh(
        vertices=[[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]],
        faces=[[0, 1, 2], [0, 2, 3]],
        process=False,
    )


def _box_mesh(lo, hi) -> trimesh.Trimesh:
    v = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    return trimesh.Trimesh(vertices=v, faces=trimesh.creation.box().faces, process=False)


@st.composite
def _geometry(draw):
    kind = draw(st.sampled_from(["quad", "box", "box", "path", "points", "empty"]))
    lo, hi = draw(_box_bounds())
    if kind == "quad":
        return _quad_mesh(lo, hi)
    if kind == "box":
        return _box_mesh(lo, hi)
    if kind == "path":
        return trimesh.load_path(np.array([[lo, hi]]))
    if kind == "points":
        return trimesh.PointCloud([lo, hi])
    return trimesh.Trimesh()


_TURNS = [
    np.eye(4),
    trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]),
    trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1]),
]


@st.composite
def _scenes(draw):
    """A scene of 1-5 geometries of mixed types, mostly placed, sometimes turned."""
    parts = draw(
        st.lists(
            st.tuples(_names, _geometry(), st.sampled_from(range(len(_TURNS))), st.booleans()),
            min_size=1,
            max_size=5,
            unique_by=lambda p: p[0],
        )
    )
    s = trimesh.Scene()
    for name, geom, turn, placed in parts:
        if placed:
            s.add_geometry(geom, geom_name=name, node_name=f"n:{name}", transform=_TURNS[turn])
        else:
            s.geometry[name] = geom
    return s


@st.composite
def _floored_scenes(draw):
    """``_scenes`` with 1-3 wide flat quads under it, scenery-named or not, most
    of them flat in world space, so the classifier's yes-branch is reached."""
    s = draw(_scenes())
    floors = draw(
        st.lists(
            st.tuples(
                st.sampled_from(_SCENERY + ["Wing_Fore_L"]),
                st.integers(min_value=6, max_value=12),
                st.integers(min_value=-9, max_value=-7),
                st.sampled_from([0, 0, 0, 1]),
            ),
            min_size=1,
            max_size=3,
            unique_by=lambda f: f[0],
        )
    )
    for name, half, y, turn in floors:
        if name in s.geometry:
            continue
        quad = _quad_mesh(np.array([-half, y, -half], float), np.array([half, y, half], float))
        s.add_geometry(quad, geom_name=name, node_name=f"n:{name}", transform=_TURNS[turn])
    return s


_any_scene = st.one_of(_scenes(), _floored_scenes())


def _placed(scene) -> set:
    return {scene.graph[n][1] for n in scene.graph.nodes_geometry}


@_SETTINGS
@given(scene=_any_scene)
def test_scenery_plane_names_keeps_its_documented_shape(scene):
    names = mesh_subject.scenery_plane_names(scene)

    order = list(scene.geometry)
    assert len(names) == len(set(names)) <= mesh_subject._MAX_CANDIDATE_PLANES
    assert names == [n for n in order if n in names]  # scene order
    for n in names:
        geom = scene.geometry[n]
        assert isinstance(geom, trimesh.Trimesh)
        assert mesh_subject._SCENERY_NAME.fullmatch(n)
        assert n.isascii() and "\n" not in n
        assert 0 < len(geom.faces) <= mesh_subject._FACE_CAP
    if names:
        # Never empty the scene: a placed geometry with extent survives.
        world = mesh_subject._world_bounds_by_geom(scene)
        assert set(names) <= _placed(scene)
        assert set(world) - set(names)


def _scaled_and_moved(scene, factor: float, offset) -> trimesh.Scene:
    """The same scene, every geometry scaled by ``factor`` and every placement
    moved by ``offset``, in the same geometry order (each of ``_scenes``'s
    geometries sits on at most one node)."""
    out = trimesh.Scene()
    move = trimesh.transformations.translation_matrix(offset)
    node_of = {scene.graph[n][1]: n for n in scene.graph.nodes_geometry}
    for gname, geom in scene.geometry.items():
        geom = geom.copy()
        if len(getattr(geom, "vertices", [])):
            geom.apply_scale(factor)
        if gname in node_of:
            transform, _ = scene.graph[node_of[gname]]
            out.add_geometry(
                geom, geom_name=gname, node_name=node_of[gname], transform=move @ transform
            )
        else:
            out.geometry[gname] = geom
    return out


@_SETTINGS
@given(
    scene=_any_scene,
    power=st.integers(min_value=-3, max_value=3),
    offset=st.tuples(_coord, _coord, _coord),
)
def test_scenery_plane_names_does_not_depend_on_scale_or_position(scene, power, offset):
    moved = _scaled_and_moved(scene, 2.0**power, [float(c) for c in offset])
    assert list(moved.geometry) == list(scene.geometry)
    assert mesh_subject.scenery_plane_names(moved) == mesh_subject.scenery_plane_names(scene)


@_SETTINGS
@given(bounds=_box_bounds(), power=st.integers(min_value=-3, max_value=3))
def test_is_flat_horizontal_is_symmetric_in_x_and_z_and_scale_free(bounds, power):
    lo, hi = bounds
    flat = mesh_subject._is_flat_horizontal(bounds)
    swap = [2, 1, 0]
    assert mesh_subject._is_flat_horizontal((lo[swap], hi[swap])) is flat
    k = 2.0**power
    assert mesh_subject._is_flat_horizontal((lo * k, hi * k)) is flat
    fp = mesh_subject._footprint(bounds)
    assert fp >= 0.0
    assert mesh_subject._footprint((lo * k, hi * k)) == fp * k * k
    if flat:
        assert fp > 0.0


@_SETTINGS
@given(scene=_any_scene)
def test_world_bounds_contain_every_placed_vertex(scene):
    world = mesh_subject._world_bounds_by_geom(scene)
    seen = set()
    for node in scene.graph.nodes_geometry:
        transform, gname = scene.graph[node]
        geom = scene.geometry[gname]
        pts = np.asarray(geom.vertices, dtype=float).reshape(-1, 3)
        if len(pts) == 0:
            continue
        seen.add(gname)
        lo, hi = world[gname]
        placed = trimesh.transformations.transform_points(pts, transform)
        assert (placed >= lo - 1e-9).all() and (placed <= hi + 1e-9).all()
    assert set(world) == seen


@_IO_SETTINGS
@given(
    scene=_any_scene.filter(
        lambda s: any(len(getattr(g, "vertices", [])) for g in s.geometry.values())
    ),
    pick=st.lists(st.integers(min_value=0, max_value=7), max_size=6),
    extra=st.lists(st.sampled_from(["Ghost", "Plane.999"]), max_size=2),
    apply=st.booleans(),
)
def test_strip_named_strips_exactly_the_present_names_once(scene, pick, extra, apply):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "spec.glb"
        scene.export(str(path))
        before = path.read_bytes()
        on_disk = trimesh.load(str(path), force="scene")
        present = list(on_disk.geometry)
        if not present:
            return
        names = [present[i % len(present)] for i in pick] + extra

        res = mesh_subject.strip_named_geometry_from_glb(path, names, apply=apply)

        want = [n for n in dict.fromkeys(names) if n in present]
        assert res["file"] == "spec.glb"
        if not want:
            assert res == {"file": "spec.glb", "action": "skip_absent"}
        elif res["action"] == "skip_would_empty":
            assert res["stripped"] == want
            assert not set(mesh_subject._world_bounds_by_geom(on_disk)) - set(want)
        else:
            rest = [n for n in present if n not in want]
            assert res == {
                "file": "spec.glb",
                "action": "stripped" if apply else "would_strip",
                "stripped": want,
                "kept": len(rest),
            }
            if apply:
                after = trimesh.load(str(path), file_type="glb", force="scene")
                assert set(after.geometry) == set(rest)
                assert sorted(p.name for p in Path(td).iterdir()) == ["spec.glb"]
                return
        assert path.read_bytes() == before
