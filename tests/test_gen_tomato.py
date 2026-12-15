"""blender/gen_tomato.py, run against an in-memory stand-in for bpy/bmesh/mathutils.

The generator is a Blender script: it runs top to bottom on import and needs `bpy`, which CI does
not have. Each test installs the fakes below into `sys.modules` and runs the script with
`runpy.run_path`, so the real module code executes and every bpy call it makes is recorded.

The fakes follow Blender 5.3's behaviour where the script depends on it: `join` refuses an active
object that is not selected, `modifier_apply` refuses an unknown modifier, a `primitive_*_add`
deselects everything and selects/activates the new object, and the glTF exporter rewrites the
output extension the way `io_scene_gltf2.ensure_filepath_matches_export_format` does.
"""

from __future__ import annotations

import math
import os
import runpy
import sys
import types
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

SCRIPT = Path(__file__).resolve().parent.parent / "blender" / "gen_tomato.py"


# --------------------------------------------------------------------------- fakes


class _World:
    def __init__(self):
        self.objects = []  # objects currently in the scene
        self.created = []  # every object ever created, in order
        self.active = None
        self.log = []  # (op, payload) in call order
        self.transforms = []  # every location/rotation assignment, in order
        self.exports = []
        self.bmeshes = []


class _Socket:
    def __init__(self):
        self.default_value = None


class _Node:
    def __init__(self):
        self.inputs = {"Base Color": _Socket(), "Roughness": _Socket()}


class _Nodes:
    def __init__(self):
        self._bsdf = _Node()

    def get(self, name):
        return self._bsdf if name == "Principled BSDF" else None


class _Material:
    def __init__(self, name):
        self.name = name
        self.use_nodes = False
        self.node_tree = types.SimpleNamespace(nodes=_Nodes())


class _Poly:
    def __init__(self, verts):
        self.vertices = tuple(verts)
        self.use_smooth = False


class _Mesh:
    def __init__(self, name):
        self.name = name
        self.vertices = []
        self.polygons = []
        self.materials = []
        self.updated = False

    def from_pydata(self, verts, edges, faces):
        self.vertices = [tuple(v) for v in verts]
        self.polygons = [_Poly(f) for f in faces]

    def update(self):
        self.updated = True


class _Modifier:
    def __init__(self, name, kind):
        self.name = name
        self.type = kind
        self.thickness = None
        self.offset = None


class _Modifiers(list):
    def new(self, name, kind):
        m = _Modifier(name, kind)
        self.append(m)
        return m


class _Object:
    def __init__(self, world, name, data):
        self.__dict__["_world"] = world
        self.__dict__["selected"] = False
        self.__dict__["location"] = (0.0, 0.0, 0.0)
        self.__dict__["rotation_euler"] = (0.0, 0.0, 0.0)
        self.name = name
        self.data = data
        self.modifiers = _Modifiers()
        self.applied = []  # thickness of each applied solidify
        self.joined = None  # names of the objects joined into this one, if any
        world.created.append(self)

    def __setattr__(self, key, value):
        if key in ("location", "rotation_euler"):
            self._world.transforms.append((self.name, key, tuple(value)))
        self.__dict__[key] = value

    @property
    def parts(self):
        return self.joined or [self.name]

    def select_set(self, state):
        self.__dict__["selected"] = bool(state)


class _ActiveSlot:
    def __init__(self, world):
        self._world = world

    @property
    def active(self):
        return self._world.active

    @active.setter
    def active(self, ob):
        self._world.active = ob


class _BMesh:
    def __init__(self):
        self.verts = []
        self.freed = False

    def to_mesh(self, me):
        me.vertices = [tuple(v) for v in self.verts]

    def free(self):
        self.freed = True


def _exported_path(filepath):
    """io_scene_gltf2 (Blender 5.3) `ensure_filepath_matches_export_format(path, "GLB")`."""
    filename = os.path.basename(filepath)
    if not filename:
        return filepath
    stem, ext = os.path.splitext(filename)
    if stem.startswith(".") and not ext:
        stem, ext = "", stem
    if ext.lower() not in (".glb", ".gltf"):
        return filepath + ".glb"
    if ext.lower() != ".glb":
        return filepath[: -len(ext)] + ".glb"
    return filepath


def _fake_modules(world):
    def link(ob):
        world.objects.append(ob)

    def _add_primitive(name, n_verts, location):
        for o in world.objects:
            o.select_set(False)
        me = _Mesh(name)
        me.vertices = [(0.0, 0.0, 0.0)] * n_verts
        me.polygons = [_Poly((0, 0, 0))] * max(1, n_verts // 2)
        ob = _Object(world, name, me)
        ob.location = location
        world.objects.append(ob)
        ob.select_set(True)
        world.active = ob
        return {"FINISHED"}

    def ico_sphere_add(subdivisions, radius, location):
        world.log.append(("ico_sphere", {"radius": radius, "location": tuple(location)}))
        return _add_primitive("Icosphere", 10 * 4**subdivisions + 2, location)

    def cone_add(vertices, radius1, radius2, depth, location):
        world.log.append(("cone", {"radius1": radius1, "depth": depth, "location": location}))
        return _add_primitive("Cone", vertices + 1, location)

    def modifier_apply(modifier):
        ob = world.active
        mods = [m for m in ob.modifiers if m.name == modifier]
        if not mods:
            raise RuntimeError(f"Error: Modifier '{modifier}' not found")
        ob.applied.append(mods[0].thickness)
        ob.modifiers.remove(mods[0])
        world.log.append(("modifier_apply", ob.name))
        return {"FINISHED"}

    def select_all(action):
        assert action == "DESELECT"
        for o in world.objects:
            o.select_set(False)
        return {"FINISHED"}

    def transform_apply(location, rotation, scale):
        sel = [o for o in world.objects if o.selected]
        world.log.append(("transform_apply", [o.name for o in sel]))
        for o in sel:
            o.__dict__["location"] = (0.0, 0.0, 0.0)
            o.__dict__["rotation_euler"] = (0.0, 0.0, 0.0)
        return {"FINISHED"}

    def join():
        act = world.active
        if act is None or not act.selected:
            raise RuntimeError("Active object is not a selected mesh")
        others = [o for o in world.objects if o.selected and o is not act]
        for o in others:
            act.data.vertices = act.data.vertices + o.data.vertices
            act.data.materials = act.data.materials + o.data.materials
            act.joined = act.parts + o.parts
            world.objects.remove(o)
        world.log.append(("join", act.name, len(others) + 1))
        return {"FINISHED"}

    def gltf(filepath, export_format, use_selection, export_yup):
        world.exports.append(
            {
                "filepath": filepath,
                "written": _exported_path(filepath),
                "export_format": export_format,
                "use_selection": use_selection,
                "export_yup": export_yup,
                "objects": [o.name for o in world.objects],
            }
        )
        return {"FINISHED"}

    def read_factory_settings(use_empty):
        world.log.append(("read_factory_settings", use_empty))
        return {"FINISHED"}

    bpy = types.ModuleType("bpy")
    bpy.data = types.SimpleNamespace(
        materials=types.SimpleNamespace(new=_Material),
        meshes=types.SimpleNamespace(new=_Mesh),
        objects=types.SimpleNamespace(new=lambda name, me: _Object(world, name, me)),
    )
    bpy.context = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=link)),
        view_layer=types.SimpleNamespace(objects=_ActiveSlot(world)),
    )
    bpy.ops = types.SimpleNamespace(
        wm=types.SimpleNamespace(read_factory_settings=read_factory_settings),
        object=types.SimpleNamespace(
            modifier_apply=modifier_apply,
            select_all=select_all,
            transform_apply=transform_apply,
            join=join,
        ),
        mesh=types.SimpleNamespace(
            primitive_ico_sphere_add=ico_sphere_add, primitive_cone_add=cone_add
        ),
        export_scene=types.SimpleNamespace(gltf=gltf),
    )

    def create_cone(bm, cap_ends, segments, radius1, radius2, depth):
        assert cap_ends is True
        for r, z in ((radius1, -depth / 2), (radius2, depth / 2)):
            for k in range(segments):
                a = 2 * math.pi * k / segments
                bm.verts.append((r * math.cos(a), r * math.sin(a), z))

    def translate(bm, verts, vec):
        bm.verts[:] = [(x + vec[0], y + vec[1], z + vec[2]) for x, y, z in verts]

    def new_bm():
        bm = _BMesh()
        world.bmeshes.append(bm)
        return bm

    bmesh = types.ModuleType("bmesh")
    bmesh.new = new_bm
    bmesh.ops = types.SimpleNamespace(create_cone=create_cone, translate=translate)

    mathutils = types.ModuleType("mathutils")
    mathutils.Euler = tuple
    return {"bpy": bpy, "bmesh": bmesh, "mathutils": mathutils}


def _run(args, world=None):
    """Run the script with `blender -b -P gen_tomato.py -- *args`; return (globals, world)."""
    world = world if world is not None else _World()
    saved_mods = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils")}
    saved_argv = sys.argv
    sys.modules.update(_fake_modules(world))
    sys.argv = ["blender", "-b", "-P", str(SCRIPT), *args]
    try:
        ns = runpy.run_path(str(SCRIPT), run_name="gen_tomato")
    finally:
        sys.argv = saved_argv
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return ns, world


def _fingerprint(world):
    """Everything seed-dependent the script hands Blender: transforms and authored vertices."""
    verts = [(o.name, tuple(o.data.vertices)) for o in world.created if o.data.vertices]
    return tuple(world.transforms), tuple(verts)


# --------------------------------------------------------------------------- argv / output


def test_default_run_exports_one_glb_of_the_whole_plant(capsys):
    ns, world = _run(["--", "plant.glb", "4"])
    assert ns["OUT"] == "plant.glb" and ns["SEED"] == 4
    assert world.log[0] == ("read_factory_settings", True)
    [exp] = world.exports
    assert exp == {
        "filepath": "plant.glb",
        "written": "plant.glb",
        "export_format": "GLB",
        "use_selection": False,
        "export_yup": True,
        "objects": ["tomato"],
    }
    plant = ns["plant"]
    assert plant.name == "tomato" and world.objects == [plant]
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert out == f"EXPORTED plant.glb verts {len(plant.data.vertices)}"


@pytest.mark.parametrize(
    "args, out, seed",
    [
        ([], "/tmp/tomato.glb", 0),  # nosec B108 - asserting the script's documented default
        (["--"], "/tmp/tomato.glb", 0),  # nosec B108 - asserting the script's documented default
        (["--", "a.glb"], "a.glb", 0),
        (["--", "a.glb", "17"], "a.glb", 17),
        (["--", "a.glb", "+5"], "a.glb", 5),
        (["--", "a.glb", "1_000"], "a.glb", 1000),
        (["--", "a.glb", "\uff17"], "a.glb", 7),  # fullwidth digit: int() reads it as 7
        (["--", "dir/plänt.glb", "2", "extra"], "dir/plänt.glb", 2),
        (["-x", "--", "a.glb", "3"], "a.glb", 3),
    ],
)
def test_argv_after_the_double_dash_picks_out_and_seed(args, out, seed):
    ns, world = _run(args)
    assert (ns["OUT"], ns["SEED"]) == (out, seed)
    assert world.exports[0]["filepath"] == out


@pytest.mark.parametrize("bad", ["1.5", "abc", "", "0x10"])
def test_a_non_integer_seed_fails_before_blender_is_touched(bad):
    world = _World()
    with pytest.raises(ValueError, match="invalid literal for int"):
        _run(["--", "a.glb", bad], world)
    assert world.log == [] and world.exports == []


@pytest.mark.parametrize(
    "given_path, written",
    [
        ("plant", "plant.glb"),
        ("plant.gltf", "plant.glb"),
        ("plant.GLTF", "plant.glb"),
        ("plant.obj", "plant.obj.glb"),
        ("out/plänt", "out/plänt.glb"),
        ("out/.gltf", "out/.glb"),
        ("..", "...glb"),
        ("..glb", "..glb.glb"),  # splitext sees no extension in a dot-leading name
    ],
)
def test_exported_line_names_the_file_glb_export_really_writes(capsys, given_path, written):
    # Blender's glTF exporter rewrites the extension of `filepath` (`plant` -> `plant.glb`,
    # `plant.gltf` -> `plant.glb`). The script printed the path it was given, so `EXPORTED plant`
    # named a file that did not exist. Checked against bpy 5.3.1: `-- out/noext 1` wrote
    # `out/noext.glb` and printed `EXPORTED out/noext`.
    ns, world = _run(["--", given_path, "1"])
    [exp] = world.exports
    assert exp["written"] == written
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith(f"EXPORTED {written} verts ")
    # the exporter is still handed the path as given, so where the file lands is unchanged
    assert exp["filepath"] == ns["OUT"] == given_path


@pytest.mark.parametrize(
    "given_path", ["plant.glb", "plant.GLB", "a/b/c.glb", "x.gltf.glb", "out/", "/tmp/tomato.glb"]
)
def test_a_glb_path_is_exported_and_reported_unchanged(capsys, given_path):
    # Positive control for the extension fix: a path that already ends in .glb is untouched.
    ns, world = _run(["--", given_path, "1"])
    assert world.exports[0]["filepath"] == world.exports[0]["written"] == given_path
    assert ns["OUT"] == given_path
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith(f"EXPORTED {given_path} ")


_path_part = st.text(st.sampled_from("ab.é/_-GLTglt"), max_size=12)


@settings(max_examples=300, deadline=None, derandomize=True)
@given(
    path=st.one_of(
        _path_part,
        st.builds(
            "{}{}".format,
            _path_part,
            st.sampled_from(
                [".glb", ".GLB", ".gltf", ".glTF", ".obj", ".", "", ".gltf.glb", ".glb.gltf"]
            ),
        ),
    )
)
def test_glb_path_is_the_path_the_exporter_writes(built, path):
    ns, _ = built
    out = ns["_glb_path"](path)
    assert out == _exported_path(path)
    if os.path.basename(path):
        assert out.lower().endswith(".glb")
    else:
        assert out == path


@settings(max_examples=30, deadline=None, derandomize=True)
@given(path=_path_part.filter(bool))
def test_every_run_reports_the_file_it_wrote(path):
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _, world = _run(["--", path, "2"])
    [exp] = world.exports
    assert exp["filepath"] == path
    assert buf.getvalue().splitlines()[-1].startswith(f"EXPORTED {exp['written']} verts ")


# --------------------------------------------------------------------------- seeds


def _first_draws(seed_value):
    import random

    rng = random.Random(seed_value)
    nodes = rng.choice((8, 9, 10))
    return nodes, 137.5 + rng.uniform(-4, 4)


@pytest.mark.parametrize("seed", [1, 3, 42, 2**40])
def test_a_negative_seed_builds_a_different_plant_from_its_positive(seed):
    # random.seed(n) seeds from abs(n), so `-- out.glb -3` exported a GLB byte-identical to
    # `-- out.glb 3` (sha256 e329c36c... for both under bpy 5.3.1) -- the duplicate the
    # "distinct seeds yield distinct meshes" comment says the seed exists to prevent.
    _, pos = _run(["--", "a.glb", str(seed)])
    _, neg = _run(["--", "a.glb", str(-seed)])
    assert _fingerprint(pos) != _fingerprint(neg)


@pytest.mark.parametrize("seed", [0, 1, 3, 9, 2**40])
def test_a_non_negative_seed_still_seeds_random_with_the_integer_itself(seed):
    # Positive control: the plants already generated for seeds 0..n-1 must not change.
    ns, _ = _run(["--", "a.glb", str(seed)])
    nodes, phyllo_step = _first_draws(seed)
    assert ns["nodes"] == nodes
    assert ns["phyllo_step"] == phyllo_step


def test_minus_zero_is_seed_zero():
    _, a = _run(["--", "a.glb", "0"])
    _, b = _run(["--", "a.glb", "-0"])
    assert _fingerprint(a) == _fingerprint(b)


# --------------------------------------------------------------------------- building blocks


def test_new_mat_sets_base_colour_with_opaque_alpha_and_roughness():
    ns, _ = _run(["--", "a.glb"])
    m = ns["new_mat"]("m", (0.1, 0.2, 0.3), 0.7)
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    assert m.use_nodes is True
    assert bsdf.inputs["Base Color"].default_value == (0.1, 0.2, 0.3, 1.0)
    assert bsdf.inputs["Roughness"].default_value == 0.7
    assert ns["new_mat"]("d", (0, 0, 0)).node_tree.nodes.get("Principled BSDF").inputs[
        "Roughness"
    ].default_value == pytest.approx(0.55)


_SLOW = settings(
    max_examples=40,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

_pos = st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False)


@pytest.fixture(scope="module")
def built():
    """One run of the script, for calling its helper functions directly."""
    ns, world = _run(["--", "a.glb", "0"])
    return ns, world


@_SLOW
@given(length=_pos, width=_pos)
def test_leaflet_mesh_is_a_closed_symmetric_fan_inside_its_bounds(built, length, width):
    ns, world = built
    before = len(world.objects)
    ob = ns["_leaflet_mesh"](length, width, "lf")
    me = ob.data
    n = 12
    assert len(me.vertices) == 1 + 2 * n
    assert len(me.polygons) == 2 * (n - 1) + 1
    for poly in me.polygons:
        assert len(poly.vertices) == 3 and len(set(poly.vertices)) == 3
        assert all(0 <= i < len(me.vertices) for i in poly.vertices)
    # every vertex is used, so nothing dangles in the GLB
    assert {i for p in me.polygons for i in p.vertices} == set(range(len(me.vertices)))
    assert me.vertices[0] == (0.0, 0.0, 0.0)
    xs = []
    for i in range(1, n + 1):
        (xl, yl, zl), (xr, yr, zr) = me.vertices[2 * i - 1], me.vertices[2 * i]
        assert xl == xr and yl == -yr and zl == zr == 0.0  # mirror about the midrib
        assert 0 <= yl <= 1.16 * width
        xs.append(xl)
    assert xs == sorted(xs) and xs[-1] == pytest.approx(length)
    # solidify sized from the length, applied, and the selection left as it was found
    assert ob.applied == [pytest.approx(0.01 * length)] and not ob.modifiers
    assert ob.selected is False and me.updated
    assert me.materials == [ns["LEAF"]] and world.objects[before:] == [ob]


@_SLOW
@given(r0=_pos, r1=st.floats(0, 1e3, allow_nan=False), length=_pos, segs=st.integers(3, 32))
def test_cyl_sits_on_the_origin_and_grows_up_z(built, r0, r1, length, segs):
    ns, world = built
    ob = ns["_cyl"](r0, r1, length, "c", ns["STEM"], segs)
    vs = ob.data.vertices
    assert len(vs) == 2 * segs
    base, top = vs[:segs], vs[segs:]
    assert all(z == pytest.approx(0.0, abs=1e-9 * length) for *_, z in base)
    assert all(z == pytest.approx(length) for *_, z in top)
    assert all(math.hypot(x, y) == pytest.approx(r0) for x, y, _ in base)
    assert all(math.hypot(x, y) == pytest.approx(r1, abs=1e-9) for x, y, _ in top)
    assert world.bmeshes[-1].freed  # the bmesh is not leaked
    assert ob.data.materials == [ns["STEM"]] and ob in world.objects


@_SLOW
@given(scale=st.floats(0.05, 50, allow_nan=False))
def test_compound_leaf_joins_rachis_and_eleven_leaflets_into_one_object(built, scale):
    ns, world = built
    before = {id(o) for o in world.objects}
    leaf = ns["compound_leaf"](scale, "cl")
    new = [o for o in world.objects if id(o) not in before]
    assert new == [leaf] and leaf.name == "cl"
    assert leaf.parts[0] == "cl_rachis" and len(leaf.parts) == 12
    assert len(set(leaf.parts)) == 12  # 5 pairs + terminal, every name distinct
    assert sorted(p for p in leaf.parts if "_lf" in p) == sorted(
        f"cl_lf{k}{s}" for k in range(5) for s in (1, -1)
    )
    # the join's input was transform-applied first, so the parts keep their placement
    applied = [e for e in world.log if e[0] == "transform_apply"][-1][1]
    assert sorted(applied) == sorted(leaf.parts)


@_SLOW
@given(scale=st.floats(0.05, 50, allow_nan=False), n=st.integers(1, 6))
def test_truss_joins_n_fruits_and_n_calyces_spaced_down_the_stalk(built, scale, n):
    ns, world = built
    mark = len(world.log)
    tr = ns["truss"](scale, n, "tr")
    assert tr.name == "tr" and tr in world.objects
    assert sorted(tr.parts) == sorted(
        [f"tr_fruit{i}" for i in range(n)] + [f"tr_calyx{i}" for i in range(n)]
    )
    spheres = [e[1] for e in world.log[mark:] if e[0] == "ico_sphere"]
    cones = [e[1] for e in world.log[mark:] if e[0] == "cone"]
    assert len(spheres) == len(cones) == n
    ys = [s["location"][1] for s in spheres]
    assert all(b < a for a, b in zip(ys, ys[1:]))  # each fruit further along the stalk
    gap = 2.7 * scale
    assert all(a - b == pytest.approx(gap) for a, b in zip(ys, ys[1:]))
    assert all(s["radius"] == pytest.approx(3.3 * scale) for s in spheres)
    for s, c in zip(spheres, cones):  # calyx sits on its own fruit
        assert c["location"][1] == pytest.approx(s["location"][1] + 3.3 * scale * 0.8)


# --------------------------------------------------------------------------- whole plant


@settings(max_examples=25, deadline=None, derandomize=True)
@given(seed=st.integers(-(2**64), 2**64))
def test_every_seed_builds_a_well_formed_plant(seed):
    ns, world = _run(["--", "a.glb", str(seed)])
    nodes, truss_nodes = ns["nodes"], ns["truss_nodes"]
    assert nodes in (8, 9, 10)
    assert len(truss_nodes) in (2, 3) and truss_nodes == sorted(set(truss_nodes))
    assert all(2 <= t <= nodes - 2 for t in truss_nodes)
    # final join: one stem segment and one leaf per node, one truss per fruiting node
    final = [e for e in world.log if e[0] == "join"][-1]
    assert final == ("join", "stem0", 2 * nodes + len(truss_nodes))
    plant = ns["plant"]
    parts = set(plant.parts)
    assert len(parts) == len(plant.parts)  # no object joined twice
    assert {f"stem{s}" for s in range(nodes)} <= parts
    assert {f"leaf{s}_rachis" for s in range(nodes)} <= parts
    assert {f"truss{s}_fruit0" for s in truss_nodes} <= parts
    assert not {f"truss{s}_fruit0" for s in range(nodes) if s not in truss_nodes} & parts
    fruits = [p for p in plant.parts if "_fruit" in p]
    assert 2 * len(truss_nodes) <= len(fruits) <= 3 * len(truss_nodes)
    assert len(world.exports) == 1 and world.objects == [plant]
    # one stem segment per node, tapering upward but never to a zero or negative radius
    stem_cyls = [o for o in world.created if o.data.name.startswith("stem")]
    assert [o.data.name for o in stem_cyls] == [f"stem{s}" for s in range(nodes)]
    radii = [math.hypot(*o.data.vertices[0][:2]) for o in stem_cyls]
    assert all(b < a for a, b in zip(radii, radii[1:])) and radii[-1] > 0


@settings(max_examples=10, deadline=None, derandomize=True)
@given(seed=st.integers(-(2**31), 2**31))
def test_the_same_seed_builds_the_same_plant(seed):
    _, a = _run(["--", "a.glb", str(seed)])
    _, b = _run(["--", "a.glb", str(seed)])
    assert _fingerprint(a) == _fingerprint(b)


def test_distinct_seeds_build_distinct_plants():
    seeds = [0, 1, 2, 3, 4, 5, 6, 7, -1, -2, -3, 10**12, -(10**12)]
    prints = [_fingerprint(_run(["--", "a.glb", str(s)])[1]) for s in seeds]
    assert len(set(prints)) == len(seeds)
