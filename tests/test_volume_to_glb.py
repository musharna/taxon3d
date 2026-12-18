"""Exact values for `app.volume_convert.volume_to_glb`: the surface a scan becomes, the refusals
it raises and the warning it prints.

Its tests asked only that a mesh with some faces came back (`len(faces) > 0`), so 34 of the
function's 68 mutants survived the nightly (#195): the iso-level, the voxel spacing, the stride,
the face budget, the hand-off to the decimator and the text of every refusal could all change
with no test failing. The volumes here are small enough to work each surface out by hand.

How the expected numbers follow. Marching cubes puts one vertex on every grid edge that joins a
voxel above the iso-level to one at or below it, at the point where a straight line between the
two values crosses the level. One bright voxel in a dark volume has six such edges, one to each
neighbour, so its surface is an octahedron: six corners, eight triangles. With voxels of 0 and
`hi` and a level of `t`, each corner sits `1 - t / hi` of a voxel from the bright one.

Otsu's level for a volume that holds only two values is the centre of the first of its 256
histogram bins, `hi / 512` above the dark value, so the corner sits 1 - 1/512 = 0.998046875 out.

The GLB is read back here by its own layout (header, JSON chunk, binary chunk), not by the
library that wrote it, and compared as triangles of coordinates, so the order marching cubes
happens to emit vertices and faces in is not part of what is pinned. The order of a triangle's
own three corners is: glTF draws the side they run counter-clockwise on and a viewer culls the
other, so a triangle listed the other way round is a different triangle here.
"""

from __future__ import annotations

import io
import itertools
import json
import struct
import sys

import nibabel as nib
import numpy as np
import pytest
import tifffile
import trimesh

from app.volume_convert import VolumeConvertError, volume_to_glb

OTSU = 1 - 1 / 512  # how far from a lone bright voxel Otsu's level puts the surface: 0.998046875
_DTYPES = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}  # glTF componentType


def _tiff(tmp_path, name, voxels):
    """A multipage greyscale TIFF stack, one page per slice: unit voxel spacing. Left to guess,
    tifffile stores an 8-bit array with three slices, or with three voxels to a row, as a
    single RGB image; it reads back as the same array, but it is not the stack a scan is."""
    path = tmp_path / f"{name}.tif"
    tifffile.imwrite(str(path), voxels, photometric="minisblack")
    return str(path)


def _nifti(tmp_path, name, voxels, zooms=(1.0, 1.0, 1.0)):
    """A NIfTI volume whose voxel spacing along the three array axes is `zooms`."""
    path = tmp_path / f"{name}.nii"
    nib.save(nib.Nifti1Image(voxels, np.diag([*zooms, 1.0])), str(path))
    return str(path)


def _lone_voxel(shape, at, value=255, dtype=np.uint8):
    voxels = np.zeros(shape, dtype)
    voxels[at] = value
    return voxels


def _arrays(glb):
    """(vertices, faces) as the GLB stores them: float32 positions and index triples."""
    magic, version, total = struct.unpack_from("<4sII", glb, 0)
    assert (magic, version, total) == (b"glTF", 2, len(glb))
    json_len, json_tag = struct.unpack_from("<I4s", glb, 12)
    doc = json.loads(glb[20 : 20 + json_len])
    bin_len, bin_tag = struct.unpack_from("<I4s", glb, 20 + json_len)
    assert (json_tag, bin_tag) == (b"JSON", b"BIN\x00")
    blob = glb[28 + json_len : 28 + json_len + bin_len]

    def read(index, width):
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        count = accessor["count"] * (3 if accessor["type"] == "VEC3" else 1)
        flat = np.frombuffer(blob, _DTYPES[accessor["componentType"]], count, start)
        return flat.reshape(-1, width)

    (mesh,) = doc["meshes"]
    (primitive,) = mesh["primitives"]
    assert primitive.get("mode", 4) == 4  # triangles
    # No node moves or mirrors the mesh, so the stored positions are where a viewer draws them.
    assert all(set(node) <= {"name", "mesh"} for node in doc["nodes"])
    return read(primitive["attributes"]["POSITION"], 3), read(primitive["indices"], 3)


def _same_triangle(corners):
    """One form for the three ways of writing a triangle that faces the same way: its corners
    in the order given, starting from the one that sorts first. Listed the other way round it
    is the triangle seen from behind, and compares unequal."""
    a, b, c = corners
    return min((a, b, c), (b, c, a), (c, a, b))


def _triangles(glb):
    """(how many vertices the GLB stores, its triangles as sorted coordinate triples)."""
    vertices, faces = _arrays(glb)
    corners = vertices[faces].tolist()
    return len(vertices), sorted(_same_triangle(tuple(map(tuple, t))) for t in corners)


def _expect(triangles):
    return sorted(_same_triangle(t) for t in triangles)


def _octahedron(centre, lo, hi):
    """The eight triangles of the octahedron around `centre` whose corners on the line through
    it along axis i are `lo[i]` and `hi[i]`: one triangle per choice of a corner on each axis,
    its corners counter-clockwise as seen from outside the octahedron."""
    ends = (lo, hi)
    triangles = []
    for sides in itertools.product((0, 1), repeat=3):
        x, y, z = (
            tuple(ends[side][i] if i == axis else centre[i] for i in range(3))
            for axis, side in enumerate(sides)
        )
        # The corners at the `hi` end of x, y and z, in that order, run counter-clockwise seen
        # from outside. Each corner moved to the other end of its axis mirrors the triangle,
        # which turns it round.
        triangles.append((x, y, z) if sum(sides) % 2 else (x, z, y))
    return triangles


def _ball(centre, radius):
    """An octahedron the same distance out along every axis."""
    return _octahedron(centre, [c - radius for c in centre], [c + radius for c in centre])


def _signed_volume(glb):
    """The volume a closed surface holds, summed from its triangles as the GLB lists them:
    positive when they face outward (counter-clockwise seen from outside, the side glTF
    draws), and the same number negative when the surface is inside out."""
    vertices, faces = _arrays(glb)
    a, b, c = (vertices[faces[:, corner]].astype(np.float64) for corner in range(3))
    return float(np.einsum("ij,ij->", a, np.cross(b, c))) / 6


@pytest.fixture
def decimations(monkeypatch):
    """Every call to trimesh's quadric decimator, which still runs: the mesh it was handed (its
    face count and far corner), the arguments, and the mesh it gave back."""
    calls = []
    real = trimesh.Trimesh.simplify_quadric_decimation

    def spy(mesh, *args, **kwargs):
        result = real(mesh, *args, **kwargs)
        calls.append(
            {
                "faces": len(mesh.faces),
                "far_corner": mesh.bounds[1].tolist(),
                "args": args,
                "kwargs": kwargs,
                "result": result,
            }
        )
        return result

    monkeypatch.setattr(trimesh.Trimesh, "simplify_quadric_decimation", spy)
    return calls


# --- the surface ---------------------------------------------------------------------------


def test_one_bright_voxel_becomes_an_octahedron_at_otsus_level(tmp_path, capsys):
    path = _tiff(tmp_path, "voxel", _lone_voxel((5, 5, 5), (2, 2, 2)))

    n_vertices, triangles = _triangles(volume_to_glb(path))

    # Defaults throughout: Otsu's level (255/512), every voxel read (stride 1), nothing printed.
    # Each triangle's corners are written counter-clockwise as seen from outside.
    lo, hi = 1.001953125, 2.998046875  # 2 -/+ (1 - 1/512)
    assert n_vertices == 6
    assert triangles == _expect(
        [
            ((hi, 2.0, 2.0), (2.0, hi, 2.0), (2.0, 2.0, hi)),
            ((hi, 2.0, 2.0), (2.0, 2.0, lo), (2.0, hi, 2.0)),
            ((hi, 2.0, 2.0), (2.0, 2.0, hi), (2.0, lo, 2.0)),
            ((hi, 2.0, 2.0), (2.0, lo, 2.0), (2.0, 2.0, lo)),
            ((lo, 2.0, 2.0), (2.0, 2.0, hi), (2.0, hi, 2.0)),
            ((lo, 2.0, 2.0), (2.0, hi, 2.0), (2.0, 2.0, lo)),
            ((lo, 2.0, 2.0), (2.0, lo, 2.0), (2.0, 2.0, hi)),
            ((lo, 2.0, 2.0), (2.0, 2.0, lo), (2.0, lo, 2.0)),
        ]
    )
    assert capsys.readouterr().out == ""


def test_the_surface_faces_out_of_the_bright_side(tmp_path):
    # glTF draws the side of a triangle its corners run counter-clockwise on, and the site's
    # viewer culls the other, so the triangles have to face from the voxels above the level
    # toward those below it. Wound the other way round a scan is inside out on the page: the
    # near wall is culled and the far wall shows from within.
    voxels = _lone_voxel((5, 5, 5), (2, 2, 2))
    solid = volume_to_glb(_tiff(tmp_path, "solid", voxels), threshold=127.5)
    cavity = volume_to_glb(_tiff(tmp_path, "cavity", 255 - voxels), threshold=127.5)

    # Either way the surface is the octahedron half a voxel out from (2, 2, 2).
    corners = [
        *((x, 2.0, 2.0) for x in (1.5, 2.5)),
        *((2.0, y, 2.0) for y in (1.5, 2.5)),
        *((2.0, 2.0, z) for z in (1.5, 2.5)),
    ]
    for glb in (solid, cavity):
        assert sorted(map(tuple, _arrays(glb)[0].tolist())) == sorted(corners)

    # It holds (4/3) * (1/2)**3 = 1/6 of a voxel. Around a bright voxel it faces outward...
    assert _signed_volume(solid) == 1 / 6
    # ...and around a dark voxel in a bright block it is the wall of a cavity, which faces in.
    assert _signed_volume(cavity) == -1 / 6


def test_a_given_threshold_is_the_level_the_surface_is_cut_at(tmp_path):
    # Voxels of 0 and 8 cut at 2: each corner is 1 - 2/8 of a voxel out. Left to itself
    # marching cubes cuts halfway between the extremes, at 4, which would put it 0.5 out.
    path = _tiff(tmp_path, "voxel", _lone_voxel((5, 5, 5), (2, 2, 2), value=8))

    assert _triangles(volume_to_glb(path, threshold=2.0)) == (
        6,
        _expect(_ball((2.0, 2.0, 2.0), 0.75)),
    )


def test_each_axis_is_scaled_by_its_voxel_spacing(tmp_path):
    # Voxels 0.5 x 2 x 4 units. The voxel at index (2, 2, 2) is at (1, 4, 8), and a surface
    # half a voxel out (level 4 of 0..8) is 0.25, 1 and 2 units from it along the three axes.
    voxels = _lone_voxel((5, 5, 5), (2, 2, 2), value=8.0, dtype=np.float32)
    path = _nifti(tmp_path, "voxel", voxels, zooms=(0.5, 2.0, 4.0))

    assert _triangles(volume_to_glb(path, threshold=4.0)) == (
        6,
        _expect(_octahedron((1.0, 4.0, 8.0), lo=(0.75, 3.0, 6.0), hi=(1.25, 5.0, 10.0))),
    )


def test_a_bright_voxel_in_the_volumes_corner_is_one_triangle(tmp_path):
    # Only one cube of eight voxels touches it, so its three edges into the volume give one
    # triangle, half a voxel out along each: the smallest surface there is. x, y, z in that
    # order is counter-clockwise seen from inside the volume, so it faces away from the voxel.
    path = _tiff(tmp_path, "corner", _lone_voxel((2, 2, 2), (0, 0, 0)))

    assert _triangles(volume_to_glb(path, threshold=127.5)) == (
        3,
        _expect([((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5))]),
    )


def test_a_stride_of_two_reads_every_second_voxel(tmp_path):
    path = _tiff(tmp_path, "voxel", _lone_voxel((9, 9, 9), (4, 4, 4)))

    # Read at every voxel the neighbours are 1 away and the surface half that; read at every
    # second voxel they are 2 away, so the same voxel's surface is twice the size.
    assert _triangles(volume_to_glb(path, threshold=127.5)) == (
        6,
        _expect(_ball((4.0, 4.0, 4.0), 0.5)),
    )
    assert _triangles(volume_to_glb(path, threshold=127.5, step_size=2)) == (
        6,
        _expect(_ball((4.0, 4.0, 4.0), 1.0)),
    )


def test_two_vertices_that_land_on_the_same_voxel_are_both_kept(tmp_path):
    # Two bright voxels (256) with one between them that holds exactly the threshold (64); the
    # rest is 0. The middle voxel is not above the level, so each bright voxel gets its own
    # octahedron, 1 - 64/256 = 0.75 out toward the dark voxels and a whole voxel out toward the
    # middle one: the two surfaces touch there, each with a vertex of its own at (2, 2, 2).
    # The mesh is exported as marching cubes built it; no pass merges the pair into one.
    voxels = np.zeros((5, 5, 5), np.uint16)
    voxels[2, 2, 1] = voxels[2, 2, 3] = 256
    voxels[2, 2, 2] = 64
    path = _tiff(tmp_path, "pair", voxels)

    n_vertices, triangles = _triangles(volume_to_glb(path, threshold=64.0))

    assert n_vertices == 12
    assert triangles == _expect(
        _octahedron((2.0, 2.0, 1.0), lo=(1.25, 1.25, 0.25), hi=(2.75, 2.75, 2.0))
        + _octahedron((2.0, 2.0, 3.0), lo=(1.25, 1.25, 2.0), hi=(2.75, 2.75, 3.75))
    )


# --- refusals: each beside a volume or an argument that converts ----------------------------


def test_a_volume_with_no_contrast_or_no_voxels_is_refused(tmp_path):
    flat = _tiff(tmp_path, "flat", np.full((3, 3, 3), 7, np.uint8))
    empty = _nifti(tmp_path, "empty", np.zeros((0, 4, 4), np.float32))
    speck = np.full((5, 5, 5), 7, np.uint8)
    speck[2, 2, 2] = 9
    one_voxel_differs = _tiff(tmp_path, "speck", speck)

    for path in (flat, empty):
        with pytest.raises(VolumeConvertError) as refused:
            volume_to_glb(path)
        assert str(refused.value) == f"{path}: flat/empty volume, no surface to extract"

    # One voxel of contrast is enough: Otsu's level, a bin's half-width above the 7s.
    assert _triangles(volume_to_glb(one_voxel_differs)) == (
        6,
        _expect(_ball((2.0, 2.0, 2.0), OTSU)),
    )


def test_a_volume_otsu_cannot_threshold_is_refused_with_otsus_reason(tmp_path):
    voxels = _lone_voxel((5, 5, 5), (2, 2, 2), value=255.0, dtype=np.float32)
    finite = _tiff(tmp_path, "finite", voxels)
    # An infinite voxel leaves the histogram no finite range. (A NaN one is refused before Otsu
    # is asked: tests/test_volume_convert_inputs.py.)
    voxels[0, 0, 0] = np.inf
    unbounded = _tiff(tmp_path, "inf", voxels)

    with pytest.raises(VolumeConvertError) as refused:
        volume_to_glb(unbounded)
    # The reason is the histogram's own error, quoted after ours and chained to it.
    reason = refused.value.__cause__
    assert (type(reason), str(reason)) == (
        ValueError,
        "autodetected range of [0.0, inf] is not finite",
    )
    assert str(refused.value) == f"{unbounded}: cannot auto-threshold: {reason}"

    assert _triangles(volume_to_glb(finite)) == (6, _expect(_ball((2.0, 2.0, 2.0), OTSU)))


@pytest.mark.parametrize("threshold", [0.0, 255.0, -1.0, 300.0, 0, 255, float("nan")])
def test_a_threshold_not_strictly_inside_the_volumes_range_is_refused(tmp_path, threshold):
    # The darkest and the brightest value themselves are out: at the first every dark voxel sits
    # on the surface, at the second nothing is above it.
    path = _tiff(tmp_path, "voxel", _lone_voxel((5, 5, 5), (2, 2, 2)))

    with pytest.raises(VolumeConvertError) as refused:
        volume_to_glb(path, threshold=threshold)
    assert str(refused.value) == f"{path}: threshold {threshold} outside volume range"

    assert _triangles(volume_to_glb(path, threshold=127.5)) == (
        6,
        _expect(_ball((2.0, 2.0, 2.0), 0.5)),
    )


def test_a_volume_marching_cubes_cannot_walk_is_refused_with_its_reason(tmp_path):
    one_slice = _tiff(tmp_path, "slice", _lone_voxel((1, 3, 3), (0, 1, 1)))
    two_slices = _tiff(tmp_path, "slices", _lone_voxel((2, 3, 3), (0, 1, 1)))
    off_the_even_grid = _tiff(tmp_path, "odd", _lone_voxel((5, 5, 5), (1, 1, 1)))

    def refusal(path, **kwargs):
        with pytest.raises(VolumeConvertError) as refused:
            volume_to_glb(path, threshold=127.5, **kwargs)
        reason = refused.value.__cause__
        assert str(refused.value) == f"{path}: marching cubes produced no surface: {reason}"
        return type(reason), str(reason)

    # A stack of one slice has no cube of eight voxels to walk.
    assert refusal(one_slice) == (ValueError, "Input array must be at least 2x2x2.")
    assert refusal(off_the_even_grid, step_size=0) == (
        ValueError,
        "step_size must be at least one.",
    )
    # Asked to read every second voxel, it never reads the one at (1, 1, 1).
    assert refusal(off_the_even_grid, step_size=2) == (
        RuntimeError,
        "No surface found at the given iso value.",
    )

    # Two slices are enough: the voxel on the first one keeps the half of its octahedron that
    # lies inside the stack, one triangle per cube around it.
    assert _triangles(volume_to_glb(two_slices, threshold=127.5)) == (
        5,
        _expect(
            [
                ((0.5, 1.0, 1.0), (0.0, 1.5, 1.0), (0.0, 1.0, 1.5)),
                ((0.5, 1.0, 1.0), (0.0, 1.0, 1.5), (0.0, 0.5, 1.0)),
                ((0.5, 1.0, 1.0), (0.0, 0.5, 1.0), (0.0, 1.0, 0.5)),
                ((0.5, 1.0, 1.0), (0.0, 1.0, 0.5), (0.0, 1.5, 1.0)),
            ]
        ),
    )
    # And read at every voxel, the one at (1, 1, 1) is found.
    assert _triangles(volume_to_glb(off_the_even_grid, threshold=127.5)) == (
        6,
        _expect(_ball((1.0, 1.0, 1.0), 0.5)),
    )


# --- the face budget ------------------------------------------------------------------------


def test_a_surface_of_exactly_the_budget_is_left_as_it_is(tmp_path, capsys, decimations):
    path = _tiff(tmp_path, "voxel", _lone_voxel((5, 5, 5), (2, 2, 2)))

    n_vertices, triangles = _triangles(volume_to_glb(path, threshold=127.5, max_faces=8))

    # Eight faces against a budget of eight: read at every voxel, not decimated, no warning.
    assert (n_vertices, triangles) == (6, _expect(_ball((2.0, 2.0, 2.0), 0.5)))
    assert decimations == []
    assert capsys.readouterr().out == ""


def test_over_the_budget_the_stride_grows_one_step_at_a_time_until_the_surface_fits(
    tmp_path, capsys, decimations
):
    # A bright voxel in the corner (one triangle at any stride) and one at (6, 6, 6), which a
    # stride reads only if it divides 6: strides 1, 2 and 3 see both (1 + 8 faces), stride 4
    # sees the corner alone. Against a budget of one face the answer is the stride-4 surface:
    # the corner's triangle, 4 / 2 = 2 units out. Stride 5 would put it 2.5 out, stride 9 4.5.
    voxels = _lone_voxel((13, 13, 13), (0, 0, 0))
    voxels[6, 6, 6] = 255
    path = _tiff(tmp_path, "two", voxels)

    assert _triangles(volume_to_glb(path, threshold=127.5, max_faces=1)) == (
        3,
        _expect([((2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 2.0))]),
    )
    assert decimations == []
    assert capsys.readouterr().out == ""

    # With room for all nine faces it is read at every voxel.
    n_vertices, triangles = _triangles(volume_to_glb(path, threshold=127.5, max_faces=9))
    assert n_vertices == 9
    assert triangles == _expect(
        [((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)), *_ball((6.0, 6.0, 6.0), 0.5)]
    )


def test_the_default_budget_is_200_000_faces(tmp_path):
    # 25 x 25 x 40 bright voxels, none next to another, each an octahedron of 8 faces:
    # 200,000 faces and 150,000 vertices, the surfaces half a voxel out from index 1 to the
    # last odd index on each axis.
    voxels = np.zeros((51, 51, 81), np.uint8)
    voxels[1::2, 1::2, 1::2] = 255
    on_budget = _tiff(tmp_path, "lattice", voxels)

    vertices, faces = _arrays(volume_to_glb(on_budget, threshold=127.5))

    assert (len(vertices), len(faces)) == (150_000, 200_000)
    assert vertices.min(axis=0).tolist() == [0.5, 0.5, 0.5]
    assert vertices.max(axis=0).tolist() == [49.5, 49.5, 79.5]

    # One more face (a bright corner voxel adds a single triangle) is over the budget, so the
    # volume is read at every second voxel: the even ones, which miss the whole lattice and
    # leave the corner's triangle, now 2 / 2 = 1 unit out.
    voxels[0, 0, 0] = 255
    over_budget = _tiff(tmp_path, "lattice-and-corner", voxels)

    assert _triangles(volume_to_glb(over_budget, threshold=127.5)) == (
        3,
        _expect([((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]),
    )


def _block_in_the_corner(tmp_path):
    """A 12-voxel bright cube in the corner of a 24-voxel volume. Its surface is the three
    inner walls, and at stride s they stand midway between the last multiple of s below 12 and
    the next one: 12 at stride 8, 13.5 at stride 9, 15 at stride 10. From stride 6 on it has 13
    faces, and more below that."""
    voxels = np.zeros((24, 24, 24), np.uint8)
    voxels[:12, :12, :12] = 255
    return _tiff(tmp_path, "block", voxels)


def test_still_over_budget_at_stride_nine_the_surface_is_decimated_to_the_budget(
    tmp_path, capsys, decimations
):
    path = _block_in_the_corner(tmp_path)

    glb = volume_to_glb(path, threshold=127.5, max_faces=12)

    # The stride stops growing at 9 (walls at 13.5), and that surface goes to the decimator
    # with the budget as its target.
    (call,) = decimations
    assert (call["faces"], call["far_corner"]) == (13, [13.5, 13.5, 13.5])
    assert (call["args"], call["kwargs"]) == ((), {"face_count": 12})
    # What comes back is what is exported, and it met the budget, so nothing is printed.
    assert 0 < len(call["result"].faces) <= 12
    assert glb == call["result"].export(file_type="glb")
    assert len(_arrays(glb)[1]) == len(call["result"].faces)
    assert capsys.readouterr().out == ""


def test_a_budget_the_decimator_meets_with_no_faces_at_all_is_refused(tmp_path, decimations):
    path = _block_in_the_corner(tmp_path)

    # Asked for one face, the decimator collapses the stride-9 surface's 13 until none is left.
    # That is no model: exported, it is a GLB with no mesh in it, and the page shows nothing.
    with pytest.raises(VolumeConvertError) as refused:
        volume_to_glb(path, threshold=127.5, max_faces=1)
    assert str(refused.value) == f"{path}: max_faces=1 leaves no surface"
    (call,) = decimations
    assert (call["faces"], call["kwargs"]) == (13, {"face_count": 1})
    assert len(call["result"].faces) == 0

    # A budget it can meet and still leave faces converts.
    faces = _arrays(volume_to_glb(path, threshold=127.5, max_faces=12))[1]
    assert 0 < len(faces) <= 12


@pytest.mark.parametrize("budget", [0, -1])
def test_a_budget_below_one_face_is_refused_and_the_decimator_never_asked(
    tmp_path, decimations, budget
):
    # A surface has at least one face, so no surface can meet a budget below one. That is for
    # this function to say. The decimator does not say it: asked for 0 faces it hands back a
    # mesh with none, and asked for fewer it raises a ValueError of its own.
    path = _tiff(tmp_path, "corner", _lone_voxel((2, 2, 2), (0, 0, 0)))

    with pytest.raises(VolumeConvertError) as refused:
        volume_to_glb(path, threshold=127.5, max_faces=budget)
    assert str(refused.value) == f"{path}: max_faces={budget} leaves no surface"
    assert decimations == []

    # One face is a budget, and this volume's surface, a single triangle, meets it.
    assert _triangles(volume_to_glb(path, threshold=127.5, max_faces=1)) == (
        3,
        _expect([((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5))]),
    )
    assert decimations == []


def test_a_surface_the_coarser_grid_steps_over_is_decimated_not_refused(
    tmp_path, capsys, decimations
):
    # A sheet one voxel thick, 20 x 20, on slice 1 of five. Its 400 voxels each put a vertex
    # above and below, and the 80 edges out of its rim one more each: 880 vertices. Each side is
    # 19 x 19 cells of two triangles, 76 cells along the rim of two and 4 corner cells of one:
    # 878 faces a side, 1,756 in all. Read at every second voxel the grid has slices 0, 2 and 4
    # only, and marching cubes finds no surface at all.
    voxels = np.zeros((5, 24, 24), np.uint8)
    voxels[1, 2:22, 2:22] = 255
    path = _tiff(tmp_path, "sheet", voxels)

    # Within the budget it converts as it is, half a voxel out all round.
    vertices, faces = _arrays(volume_to_glb(path, threshold=127.5, max_faces=1756))
    assert (len(vertices), len(faces)) == (880, 1756)
    assert vertices.min(axis=0).tolist() == [0.5, 1.5, 1.5]
    assert vertices.max(axis=0).tolist() == [1.5, 21.5, 21.5]
    assert decimations == []

    # One face over it, the coarser grid has nothing to offer. The volume still has the surface
    # the first stride found, and that one goes to the decimator with the budget as its target.
    glb = volume_to_glb(path, threshold=127.5, max_faces=1755)

    (call,) = decimations
    assert (call["faces"], call["far_corner"]) == (1756, [1.5, 21.5, 21.5])
    assert (call["args"], call["kwargs"]) == ((), {"face_count": 1755})
    assert 0 < len(call["result"].faces) <= 1755
    assert glb == call["result"].export(file_type="glb")
    assert capsys.readouterr().out == ""

    # A stride the caller asks for is another matter: nothing finer was read to fall back on.
    with pytest.raises(VolumeConvertError) as refused:
        volume_to_glb(path, threshold=127.5, step_size=2)
    assert str(refused.value) == (
        f"{path}: marching cubes produced no surface: No surface found at the given iso value."
    )


def test_the_surface_kept_is_the_last_one_a_stride_found(tmp_path, monkeypatch, capsys):
    # A bright voxel on the first of three slices is half an octahedron, four faces, at stride 1
    # (half a voxel out) and at stride 2 (a whole voxel out). At stride 3 a stack of three
    # slices has no cube of eight voxels left to walk.
    path = _tiff(tmp_path, "three", _lone_voxel((3, 5, 5), (0, 2, 2)))
    asked = []

    def gives_the_mesh_back(mesh, **kwargs):
        asked.append(kwargs)
        return mesh

    monkeypatch.setattr(trimesh.Trimesh, "simplify_quadric_decimation", gives_the_mesh_back)

    def half_octahedron(r):
        tip = (r, 2.0, 2.0)
        return [
            (tip, (0.0, 2.0 + r, 2.0), (0.0, 2.0, 2.0 + r)),
            (tip, (0.0, 2.0, 2.0 + r), (0.0, 2.0 - r, 2.0)),
            (tip, (0.0, 2.0 - r, 2.0), (0.0, 2.0, 2.0 - r)),
            (tip, (0.0, 2.0, 2.0 - r), (0.0, 2.0 + r, 2.0)),
        ]

    # A budget of four faces is met at stride 1.
    assert _triangles(volume_to_glb(path, threshold=127.5, max_faces=4)) == (
        5,
        _expect(half_octahedron(0.5)),
    )
    assert asked == []
    assert capsys.readouterr().out == ""

    # A budget of three is met at no stride: 1 and 2 are both over it and 3 finds nothing. The
    # stride-2 surface is the one kept, and handed to the decimator (which here gives it back).
    assert _triangles(volume_to_glb(path, threshold=127.5, max_faces=3)) == (
        5,
        _expect(half_octahedron(1.0)),
    )
    assert asked == [{"face_count": 3}]
    assert capsys.readouterr().out == (
        f"WARNING: {path}: mesh exceeds face budget after decimation "
        "(4 faces > 3 limit); returning over-budget mesh\n"
    )


class _Stdout(io.StringIO):
    """Remembers what had been written the last time it was flushed."""

    flushed = ""

    def flush(self):
        self.flushed = self.getvalue()


def test_a_mesh_the_decimator_leaves_over_budget_is_returned_with_a_warning(tmp_path, monkeypatch):
    path = _block_in_the_corner(tmp_path)
    asked = []

    def gives_the_mesh_back(mesh, **kwargs):
        asked.append(kwargs)
        return mesh

    monkeypatch.setattr(trimesh.Trimesh, "simplify_quadric_decimation", gives_the_mesh_back)
    stdout = _Stdout()
    monkeypatch.setattr(sys, "stdout", stdout)

    vertices, faces = _arrays(volume_to_glb(path, threshold=127.5, max_faces=12))

    assert asked == [{"face_count": 12}]
    # The stride-9 surface, as it was.
    assert (len(vertices), len(faces)) == (12, 13)
    assert vertices.max(axis=0).tolist() == [13.5, 13.5, 13.5]
    warning = (
        f"WARNING: {path}: mesh exceeds face budget after decimation "
        "(13 faces > 12 limit); returning over-budget mesh\n"
    )
    assert stdout.getvalue() == warning
    # Flushed as it is printed: a batch run's redirected stdout is block-buffered, and a
    # warning left in the buffer shows up after the run, or not at all if the run dies.
    assert stdout.flushed == warning
