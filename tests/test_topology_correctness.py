"""Correctness review of `app.topology.mesh_topology` (2026-12-15).

Each GLB is packed from literal numbers (`tests/_topology_glb.py`), so a test controls exactly what the
file holds: which meshes there are, which nodes place them where, and what their index buffers
say. Every regression sits beside a positive control that the valid path still measures.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from app import topology
from app.topology import FIELDS, mesh_topology
from tests._topology_glb import pack_glb


def write(tmp_path, data: bytes, name: str = "m.glb") -> str:
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


TRI = ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2])
BOX = trimesh.creation.box(extents=(1, 1, 1))
BOX_MESH = (BOX.vertices, BOX.faces)


def row(watertight, fraction, loops, note=None):
    return {
        "watertight": watertight,
        "open_edge_fraction": fraction,
        "boundary_loop_count": loops,
        "topology_note": note,
    }


# --- separate meshes are measured where the file places them, not in their local frames --------


def test_two_open_sheets_with_the_same_local_geometry_stay_two_open_sheets(tmp_path):
    """Two leaf meshes modelled at the origin and placed apart by their nodes.

    Merged in their LOCAL frames, the two triangles sit on top of each other, every edge is used
    twice, and two open sheets read as one closed solid (watertight, no open edges).
    """
    flipped = (TRI[0], [0, 2, 1])
    p = write(tmp_path, pack_glb([TRI, flipped], nodes=[(0, (0, 0, 0)), (1, (5, 0, 0))]))
    assert mesh_topology(p) == row(False, 1.0, 2)


def test_one_mesh_used_by_two_nodes_is_two_sheets(tmp_path):
    """glTF instancing: one leaf mesh referenced by two nodes is two leaves, so two holes."""
    p = write(tmp_path, pack_glb([TRI], nodes=[(0, (0, 0, 0)), (0, (5, 0, 0))]))
    assert mesh_topology(p) == row(False, 1.0, 2)


def test_a_closed_box_split_across_two_placed_meshes_is_closed(tmp_path):
    """The box's top half is stored offset by +10 in x and moved back by its node's transform.

    In local frames the halves do not meet and the box reads as two open shells; placed, it is the
    closed box it renders as.
    """
    v, f = BOX.vertices, BOX.faces
    lower, upper = f[:6], f[6:]
    p = write(
        tmp_path,
        pack_glb(
            [(v, lower), (v + [10, 0, 0], upper)],
            nodes=[(0, (0, 0, 0)), (1, (-10, 0, 0))],
        ),
    )
    assert mesh_topology(p) == row(True, 0.0, 0)


def test_positive_control_a_box_split_across_two_meshes_in_one_frame_is_closed(tmp_path):
    v, f = BOX.vertices, BOX.faces
    p = write(tmp_path, pack_glb([(v, f[:6]), (v, f[6:])]))
    assert mesh_topology(p) == row(True, 0.0, 0)


# --- a face whose corners collapse to one point is not a hole -------------------------------------


def test_a_closed_box_with_a_collapsed_face_is_still_closed(tmp_path):
    """Exporters emit zero-area slivers; after merging by position one is a face like [0, 0, 1].

    Its self-edge (0, 0) is "used once", so the box read as open with one hole.
    """
    v = np.vstack([BOX.vertices, BOX.vertices[:1]])  # vertex 8 is a split copy of vertex 0
    f = np.vstack([BOX.faces, [[0, 8, 1]]])
    p = write(tmp_path, pack_glb([(v, f)]))
    assert mesh_topology(p) == row(True, 0.0, 0)


def test_a_collapsed_face_on_a_boundary_edge_does_not_hide_the_hole(tmp_path):
    """A face [0, 0, 1] uses edge (0, 1) twice, so the triangle's open edge read as interior."""
    p = write(tmp_path, pack_glb([(TRI[0], [0, 1, 2, 0, 0, 1])]))
    assert mesh_topology(p) == row(False, 1.0, 1)


def test_a_mesh_of_only_collapsed_faces_has_no_edges(tmp_path):
    p = write(tmp_path, pack_glb([(TRI[0], [0, 0, 0, 1, 1, 2])]))
    assert mesh_topology(p) == row(None, None, None, "no_edges")


def test_positive_control_a_thin_but_real_face_is_still_an_edge(tmp_path):
    """Only faces whose corners are the SAME vertex are dropped; a sliver of area is kept."""
    p = write(tmp_path, pack_glb([([[0, 0, 0], [1, 0, 0], [0.5, 1e-4, 0]], [0, 1, 2])]))
    assert mesh_topology(p) == row(False, 1.0, 1)


# --- an index past the vertex buffer --------------------------------------------------------------


def test_an_index_past_the_vertex_buffer_is_recorded_not_raised(tmp_path):
    """trimesh loads such a file and only `merge_vertices` raises IndexError, which used to escape
    `mesh_topology` and abort the whole export; the docstring promises it never raises."""
    p = write(tmp_path, pack_glb([(TRI[0], [0, 1, 7])]))
    assert mesh_topology(p) == row(
        None, None, None, "unreadable: face index 7 out of range for 3 vertices"
    )


def test_an_index_past_its_own_mesh_is_not_read_from_the_next_mesh(tmp_path):
    """Concatenating offsets the second mesh's indices, so index 3 of a 3-vertex triangle would
    silently land on the box's first vertex: no crash, a wrong row."""
    p = write(tmp_path, pack_glb([(TRI[0], [0, 1, 3]), BOX_MESH]))
    assert mesh_topology(p)["topology_note"] == (
        "unreadable: face index 3 out of range for 3 vertices"
    )


def test_positive_control_the_same_meshes_with_valid_indices_are_measured(tmp_path):
    p = write(tmp_path, pack_glb([TRI, BOX_MESH], nodes=[(0, (5, 0, 0)), (1, (0, 0, 0))]))
    assert mesh_topology(p) == row(False, 0.142857, 1)


def test_one_bad_asset_does_not_stop_the_export_batch(tmp_path, monkeypatch):
    """`attach_topology` measures every row in one loop; one bad index must stay in its row."""
    import scripts.export_hf_dataset as export

    (tmp_path / "good.glb").write_bytes(pack_glb([BOX_MESH]))
    (tmp_path / "bad.glb").write_bytes(pack_glb([(TRI[0], [0, 1, 7])]))
    (tmp_path / "open.glb").write_bytes(pack_glb([TRI]))

    class DB:
        paths = {1: "good.glb", 2: "bad.glb", 3: "open.glb"}

        def get(self, _model, oid):
            return type("O", (), {"asset_path": self.paths[oid]})()

    monkeypatch.setattr(export, "_asset_root", lambda: tmp_path)
    rows = export.attach_topology(DB(), [{"output_id": i} for i in (1, 2, 3)])
    assert rows == [
        {"output_id": 1, **row(True, 0.0, 0)},
        {
            "output_id": 2,
            **row(None, None, None, "unreadable: face index 7 out of range for 3 vertices"),
        },
        {"output_id": 3, **row(False, 1.0, 1)},
    ]


# --- what a face-less file is called --------------------------------------------------------------


def test_a_file_of_only_lines_is_not_called_a_point_cloud(tmp_path):
    """trimesh loads glTF LINES as a Path3D, which has vertices, so it was labelled a capture scan."""
    p = write(tmp_path, pack_glb([(TRI[0], [0, 1, 1, 2])], mode=1))
    assert mesh_topology(p) == row(None, None, None, "lines")


def test_positive_control_a_file_of_points_is_a_point_cloud(tmp_path):
    p = write(tmp_path, pack_glb([(TRI[0], None)], mode=0))
    assert mesh_topology(p) == row(None, None, None, "point_cloud")


def test_points_beside_lines_is_a_point_cloud(tmp_path):
    """A scan is still a scan if it also carries a polyline; only a file of lines alone is lines."""
    p = tmp_path / "pl.glb"
    path = trimesh.load_path(np.array([[[0, 0, 0], [1, 0, 0]], [[1, 0, 0], [1, 1, 0]]]))
    trimesh.Scene([trimesh.PointCloud(np.eye(3)), path]).export(p)
    assert mesh_topology(str(p)) == row(None, None, None, "point_cloud")


# --- a tiny hole in a huge mesh -------------------------------------------------------------------


def _torus(n: int):
    """A closed n x n quad torus (2n^2 triangles, 3n^2 edges), built with numpy in milliseconds."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    th, ph = 2 * np.pi * i / n, 2 * np.pi * j / n
    r = 2 + np.cos(ph)
    v = np.column_stack([(r * np.cos(th)).ravel(), (r * np.sin(th)).ravel(), np.sin(ph).ravel()])
    a = (i * n + j).ravel()
    b = (((i + 1) % n) * n + j).ravel()
    c = (((i + 1) % n) * n + (j + 1) % n).ravel()
    d = (i * n + (j + 1) % n).ravel()
    return v, np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])


def test_a_tiny_hole_in_a_huge_mesh_is_not_rounded_to_closed(monkeypatch):
    """Three open edges among 6,049,200 is 4.96e-7, which `round(x, 6)` makes 0.0: the value the
    dataset card defines as "no boundary at all", beside watertight False and one hole.

    Built in memory and handed over through a stubbed `trimesh.load`: writing and parsing a
    4-million-face GLB would only measure trimesh.
    """
    v, f = _torus(1420)
    scene = trimesh.Scene([trimesh.Trimesh(vertices=v, faces=f[1:], process=False)])
    monkeypatch.setattr(trimesh, "load", lambda *a, **k: scene)
    assert mesh_topology("huge.glb") == row(False, 4.95933e-07, 1)


@pytest.mark.parametrize(
    ("n_open", "n_edges", "expected"),
    [
        (0, 1, 0.0),
        (0, 6_049_200, 0.0),
        (1, 1, 1.0),
        (1, 3, 0.333333),
        (3, 6_049_200, 4.95933e-07),  # below half a millionth: significant digits, never 0.0
        (1, 2_000_000, 5e-07),  # half a millionth: six decimals give 0.0, so significant digits
        (1, 1_000_000, 1e-06),
        (2, 1_000_001, 2e-06),  # six decimals that are not 0.0 are published unchanged
        (12, 84, 0.142857),
    ],
)
def test_open_edge_fraction_rounding(n_open, n_edges, expected):
    assert topology._fraction(n_open, n_edges) == expected


def test_fields_are_the_keys_of_every_row(tmp_path):
    assert tuple(mesh_topology(write(tmp_path, pack_glb([TRI])))) == FIELDS
    assert tuple(mesh_topology(str(tmp_path / "missing.glb"))) == FIELDS


# --- holes that touch other holes at a vertex -----------------------------------------------------


def _sheet(n: int, drop=()):
    """An n x n quad sheet in the z=0 plane with the quads at (i, j) in `drop` removed."""
    v = np.array([[i, j, 0] for i in range(n + 1) for j in range(n + 1)], float)
    f = []
    for i in range(n):
        for j in range(n):
            if (i, j) not in drop:
                a = i * (n + 1) + j
                f += [[a, a + n + 1, a + n + 2], [a, a + n + 2, a + 1]]
    return v, np.array(f)


@pytest.mark.parametrize(
    ("drop", "loops"),
    [
        ({(2, 2)}, 2),  # the sheet's rim + one hole
        ({(2, 2), (3, 3)}, 3),  # two holes pinched at one corner stay two (the documented rule)
        ({(1, 1), (2, 2), (3, 3)}, 4),  # the middle hole touches both others: was read as two
        # Four holes in a diamond around quad (2, 3), which is left hanging by its corners: the
        # rim, four holes and that island's own edge. Splitting at every pinch read eight holes.
        ({(2, 2), (3, 3), (2, 4), (1, 3)}, 6),
    ],
)
def test_a_hole_touching_two_others_is_one_hole(tmp_path, drop, loops):
    p = write(tmp_path, pack_glb([_sheet(6, drop)]))
    assert mesh_topology(p)["boundary_loop_count"] == loops


@pytest.mark.parametrize(
    ("edges", "loops"),
    [
        # A fin on a closed solid: its two free edges run between the ends of a 3-face edge.
        ([(0, 9), (9, 1)], 1),
        # Three faces on edge (0, 1): each face's two free edges are one run, as before.
        ([(0, 7), (7, 1), (0, 8), (8, 1), (0, 9), (9, 1)], 3),
        # A self-edge (a collapsed face reaching here directly) is a closed curve of one edge.
        ([(4, 4)], 1),
    ],
)
def test_open_curves_from_non_manifold_edges_keep_their_run_count(edges, loops):
    assert topology._boundary_loop_count(edges) == loops
