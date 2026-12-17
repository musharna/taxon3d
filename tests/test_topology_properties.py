"""Property tests for `app.topology`: the invariants every row must keep, whatever the mesh.

Meshes are small and their vertices sit on an integer grid, so positions coincide often and the
merge-by-position step is exercised on every example. Derandomized, as in test_property_fuzz.py.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import topology
from app.topology import FIELDS, mesh_topology
from tests._topology_glb import pack_glb

SETTINGS = settings(
    max_examples=120,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

NOTES_WITHOUT_EDGES = {"no_edges", "point_cloud", "lines", "empty"}


def measure(glb: bytes) -> dict:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.glb"
        p.write_bytes(glb)
        return mesh_topology(str(p))


@st.composite
def meshes(draw, *, in_range: bool = True):
    """(positions, faces): 3-9 grid vertices, 1-12 faces, repeats and degenerate faces allowed."""
    n = draw(st.integers(3, 9))
    positions = draw(st.lists(st.tuples(*[st.integers(0, 2)] * 3), min_size=n, max_size=n))
    top = n - 1 if in_range else n + 3
    faces = draw(st.lists(st.tuples(*[st.integers(0, top)] * 3), min_size=1, max_size=12))
    return positions, faces


def assert_row_is_consistent(row: dict) -> None:
    assert tuple(row) == FIELDS
    if row["topology_note"] is not None:
        assert (row["watertight"], row["open_edge_fraction"], row["boundary_loop_count"]) == (
            None,
            None,
            None,
        )
        return
    frac, loops = row["open_edge_fraction"], row["boundary_loop_count"]
    assert isinstance(row["watertight"], bool)
    assert isinstance(loops, int) and loops >= 0
    assert 0.0 <= frac <= 1.0
    # "0.0 means no boundary at all": a zero fraction and zero holes go together, both ways.
    assert (frac == 0.0) == (loops == 0)
    if row["watertight"]:
        assert frac == 0.0


@SETTINGS
@given(meshes())
def test_every_row_is_internally_consistent(mesh):
    row = measure(pack_glb([mesh]))
    assert_row_is_consistent(row)
    assert row["topology_note"] in NOTES_WITHOUT_EDGES | {None}


@SETTINGS
@given(meshes(in_range=False))
def test_any_index_buffer_is_measured_or_named_never_raised(mesh):
    row = measure(pack_glb([mesh]))
    assert_row_is_consistent(row)
    n = len(mesh[0])
    top = max(i for face in mesh[1] for i in face)
    if top >= n:
        assert row["topology_note"] == (
            f"unreadable: face index {top} out of range for {n} vertices"
        )


@SETTINGS
@given(meshes(), st.randoms(use_true_random=False))
def test_splitting_shuffling_and_rotating_faces_change_nothing(mesh, rnd):
    """What a glTF exporter may do freely: one vertex per face corner, any face order, any
    starting corner (a rotation keeps the winding)."""
    positions, faces = mesh
    order = list(range(len(faces)))
    rnd.shuffle(order)
    split_pos, split_faces = [], []
    for fi in order:
        k = rnd.randrange(3)
        corners = faces[fi][k:] + faces[fi][:k]
        split_faces.append([len(split_pos) + c for c in range(3)])
        split_pos += [positions[c] for c in corners]
    assert measure(pack_glb([(split_pos, split_faces)])) == measure(pack_glb([mesh]))


@SETTINGS
@given(meshes(), st.tuples(*[st.integers(-50, 50)] * 3))
def test_where_the_asset_is_placed_changes_nothing(mesh, offset):
    placed = pack_glb([mesh], nodes=[(0, offset)])
    assert measure(placed) == measure(pack_glb([mesh]))


@SETTINGS
@given(meshes())
def test_two_apart_copies_double_the_holes_and_keep_the_fraction(mesh):
    """Two copies placed apart, whether one mesh used twice or two meshes, are two of everything."""
    one = measure(pack_glb([mesh]))
    instanced = measure(pack_glb([mesh], nodes=[(0, (0, 0, 0)), (0, (100, 0, 0))]))
    copied = measure(pack_glb([mesh, mesh], nodes=[(0, (0, 0, 0)), (1, (100, 0, 0))]))
    assert instanced == copied
    if one["topology_note"] is None:
        assert copied == {**one, "boundary_loop_count": 2 * one["boundary_loop_count"]}
    else:
        assert copied == one


# --- the pure helpers -----------------------------------------------------------------------------


@SETTINGS
@given(st.integers(1, 10**8).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))))
def test_fraction_is_zero_only_for_no_open_edges_and_otherwise_close(args):
    n_open, n_edges = args
    exact = n_open / n_edges
    got = topology._fraction(n_open, n_edges)
    assert (got == 0.0) == (n_open == 0)
    assert 0.0 <= got <= 1.0
    if round(exact, 6):
        assert got == round(exact, 6)  # the published precision is unchanged where it was right
    else:
        assert abs(got - exact) <= 5e-6 * exact


@st.composite
def disjoint_cycles(draw):
    lengths = draw(st.lists(st.integers(3, 7), min_size=1, max_size=5))
    edges, base = [], 0
    for n in lengths:
        edges += [(base + i, base + (i + 1) % n) for i in range(n)]
        base += n
    return len(lengths), edges


@SETTINGS
@given(disjoint_cycles(), st.randoms(use_true_random=False))
def test_disjoint_cycles_count_once_each_in_any_order_or_direction(cycles, rnd):
    k, edges = cycles
    edges = [(b, a) if rnd.random() < 0.5 else (a, b) for a, b in edges]
    rnd.shuffle(edges)
    assert topology._boundary_loop_count(edges) == k


@SETTINGS
@given(
    st.lists(st.tuples(st.integers(0, 8), st.integers(0, 8)), max_size=20),
    st.randoms(use_true_random=False),
)
def test_loop_count_ignores_edge_order_and_direction(edges, rnd):
    shuffled = [(b, a) if rnd.random() < 0.5 else (a, b) for a, b in edges]
    rnd.shuffle(shuffled)
    count = topology._boundary_loop_count(edges)
    assert topology._boundary_loop_count(shuffled) == count
    assert (count == 0) == (not edges)
