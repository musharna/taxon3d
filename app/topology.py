# app/topology.py
"""Per-mesh surface topology: is this asset an open sheet or a closed solid?

The corpus stores whatever each generator produced — nothing is hole-filled or repaired — so a
leaf may arrive as a single open lamina or as a thin closed solid depending only on which model
made it. That distinction is load-bearing downstream (per-side optical properties, shell elements,
leaf area, two-sided BSDFs) and was previously invisible: a user had to download the GLB and
recompute it. These metrics are descriptive ONLY. Nothing here gates admission, and no mesh is
modified.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

#: Every key this module promises, so a caller can build a table without a mesh in hand.
FIELDS = ("watertight", "open_edge_fraction", "boundary_loop_count", "topology_note")

_ABSENT = dict.fromkeys(FIELDS)


def _empty(note: str) -> dict:
    return {**_ABSENT, "topology_note": note}


def _fraction(n_open: int, n_edges: int) -> float:
    """`n_open / n_edges` to the published six decimals, except that a nonzero fraction never
    rounds to 0.0, which the dataset card defines as "no boundary at all".

    Three open edges in a six-million-edge mesh is 5e-7, which six decimals read as 0.0; such a
    fraction keeps six significant digits instead.
    """
    frac = n_open / n_edges
    return round(frac, 6) or float(f"{frac:.6g}")


def _roots(n: int, joins) -> list[int]:
    """Union-find over `n` items: each item's component root after joining every pair in `joins`."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in joins:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return [find(i) for i in range(n)]


def _boundary_loop_count(boundary_edges) -> int:
    """Number of holes, tracing the boundary as loops rather than as a blob of edges.

    A pinched boundary — one vertex where two holes meet, e.g. two faces removed from a cube that
    share a corner — leaves that vertex at boundary-degree 4, so edges that touch are not
    necessarily one hole. Each connected piece of the boundary is counted by how its edges meet:

    - Every vertex of even degree: the piece is closed curves, pinched or not, and counts its
      cycle rank, edges - vertices + 1, which is one per hole however many holes each touches.
      Splitting at every pinch instead read a hole touching two others as two holes (three
      diagonal holes in a sheet as four). A ring of four holes counts five: the fifth is the edge
      of the island they leave hanging by its corners.
    - Some vertex of odd degree: a non-manifold edge ends there (a fin on a closed solid, three
      faces on one edge), the curves are not closed, and each run of edges joined through
      vertices of degree 2 counts as one.
    """
    edges = [(int(a), int(b)) for a, b in boundary_edges]
    if not edges:
        return 0

    incident: dict[int, list[int]] = {}
    for idx, (a, b) in enumerate(edges):
        incident.setdefault(a, []).append(idx)
        incident.setdefault(b, []).append(idx)

    piece = _roots(len(edges), ((ids[0], i) for ids in incident.values() for i in ids[1:]))
    run = _roots(len(edges), (ids for ids in incident.values() if len(ids) == 2))

    n_edges: Counter[int] = Counter(piece)
    n_vertices: Counter[int] = Counter()
    open_curve: set[int] = set()
    for ids in incident.values():
        p = piece[ids[0]]
        n_vertices[p] += 1
        if len(ids) % 2:
            open_curve.add(p)

    runs = {p: set() for p in open_curve}
    for i, p in enumerate(piece):
        if p in runs:
            runs[p].add(run[i])

    return sum(len(runs[p]) if p in runs else n_edges[p] - n_vertices[p] + 1 for p in n_edges)


def mesh_topology(path: str) -> dict:
    """Return surface-topology metrics for one GLB, measured on the asset as its nodes place it.

    Never raises on a bad asset: a corpus that admits whatever a generator emitted contains
    unreadable and degenerate files, and one of them must not abort an export of 292 meshes. The
    failure is recorded in `topology_note` rather than swallowed, so it stays visible in the table.
    """
    import trimesh  # local import: heavy, and this module is imported by export tooling

    try:
        loaded = trimesh.load(path, force="scene")
    except Exception as exc:  # noqa: BLE001 - the reason ships in the row
        return _empty(f"unreadable: {type(exc).__name__}: {exc}")

    # Index validity first, per geometry: trimesh loads an index past the vertex buffer without
    # complaint and only `merge_vertices` raises on it, and after `concatenate` offsets the next
    # geometry's indices such an index would silently land on ANOTHER mesh's vertex instead.
    stored = list(loaded.geometry.values()) if hasattr(loaded, "geometry") else [loaded]
    for g in stored:
        if isinstance(g, trimesh.Trimesh) and len(g.faces):
            top = int(np.asarray(g.faces).max())
            if top >= len(g.vertices):
                return _empty(
                    f"unreadable: face index {top} out of range for {len(g.vertices)} vertices"
                )

    # Measure the asset as it is placed, not as it is stored. Each glTF mesh has its own local
    # frame, so two leaves modelled at the origin and placed apart by their nodes coincide in
    # local coordinates, and merging by position below glued them into one closed solid; a mesh
    # used by two nodes is two leaves. `dump` bakes every node's transform into a copy.
    geoms = loaded.dump() if hasattr(loaded, "dump") else stored
    meshes = [g for g in geoms if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if not meshes:
        # `force="mesh"` would silently DROP PointCloud geometry and report this as empty; capture
        # scans are point clouds and have no edges to describe (C-prime dry run, 2026-09-07).
        # glTF LINES load as a Path3D, which has vertices too, but a polyline is not a scan.
        points = sum(
            len(g.vertices) for g in geoms if isinstance(g, (trimesh.PointCloud, trimesh.Trimesh))
        )
        if points:
            return _empty("point_cloud")
        lines = sum(len(getattr(g, "vertices", ())) for g in geoms)
        return _empty("lines" if lines else "empty")

    mesh = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]

    # MUST merge first, and MUST merge across UV/normal splits. glTF stores attributes per
    # face-vertex, so exporters routinely split every vertex; on an unmerged mesh every edge is
    # used once and a watertight solid reads as 100% open. trimesh's default keeps vertices that
    # share a position but differ in UV or normal SEPARATE, which is every texture seam — measured
    # on 18 of 24 sampled corpus meshes, taking watertight assets up to 0.29 open-edge fraction.
    # A seam is a texturing artifact, not a hole, so topology merges on position alone.
    mesh = mesh.copy()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)

    # A face whose corners are the same vertex (a zero-area sliver, once merged by position) has
    # a self-edge (a, a) "used once", which read as a hole in a closed box, and uses its real edge
    # (a, b) twice, which hid a true boundary there. It is a point or a segment, not a surface.
    f = mesh.faces
    collapsed = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    if collapsed.any():
        mesh.update_faces(~collapsed)

    edges = np.sort(np.asarray(mesh.edges), axis=1)
    if not len(edges):
        return _empty("no_edges")
    # One int64 key per edge: a 1-D unique sorts a 6M-edge mesh in about a second, where the row-
    # wise `np.unique(axis=0)` takes over ten (and a Counter of tuples ~20 s and 2.5 GB).
    n = np.int64(len(mesh.vertices))
    keys, uses = np.unique(edges[:, 0] * n + edges[:, 1], return_counts=True)
    open_keys = keys[uses == 1]
    boundary = np.column_stack([open_keys // n, open_keys % n])

    return {
        "watertight": bool(mesh.is_watertight),
        "open_edge_fraction": _fraction(len(boundary), len(keys)),
        "boundary_loop_count": _boundary_loop_count(boundary),
        "topology_note": None,
    }
