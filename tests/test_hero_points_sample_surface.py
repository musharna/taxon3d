"""Exact-value tests for `hero_points.sample_surface` (#195).

`sample_surface` draws `n` points over a mesh: a triangle per point, chosen with probability
proportional to its area, then a point in that triangle from two uniform numbers u, v, with
u + v > 1 folded back inside (u, v -> 1 - u, 1 - v). Its test checked that 1000 points on a
unit square stayed in the square, so the nightly left 16 of its 54 mutants alive: the
default seed, the area weights handed to the draw, how many triangles are drawn, the fold's
boundary, the barycentric formula and the degenerate-mesh refusal could change with no test
failing.

Here the generator is replaced by a scripted stand-in that records how it was made and
called and hands back chosen triangles and chosen u, v, so every output point can be worked
out by hand; the refusal runs on numpy's real generator.
"""

from __future__ import annotations

import numpy as np
import pytest

from app import hero_points as hp

# Two triangles, neither touching the origin. T0 = (1,0,0) (3,0,0) (1,4,0): legs 2 and 4,
# area 4. T1 = (0,0,1) (0,6,1) (0,0,5): legs 6 and 4, area 12. So the draw's weights are
# exactly 4/16 and 12/16.
POSITIONS = np.array(
    [
        [1.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [1.0, 4.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 6.0, 1.0],
        [0.0, 0.0, 5.0],
    ]
)
TRIANGLES = np.array([[0, 1, 2], [3, 4, 5]])


class ScriptedRng:
    """Stands in for `np.random.default_rng`: logs every call, returns what it is told."""

    def __init__(self, pick: list[int], us: list[float], vs: list[float]):
        self.calls: list[tuple] = []
        self._pick, self._draws = pick, [us, vs]

    def make(self, *args, **kwargs):
        self.calls.append(("default_rng", args, kwargs))
        return self

    def choice(self, *args, **kwargs):
        logged = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in kwargs.items()}
        self.calls.append(("choice", args, logged))
        return np.array(self._pick)

    def random(self, *args, **kwargs):
        self.calls.append(("random", args, kwargs))
        return np.array(self._draws.pop(0), dtype=float)


def _scripted(monkeypatch, pick, us, vs) -> ScriptedRng:
    rng = ScriptedRng(pick, us, vs)
    monkeypatch.setattr(np.random, "default_rng", rng.make)
    return rng


def test_each_point_is_its_drawn_triangle_at_its_drawn_u_v_and_the_draw_is_area_weighted(
    monkeypatch,
):
    # u + v: 0.5 (kept), exactly 1.0 (kept: only a sum above 1 is folded), 1.25 (folded to
    # u = 0.25, v = 0.5) and 0.625 (kept)
    rng = _scripted(
        monkeypatch, pick=[1, 0, 1, 1], us=[0.25, 0.75, 0.75, 0.5], vs=[0.25, 0.25, 0.5, 0.125]
    )
    out = hp.sample_surface(POSITIONS, TRIANGLES, n=4)
    assert rng.calls == [
        ("default_rng", (3,), {}),  # the default seed
        ("choice", (2,), {"size": 4, "p": [0.25, 0.75]}),
        ("random", (4,), {}),
        ("random", (4,), {}),
    ]
    assert out.dtype == np.float64
    assert out.tolist() == [
        [0.0, 1.5, 2.0],  # T1: a + 0.25 (b - a) + 0.25 (c - a)
        [2.5, 1.0, 0.0],  # T0: a + 0.75 (b - a) + 0.25 (c - a), on the edge b-c
        [0.0, 1.5, 3.0],  # T1 folded: a + 0.25 (b - a) + 0.5 (c - a)
        [0.0, 3.0, 1.5],  # T1: a + 0.5 (b - a) + 0.125 (c - a)
    ]


def test_the_seed_and_n_are_handed_to_the_generator(monkeypatch):
    rng = _scripted(monkeypatch, pick=[0, 0], us=[0.0, 0.5], vs=[0.0, 0.5])
    out = hp.sample_surface(POSITIONS, TRIANGLES, n=2, seed=11)
    assert rng.calls == [
        ("default_rng", (11,), {}),
        ("choice", (2,), {"size": 2, "p": [0.25, 0.75]}),
        ("random", (2,), {}),
        ("random", (2,), {}),
    ]
    assert out.tolist() == [[1.0, 0.0, 0.0], [2.0, 2.0, 0.0]]  # T0's corner a, and b-c's midpoint


def test_a_triangle_with_no_area_gets_no_weight(monkeypatch):
    # a third triangle, its corners on one line (and away from the origin): area 0
    positions = np.vstack([POSITIONS, [[5.0, 5.0, 5.0], [6.0, 6.0, 6.0], [8.0, 8.0, 8.0]]])
    triangles = np.vstack([TRIANGLES, [[6, 7, 8]]])
    rng = _scripted(monkeypatch, pick=[1], us=[0.0], vs=[0.0])
    assert hp.sample_surface(positions, triangles, n=1).tolist() == [[0.0, 0.0, 1.0]]
    assert rng.calls[1] == ("choice", (3,), {"size": 1, "p": [0.25, 0.75, 0.0]})


@pytest.mark.parametrize(
    "triangles",
    [
        np.array([[0, 0, 0]]),  # one corner three times
        np.array([[0, 1, 1], [3, 3, 4]]),  # two corners the same
        np.array([[0, 1, 0], [4, 4, 4]]),
    ],
)
def test_a_mesh_with_no_surface_area_is_refused_and_one_with_area_is_sampled(triangles):
    # numpy's real generator: a refusal that reached the draw would fail there instead
    out = hp.sample_surface(POSITIONS, TRIANGLES, n=200, seed=5)
    assert out.shape == (200, 3)
    on_t0 = out[:, 2] == 0.0  # T0 lies in z = 0, T1 in x = 0
    assert on_t0.any() and (out[~on_t0, 0] == 0.0).all()

    with pytest.raises(ValueError) as refused:
        hp.sample_surface(POSITIONS, triangles, n=200, seed=5)
    assert type(refused.value) is ValueError
    assert str(refused.value) == "degenerate mesh (zero surface area)"
