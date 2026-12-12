"""Exact-value tests for `hero_points.remove_outliers` (#195).

`remove_outliers` runs up to `passes` rounds of statistical outlier removal: each point's
mean distance to its `k` nearest neighbours (the k-d tree's query for k + 1, less the point
itself), and a point is kept when that is at most mean + ratio * std. A round stops the loop
early when the cloud is too small to query (`len <= k + 1`) or nothing is dropped. Its one
test asked that a far point among 500 be gone, so the nightly left 12 of its 28 mutants
alive: all three defaults, the size boundary, the neighbour count, the self column, `<=`,
the `ratio * std` term and the early stop could change with no test failing.

Most tests here replace the k-d tree with a stand-in that logs what it was built on and
asked, and answers each point [x, 0, 0] with neighbour distances whose mean is exactly x
(the first neighbour at k*x, the rest at 0, after the point itself at 0). Each point's mean
distance is then its x, so every threshold is a sum of fractions worked out in the test. One
test runs scipy's real tree on a unit cube.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.spatial

from app import hero_points as hp


class Trees:
    """Stands in for `scipy.spatial.cKDTree`, logging every build and query."""

    def __init__(self):
        self.calls: list[tuple] = []

    def build(self, data):
        self.calls.append(("cKDTree", data[:, 0].tolist()))
        return self

    def query(self, x, k):
        self.calls.append(("query", x[:, 0].tolist(), k))
        d = np.zeros((len(x), k))
        d[:, 1] = x[:, 0] * (k - 1)  # mean over the k - 1 neighbours is exactly x
        return d, np.zeros((len(x), k), dtype=int)


@pytest.fixture
def trees(monkeypatch) -> Trees:
    t = Trees()
    monkeypatch.setattr(scipy.spatial, "cKDTree", t.build)
    return t


def _points(xs: list[float]) -> np.ndarray:
    return np.array([[x, 0.0, 0.0] for x in xs])


# Sixteen points at 1, then 3, 4 and 1000 among them.
#   round 1, 19 points: mean 1023/19 ~ 53.8, std ~ 223: the cut is ~ 611 and drops 1000.
#   round 2, 18 points: mean 23/18, std sqrt(209)/18: the cut is ~ 3.29 and drops 4 (at
#     ratio 3.5 it would be ~ 4.09 and keep it; with ratio / std it would be ~ 4.39).
#   a third round, 17 points: mean 19/17, std 8/17: the cut is 39/17 ~ 2.29 and would drop 3.
CASCADE = [1.0] * 8 + [3.0, 1000.0, 4.0] + [1.0] * 8
AFTER_ONE = [1.0] * 8 + [3.0, 4.0] + [1.0] * 8
AFTER_TWO = [1.0] * 8 + [3.0] + [1.0] * 8


def test_the_defaults_are_twelve_neighbours_two_and_a_half_sigma_and_two_rounds(trees):
    out = hp.remove_outliers(_points(CASCADE))
    assert trees.calls == [
        ("cKDTree", CASCADE),
        ("query", CASCADE, 13),  # twelve neighbours and the point itself
        ("cKDTree", AFTER_ONE),
        ("query", AFTER_ONE, 13),
    ]
    assert out.tolist() == _points(AFTER_TWO).tolist()  # in their order; a third round is not run


def test_k_ratio_and_passes_are_used_as_given(trees):
    out = hp.remove_outliers(_points(CASCADE), k=5, ratio=2.5, passes=3)
    assert [c[2] for c in trees.calls if c[0] == "query"] == [6, 6, 6]
    assert out.tolist() == _points([1.0] * 16).tolist()

    trees.calls.clear()
    out = hp.remove_outliers(_points(CASCADE), ratio=3.5)  # round 2 keeps 4: nothing more
    assert trees.calls == [
        ("cKDTree", CASCADE),
        ("query", CASCADE, 13),
        ("cKDTree", AFTER_ONE),
        ("query", AFTER_ONE, 13),
    ]
    assert out.tolist() == _points(AFTER_ONE).tolist()

    trees.calls.clear()
    assert hp.remove_outliers(_points(CASCADE), passes=1).tolist() == _points(AFTER_ONE).tolist()
    assert len(trees.calls) == 2


def test_a_cloud_of_k_plus_one_points_is_returned_as_it_is_and_one_more_is_cleaned(trees):
    # With k = 2: one point at 4 among two at 1 sits sqrt(2) sigma out, one at 5 among
    # three at 1 sqrt(3) sigma out; at ratio 1 a round drops either.
    three = _points([1.0, 4.0, 1.0])
    assert hp.remove_outliers(three, k=2, ratio=1.0) is three  # too small to query
    assert trees.calls == []

    out = hp.remove_outliers(_points([1.0, 1.0, 5.0, 1.0]), k=2, ratio=1.0)
    assert out.tolist() == _points([1.0, 1.0, 1.0]).tolist()
    # the round that dropped 5 left three points, too few for another
    assert trees.calls == [("cKDTree", [1.0, 1.0, 5.0, 1.0]), ("query", [1.0, 1.0, 5.0, 1.0], 3)]


def test_a_round_that_drops_nothing_ends_the_loop_and_returns_the_cloud(trees):
    # mean 2 and std 1 exactly, so the cut at ratio 1 is 3.0 and the points at 3 sit on it:
    # kept, because a point is dropped only past the cut
    pts = _points([1.0, 3.0, 1.0, 3.0, 1.0, 3.0])
    assert hp.remove_outliers(pts, k=3, ratio=1.0) is pts
    assert trees.calls == [("cKDTree", pts[:, 0].tolist()), ("query", pts[:, 0].tolist(), 4)]


def test_scipy_s_tree_on_a_unit_cube_and_a_far_point():
    # Every corner's three nearest corners are 1 away, so all eight mean distances are 1.0:
    # the spread is 0 and the cut is 1.0, which keeps them all.
    cube = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
    assert hp.remove_outliers(cube, k=3) is cube

    # One far point among eight equal mean distances is sqrt(8) ~ 2.83 sigma out: dropped,
    # and the cube that is left drops nothing.
    with_far = np.vstack([cube[:4], [[50.0, 50.0, 50.0]], cube[4:]])
    assert hp.remove_outliers(with_far, k=3).tolist() == cube.tolist()
