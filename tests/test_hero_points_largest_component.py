"""Exact-value tests for `hero_points.largest_component` (#195).

`largest_component` links every pair of points within eps = eps_mult * (median distance to
the nearest neighbour) and keeps the largest linked group; a cloud under `min_size` points,
or one with no pair that close, comes back as it is. Its tests used two Gaussian blobs far
apart, so the nightly left 8 of its 40 mutants alive: the default eps_mult, the min_size
boundary and default, and the no-pair case could change with no test failing (the other
four are equivalent).

The points here sit on the x axis at whole or half units, so every distance, median and eps
is exact, and scipy's real k-d tree and graph code run on them.
"""

from __future__ import annotations

import numpy as np

from app import hero_points as hp


def _line(*xs: float) -> np.ndarray:
    return np.array([[x, 0.0, 0.0] for x in xs])


def _run(start: float, count: int) -> list[float]:
    """`count` points one unit apart from `start`."""
    return [start + i for i in range(count)]


def test_the_default_eps_is_six_nearest_neighbour_spacings():
    # 40 points then 20 points, each one unit apart, the runs 6.5 units apart: every
    # nearest neighbour is 1 away, so eps is 6 and the gap splits them (7 would join them).
    big, small = _run(0.0, 40), _run(45.5, 20)
    pts = _line(*big, *small)
    assert hp.largest_component(pts).tolist() == _line(*big).tolist()
    assert hp.largest_component(pts, eps_mult=6.5).tolist() == pts.tolist()  # the gap is <= eps


def test_the_larger_run_is_kept_wherever_it_sits():
    small, big = _run(0.0, 20), _run(30.0, 40)
    pts = _line(*small, *big)
    assert hp.largest_component(pts).tolist() == _line(*big).tolist()


def test_a_cloud_of_fifty_points_is_split_and_one_of_forty_nine_is_returned_as_it_is():
    fifty = _line(*_run(0.0, 30), *_run(40.0, 20))  # the runs 11 apart
    assert hp.largest_component(fifty).tolist() == _line(*_run(0.0, 30)).tolist()

    forty_nine = _line(*_run(0.0, 29), *_run(40.0, 20))
    assert hp.largest_component(forty_nine) is forty_nine

    # min_size is used as given
    assert hp.largest_component(fifty, min_size=51) is fifty
    assert hp.largest_component(forty_nine, min_size=49).tolist() == _line(*_run(0.0, 29)).tolist()


def test_a_cloud_with_no_pair_within_eps_is_returned_as_it_is_and_one_pair_is_kept():
    # 50 points two units apart: every nearest neighbour is 2 away, so at eps_mult 0.5 eps
    # is 1 and no pair is that close.
    spaced = _line(*(2.0 * i for i in range(50)))
    assert hp.largest_component(spaced, eps_mult=0.5) is spaced

    # The same with the first point moved to 1.5: its pair with the point at 2 is the one
    # pair within eps, so those two are the largest group (the rest are alone).
    one_pair = _line(1.5, *(2.0 * i for i in range(1, 50)))
    assert hp.largest_component(one_pair, eps_mult=0.5).tolist() == _line(1.5, 2.0).tolist()
