"""Exact-value tests for `hero_points.prepare_cloud` (#195).

`prepare_cloud` is the bake's pipeline: surface-sample a mesh (or take a scan's points as
they are), optionally keep its largest component and crop its base, strip outliers, cap the
count with a seeded draw, normalize and round. Its two tests asked only for a capped,
unit-sized list of 3-lists, so the nightly left 28 of its 55 mutants alive: every default,
the seed and count handed to the sampler, the eps handed to `largest_component`, the whole
crop step, the cap's seed, `>` vs `>=` and `replace=False`, and the rounding could change
with no test failing.

The steps are module functions with tests of their own, so here they are replaced by
recorders that log the exact call (arguments by name, arrays by which step made them) and
hand back an array of their own: each test compares the whole log and the whole returned
list. The draw, `normalize` and `np.round` run for real on points small enough to work out
by hand (the cap's tests make `normalize` the identity, so a drawn row reads as its index);
one test runs the pipeline with no stand-ins at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from app import hero_points as hp

POSITIONS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
TRIANGLES = np.array([[0, 1, 2]])

# What the stand-in `remove_outliers` returns unless a test says otherwise. Its bbox runs from
# (0, 0, 0) to (6, 2, 1), so the centre is (3, 1, 0.5) and the largest half-extent 3:
# normalized it is (-1, -1/3, -1/6), (1, 1/3, 1/6) and the origin, whose thirds and sixths
# round differently at every number of decimals.
CLEANED = np.array([[0.0, 0.0, 0.0], [6.0, 2.0, 1.0], [3.0, 1.0, 0.5]])
CLEANED_3DP = [[-1.0, -0.333, -0.167], [1.0, 0.333, 0.167], [0.0, 0.0, 0.0]]


class Pipeline:
    """Stand-ins for the four steps, each logging its call and returning its own array."""

    def __init__(self, monkeypatch, cleaned=CLEANED):
        self.calls: list[tuple] = []
        self.cleaned = cleaned
        self.made = {
            "sampled": np.array([[1.0, 1.0, 1.0]]),
            "largest": np.array([[2.0, 2.0, 2.0]]),
            "cropped": np.array([[3.0, 3.0, 3.0]]),
        }
        self.names = {id(POSITIONS): "positions", id(TRIANGLES): "triangles"}
        self.names.update({id(a): k for k, a in self.made.items()})
        for step, returns in (
            ("sample_surface", "sampled"),
            ("largest_component", "largest"),
            ("crop_base", "cropped"),
            ("remove_outliers", None),
        ):
            monkeypatch.setattr(hp, step, self._recorder(step, returns))

    def _name(self, value):
        if isinstance(value, np.ndarray):
            return self.names.get(id(value), "an unknown array")
        return value

    def _recorder(self, step, returns):
        def record(*args, **kwargs):
            self.calls.append(
                (
                    step,
                    tuple(self._name(a) for a in args),
                    {k: self._name(v) for k, v in kwargs.items()},
                )
            )
            return self.cleaned if returns is None else self.made[returns]

        return record


# ------------------------------------------------------------------ which steps run, with what


def test_a_mesh_with_every_default_is_sampled_then_cleaned_and_rounded_to_3dp(monkeypatch):
    pipe = Pipeline(monkeypatch)
    cloud = hp.prepare_cloud(POSITIONS, TRIANGLES)
    assert pipe.calls == [
        ("sample_surface", ("positions", "triangles", 6000, 3), {}),
        ("remove_outliers", ("sampled",), {}),
    ]
    assert cloud == CLEANED_3DP
    assert all(type(v) is float for p in cloud for v in p)  # JSON-ready, not numpy scalars


def test_a_scan_is_taken_as_its_own_points_and_not_sampled(monkeypatch):
    pipe = Pipeline(monkeypatch)
    cloud = hp.prepare_cloud(POSITIONS, None)
    assert pipe.calls == [("remove_outliers", ("positions",), {})]
    assert cloud == CLEANED_3DP


def test_the_sample_count_and_seed_given_reach_the_sampler(monkeypatch):
    pipe = Pipeline(monkeypatch)
    cloud = hp.prepare_cloud(POSITIONS, TRIANGLES, n=14000, seed=7)
    assert pipe.calls == [
        ("sample_surface", ("positions", "triangles", 14000, 7), {}),
        ("remove_outliers", ("sampled",), {}),
    ]
    assert cloud == CLEANED_3DP


def test_isolate_and_crop_run_in_order_with_the_values_given(monkeypatch):
    # the fungi bake's call (scripts/bake_hero_points.py)
    pipe = Pipeline(monkeypatch)
    cloud = hp.prepare_cloud(
        POSITIONS,
        TRIANGLES,
        n=14000,
        isolate_main=True,
        isolate_eps_mult=3.0,
        crop_base_frac=0.15,
    )
    assert pipe.calls == [
        ("sample_surface", ("positions", "triangles", 14000, 3), {}),
        ("largest_component", ("sampled",), {"eps_mult": 3.0}),
        ("crop_base", ("largest", 0.15), {}),
        ("remove_outliers", ("cropped",), {}),
    ]
    assert cloud == CLEANED_3DP


def test_isolate_alone_uses_an_eps_of_six_spacings_and_crops_nothing(monkeypatch):
    pipe = Pipeline(monkeypatch)
    cloud = hp.prepare_cloud(POSITIONS, None, isolate_main=True)
    assert pipe.calls == [
        ("largest_component", ("positions",), {"eps_mult": 6.0}),
        ("remove_outliers", ("largest",), {}),
    ]
    assert cloud == CLEANED_3DP


@pytest.mark.parametrize("frac", [0.5, 1.0, 1.5])
def test_any_positive_crop_fraction_crops(monkeypatch, frac):
    pipe = Pipeline(monkeypatch)
    cloud = hp.prepare_cloud(POSITIONS, None, crop_base_frac=frac)
    assert pipe.calls == [
        ("crop_base", ("positions", frac), {}),
        ("remove_outliers", ("cropped",), {}),
    ]
    assert cloud == CLEANED_3DP


@pytest.mark.parametrize("frac", [0.0, -0.25])
def test_a_crop_fraction_of_zero_or_less_does_not_crop(monkeypatch, frac):
    pipe = Pipeline(monkeypatch)
    cloud = hp.prepare_cloud(POSITIONS, None, crop_base_frac=frac)
    assert pipe.calls == [("remove_outliers", ("positions",), {})]
    assert cloud == CLEANED_3DP
    # positive control in the same test: a fraction just above zero does crop
    pipe.calls.clear()
    hp.prepare_cloud(POSITIONS, None, crop_base_frac=0.01)
    assert pipe.calls == [
        ("crop_base", ("positions", 0.01), {}),
        ("remove_outliers", ("cropped",), {}),
    ]


# ------------------------------------------------------------------ rounding


@pytest.mark.parametrize(
    ("decimals", "expected"),
    [
        (0, [[-1.0, -0.0, -0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        (1, [[-1.0, -0.3, -0.2], [1.0, 0.3, 0.2], [0.0, 0.0, 0.0]]),
        (4, [[-1.0, -0.3333, -0.1667], [1.0, 0.3333, 0.1667], [0.0, 0.0, 0.0]]),
    ],
)
def test_the_cloud_is_rounded_to_the_decimals_given(monkeypatch, decimals, expected):
    Pipeline(monkeypatch)
    assert hp.prepare_cloud(POSITIONS, None, decimals=decimals) == expected


# ------------------------------------------------------------------ the cap


# In the cap's tests `normalize` is the identity too, so each point comes back as the row it
# was drawn from: row i is (i, 10 + i, 20 + i).
def _rows(count):
    return np.array([[float(i), 10.0 + i, 20.0 + i] for i in range(count)])


def _drawn(cloud):
    assert all(p == [p[0], 10.0 + p[0], 20.0 + p[0]] for p in cloud), cloud
    return [int(p[0]) for p in cloud]


@pytest.fixture
def unscaled(monkeypatch):
    monkeypatch.setattr(hp, "normalize", lambda pts: pts)


def test_a_cloud_over_the_target_is_cut_to_a_seeded_draw_without_repeats(monkeypatch, unscaled):
    # The bake's JSON is committed (promote, don't recompute), so a seed must always draw the
    # same rows: these are numpy's default_rng(seed + 1).choice(7, 5, replace=False) for
    # seeds 3 (the default) and 8, written out. No row is drawn twice; they are in draw order.
    Pipeline(monkeypatch, cleaned=_rows(7))
    assert _drawn(hp.prepare_cloud(POSITIONS, None, target=5)) == [3, 4, 2, 5, 6]
    assert _drawn(hp.prepare_cloud(POSITIONS, None, target=5, seed=8)) == [1, 3, 0, 4, 5]


def test_a_cloud_at_or_under_the_target_is_kept_whole_and_in_order(monkeypatch, unscaled):
    Pipeline(monkeypatch, cleaned=_rows(7))
    assert _drawn(hp.prepare_cloud(POSITIONS, None, target=7)) == [0, 1, 2, 3, 4, 5, 6]
    assert _drawn(hp.prepare_cloud(POSITIONS, None, target=8)) == [0, 1, 2, 3, 4, 5, 6]
    # positive control: one under the length is cut, to the default seed's draw
    assert _drawn(hp.prepare_cloud(POSITIONS, None, target=6)) == [3, 5, 4, 2, 1, 6]


def test_the_default_target_is_5000_points(monkeypatch, unscaled):
    Pipeline(monkeypatch, cleaned=_rows(5001))
    drawn = _drawn(hp.prepare_cloud(POSITIONS, None))
    assert len(drawn) == 5000
    assert len(set(drawn)) == 5000  # no row drawn twice
    # positive control: 5000 rows are not cut, and keep their order
    Pipeline(monkeypatch, cleaned=_rows(5000))
    assert _drawn(hp.prepare_cloud(POSITIONS, None)) == list(range(5000))


# ------------------------------------------------------------------ no stand-ins


def test_a_cube_scan_comes_back_as_the_unit_cube_corners_in_order():
    # Eight points are too few for the outlier pass (k=12) to judge, so they are all kept; the
    # cube [2, 4]^3 is centred on (3, 3, 3) with half-extent 1, so each corner maps to +-1.
    corners = np.array([[x, y, z] for x in (2.0, 4.0) for y in (2.0, 4.0) for z in (2.0, 4.0)])
    assert hp.prepare_cloud(corners, None) == [
        [x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)
    ]
