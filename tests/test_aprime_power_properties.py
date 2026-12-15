# tests/test_aprime_power_properties.py
"""Hypothesis properties of the Study A′ power simulation (scripts/paper/aprime_power.py).

Each test states an invariant the module documents and lets Hypothesis look for an input that
breaks it: the simulated effect keeps the sign of the requested delta, a trial always returns a
p-value in [0, 1], power is a share of the simulations, the solve returns the smallest grid point
reaching the target whatever the grid order, and cost scales per voter. Every test is
derandomized, bounded and writes no example database, so a run is the same run every time.
"""

from __future__ import annotations

import math
from unittest import mock

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scripts.paper import aprime_power as ap

# Constant-but-unequal arms are the t = +inf case; scipy warns about the zero variance it
# divides by, and the module answers with p = 0, which is what these tests check.
pytestmark = pytest.mark.filterwarnings("ignore:Precision loss:RuntimeWarning")

SETTINGS = settings(derandomize=True, database=None, deadline=None, max_examples=60)

# A valid (p_bot, delta): p_bot inside (0, ceiling) and the visual rate p_bot + delta above 0.
# The visual rate may overshoot 1; the ceiling clamps it.
p_bots = st.floats(min_value=1e-6, max_value=ap.P_CEILING - 1e-6)
p_visuals = st.floats(min_value=1e-6, max_value=1.5)
sds = st.floats(min_value=0.0, max_value=2.0)


def _expected_visual_rate(p_bot: float, delta: float) -> float:
    return min(p_bot + delta, ap.P_CEILING) if delta > 0 else p_bot + delta


@SETTINGS
@given(p_bot=p_bots, p_vis=p_visuals)
def test_without_random_intercepts_the_gap_is_the_clamped_delta(p_bot, p_vis):
    """With sd_voter = sd_pair = 0 nothing attenuates the effect, so the marginal gap is exactly
    the requested difference in rates, after the ceiling."""
    delta = p_vis - p_bot
    g = ap.realized_gap(p_bot, delta, sd_voter=0.0, sd_pair=0.0, n=4)
    assert g == pytest.approx(_expected_visual_rate(p_bot, delta) - p_bot, abs=1e-9)


@SETTINGS
@given(p_bot=p_bots, p_vis=p_visuals, sd_voter=sds, sd_pair=sds, seed=st.integers(0, 2**32 - 1))
def test_random_intercepts_never_reverse_the_effect(p_bot, p_vis, sd_voter, sd_pair, seed):
    """Attenuation shrinks the marginal gap; it can never flip its sign."""
    delta = p_vis - p_bot
    g = ap.realized_gap(p_bot, delta, sd_voter=sd_voter, sd_pair=sd_pair, seed=seed, n=256)
    if delta > 0:
        assert g >= 0.0
    elif delta < 0:
        assert g <= 0.0
    else:
        assert g == 0.0


bad_p_bots = st.one_of(
    st.floats(max_value=0.0, allow_nan=False),
    st.floats(min_value=1.0, allow_nan=False),
    st.just(math.nan),
)


@SETTINGS
@given(p_bot=bad_p_bots, delta=st.floats(min_value=-1.0, max_value=1.0))
def test_a_baseline_that_is_not_a_probability_is_a_value_error(p_bot, delta):
    with pytest.raises(ValueError, match="p_bot"):
        ap.realized_gap(p_bot, delta, n=4)


@SETTINGS
@given(p_bot=p_bots, excess=st.floats(min_value=0.0, max_value=2.0))
def test_a_visual_rate_at_or_below_zero_is_a_value_error(p_bot, excess):
    with pytest.raises(ValueError, match="delta"):
        ap.realized_gap(p_bot, -p_bot - excess, n=4)


@SETTINGS
@given(
    n_voters=st.integers(0, 14),
    p_bot=p_bots,
    p_vis=p_visuals,
    sd_voter=sds,
    sd_pair=sds,
    mixed_frac=st.floats(min_value=0.0, max_value=1.0),
    n_pairs=st.integers(1, 20),
    ballots=st.one_of(st.none(), st.integers(0, 6)),
    seed=st.integers(0, 2**32 - 1),
)
def test_a_trial_always_returns_a_p_value(
    n_voters, p_bot, p_vis, sd_voter, sd_pair, mixed_frac, n_pairs, ballots, seed
):
    """Degenerate waves (no voters, no mixed ballots, one ballot each, constant arms) included:
    the result is a number in [0, 1], never NaN."""
    p = ap.simulate_trial(
        n_voters,
        p_bot,
        p_vis - p_bot,
        rng=np.random.default_rng(seed),
        sd_voter=sd_voter,
        sd_pair=sd_pair,
        mixed_frac=mixed_frac,
        n_pairs=n_pairs,
        ballots_per_voter=ballots,
    )
    assert 0.0 <= p <= 1.0


@SETTINGS
@given(n_voters=st.integers(0, 3), seed=st.integers(0, 2**32 - 1))
def test_fewer_than_two_voters_per_arm_is_untestable(n_voters, seed):
    """With criterion split evenly, under four voters one arm has fewer than two: p is 1.0."""
    assert ap.simulate_trial(n_voters, 0.35, 0.5, rng=np.random.default_rng(seed)) == 1.0


@SETTINGS
@given(n_voters=st.integers(0, 200), cap=st.integers(1, 200), seed=st.integers(0, 2**32 - 1))
def test_drawn_ballot_counts_come_from_wave2_and_respect_the_cap(n_voters, cap, seed):
    sizes = ap.draw_voters(n_voters, cap, np.random.default_rng(seed))
    assert sizes.shape == (n_voters,)
    assert sizes.dtype.kind == "i"
    allowed = {min(s, cap) for s in ap.WAVE2_CLUSTER_SIZES}
    assert set(sizes.tolist()) <= allowed


@SETTINGS
@given(n_sims=st.integers(1, 6), n_voters=st.integers(0, 12), seed=st.integers(0, 2**16))
def test_power_is_a_share_of_the_simulations(n_sims, n_voters, seed):
    pw = ap.power(n_voters, 0.35, 0.2, n_sims=n_sims, seed=seed, ballots_per_voter=3)
    assert 0.0 <= pw <= 1.0
    assert (pw * n_sims) == pytest.approx(round(pw * n_sims))


@SETTINGS
@given(n_sims=st.integers(max_value=0))
def test_power_needs_at_least_one_simulation(n_sims):
    with pytest.raises(ValueError, match="n_sims"):
        ap.power(10, 0.35, 0.1, n_sims=n_sims)


grids = st.lists(st.integers(1, 1000), min_size=1, max_size=8)


@SETTINGS
@given(
    grid=grids,
    shape=st.dictionaries(st.integers(1, 1000), st.floats(0.0, 1.0)),
    target=st.floats(0.0, 1.0),
    data=st.data(),
)
def test_solve_returns_the_smallest_point_reaching_target_in_any_grid_order(
    grid, shape, target, data
):
    """Power is stubbed with an arbitrary (not necessarily monotone) function of the voter
    count, so the property is the search itself: the smallest grid point whose power reaches
    the target, else the largest point and its power — the same for every ordering."""

    def fake_power(n, *a, **k):
        return shape.get(n, (n % 97) / 96)

    with mock.patch.object(ap, "power", fake_power):
        got = ap.solve_voters(0.35, 0.1, grid=tuple(grid), target=target)
        shuffled = data.draw(st.permutations(grid))
        assert ap.solve_voters(0.35, 0.1, grid=tuple(shuffled), target=target) == got

    reaching = sorted(n for n in grid if fake_power(n) >= target)
    if reaching:
        assert got == (reaching[0], fake_power(reaching[0]))
    else:
        assert got == (max(grid), fake_power(max(grid)))


@SETTINGS
@given(grid=st.lists(st.integers(1, 1000), max_size=8))
def test_power_curve_is_one_point_per_grid_entry_in_order(grid):
    with mock.patch.object(ap, "power", lambda n, *a, **k: n / 1000):
        pts = ap.power_curve(0.35, 0.1, grid=tuple(grid))
    assert [n for n, _ in pts] == grid
    assert [p for _, p in pts] == [n / 1000 for n in grid]


@SETTINGS
@given(a=st.integers(0, 10_000), b=st.integers(0, 10_000))
def test_cost_is_linear_in_voters_at_the_wave2_rate(a, b):
    assert ap.cost_for(a + b) == pytest.approx(ap.cost_for(a) + ap.cost_for(b))
    assert ap.cost_for(a) == pytest.approx(a * ap.WAVE2_COST_USD / ap.WAVE2_APPROVED)
    assert ap.cost_for(ap.WAVE2_APPROVED) == pytest.approx(ap.WAVE2_COST_USD)
