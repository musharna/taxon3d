# tests/test_aprime_voter_sd_properties.py
"""Hypothesis properties of scripts/paper/aprime_voter_sd.py.

The estimator is a function of per-voter sums, so it must not care what a voter is called, in
what order the ballots arrive, or which side of the screen was called "A". It must never
return NaN or a negative SD, and a voter below the ballot cut must not move it. The bound must
be a grid value strictly inside the grid, or a ValueError. The data loader's prediction must be
the Bradley-Terry probability of the strengths it is handed. Everything is derandomized and
in-memory; `_load` gets a fake session and a fake fitter.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scripts.paper import aprime_voter_sd as mod
from scripts.paper.aprime_voter_sd import MIN_BALLOTS, estimate_sd_voter, upper_bound_sd


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(150)
SLOW = _settings(25)

_prob = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)


@st.composite
def panels(draw, min_voters=1, max_voters=8, max_ballots=25):
    """A ballot panel in which at least one voter clears the default cut."""
    n_voters = draw(st.integers(min_voters, max_voters))
    counts = draw(st.lists(st.integers(1, max_ballots), min_size=n_voters, max_size=n_voters))
    counts[0] = max(counts[0], MIN_BALLOTS)
    voter = np.repeat(np.arange(n_voters), counts)
    n = voter.size
    p = np.array(draw(st.lists(_prob, min_size=n, max_size=n)))
    y = np.array(draw(st.lists(st.sampled_from([0.0, 1.0]), min_size=n, max_size=n)))
    return voter, p, y


@FAST
@given(panels())
def test_estimate_is_finite_and_non_negative(panel):
    sd = estimate_sd_voter(*panel)
    assert np.isfinite(sd) and sd >= 0.0


@FAST
@given(panels(), st.randoms(use_true_random=False))
def test_estimate_ignores_ballot_order(panel, rnd):
    voter, p, y = panel
    order = list(range(voter.size))
    rnd.shuffle(order)
    assert estimate_sd_voter(voter[order], p[order], y[order]) == pytest.approx(
        estimate_sd_voter(voter, p, y), rel=1e-9, abs=1e-9
    )


@FAST
@given(panels(), st.text(min_size=0, max_size=4))
def test_estimate_ignores_what_a_voter_is_called(panel, prefix):
    """Voter ids are session-id strings in the real data path; any injective renaming, unicode
    included, is the same panel."""
    voter, p, y = panel
    renamed = np.array([f"{prefix}§{int(v) * 7 + 3}" for v in voter])
    assert estimate_sd_voter(renamed, p, y, return_kept=True) == pytest.approx(
        estimate_sd_voter(voter, p, y, return_kept=True), rel=1e-12, abs=1e-12
    )


@FAST
@given(panels())
def test_estimate_is_symmetric_in_which_side_is_a(panel):
    """Swapping the screen sides maps (p, y) to (1-p, 1-y) and every intercept u to -u, which
    the SD cannot see."""
    voter, p, y = panel
    assert estimate_sd_voter(voter, 1.0 - p, 1.0 - y) == pytest.approx(
        estimate_sd_voter(voter, p, y), rel=1e-6, abs=1e-6
    )


@FAST
@given(panels(), st.integers(1, 30))
def test_kept_counts_exactly_the_voters_at_or_above_the_cut(panel, cut):
    voter, p, y = panel
    _, counts = np.unique(voter, return_counts=True)
    expected = int((counts >= cut).sum())
    if expected == 0:
        with pytest.raises(ValueError, match="no voter"):
            estimate_sd_voter(voter, p, y, min_ballots=cut)
    else:
        assert estimate_sd_voter(voter, p, y, min_ballots=cut, return_kept=True)[1] == expected


@FAST
@given(
    panels(),
    st.lists(st.tuples(_prob, st.sampled_from([0.0, 1.0])), min_size=1, max_size=MIN_BALLOTS - 1),
)
def test_a_voter_below_the_cut_does_not_move_the_estimate(panel, extra):
    voter, p, y = panel
    newcomer = np.full(len(extra), voter.max() + 1)
    v2 = np.concatenate([voter, newcomer])
    p2 = np.concatenate([p, [e[0] for e in extra]])
    y2 = np.concatenate([y, [e[1] for e in extra]])
    assert estimate_sd_voter(v2, p2, y2) == estimate_sd_voter(voter, p, y)


@FAST
@given(
    panels(),
    st.sampled_from(["p", "y"]),
    st.one_of(
        st.just(float("nan")),
        st.just(float("inf")),
        st.just(float("-inf")),
        st.floats(min_value=1.0, max_value=1e9, exclude_min=True),
        st.floats(max_value=0.0, min_value=-1e9, exclude_max=True),
    ),
    st.integers(min_value=0),
)
def test_a_bad_probability_or_outcome_is_a_value_error_never_a_number(panel, which, bad, at):
    voter, p, y = (a.copy() for a in panel)
    arr = p if which == "p" else y
    arr[at % arr.size] = bad
    with pytest.raises(ValueError, match=which):
        estimate_sd_voter(voter, p, y)


@SLOW
@given(
    panels(min_voters=2, max_voters=5, max_ballots=15),
    st.lists(st.floats(min_value=0.0, max_value=3.0, allow_nan=False), min_size=1, max_size=4),
    st.integers(0, 2**16),
)
def test_upper_bound_is_an_interior_grid_value_or_a_value_error(panel, grid, seed):
    voter, p, y = panel
    try:
        ub = upper_bound_sd(voter, p, y, reps=8, seed=seed, grid=tuple(grid))
    except ValueError as e:
        assert "ruled out" in str(e)
        return
    assert ub in grid
    assert ub < max(grid)


# ---------------------------------------------------------------- _load's BT link


def _fake_db(monkeypatch, rows):
    import app.database

    class _Session:
        def execute(self, _q, _params):
            class _R:
                def all(self_inner):
                    return list(rows)

            return _R()

    @contextmanager
    def local():
        yield _Session()

    monkeypatch.setattr(app.database, "SessionLocal", local)


_strength = st.floats(min_value=1e-6, max_value=1e6, allow_nan=False)


@FAST
@given(_strength, _strength)
def test_load_prediction_is_the_bt_probability_and_sides_are_complementary(sa, sb):
    """Bradley-Terry with multiplicative strengths: P(a beats b) = s_a / (s_a + s_b), and the
    same pair seen with the sides swapped must predict the complement."""
    import app.ranking

    mp = pytest.MonkeyPatch()
    try:
        _fake_db(mp, [("v1", "gA", "gB", 1), ("v1", "gB", "gA", 0)])
        mp.setattr(app.ranking, "_fit_strengths", lambda players, matches, reg: {0: sa, 1: sb})
        _, p, y, _ = mod._load("2026-08-27")
    finally:
        mp.undo()
    assert p[0] == pytest.approx(sa / (sa + sb), rel=1e-12)
    assert p[0] + p[1] == pytest.approx(1.0, rel=1e-12)
    assert np.all((p >= 0.0) & (p <= 1.0))
    assert y.tolist() == [1.0, 0.0]
