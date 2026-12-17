"""Property tests for `app.ranking`'s invariants, derandomized like `tests/test_property_fuzz.py`.

Small player sets and match lists keep each MM fit fast; the invariants are the ones a reader of
the board relies on: every listed player gets a finite score and an ordered interval, the scale is
centred on BT_BASE, the fit does not depend on how ids are named or listed, reversing every result
mirrors the board, a self-match changes nothing, and the CI rank never puts a model with a higher
upper bound below one with a lower upper bound."""

from __future__ import annotations

import math

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from app import ranking

PROPS = settings(
    max_examples=120,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

_ids = st.integers(min_value=-5, max_value=40)


@st.composite
def _board(draw, max_players: int = 5, max_matches: int = 16):
    """(players, decisive matches): unique ids, every match between two listed players."""
    players = draw(st.lists(_ids, min_size=1, max_size=max_players, unique=True))
    if len(players) < 2:
        return players, []
    pair = st.tuples(st.sampled_from(players), st.sampled_from(players)).filter(
        lambda m: m[0] != m[1]
    )
    return players, draw(st.lists(pair, max_size=max_matches))


@st.composite
def _connected_board(draw, max_players: int = 5, max_extra: int = 12):
    """A board whose comparison graph is connected: a chain through every player (each link
    played at least once, either way round) plus extra matches. A disconnected board's
    components each sit at a level the iteration happens to leave them at (a player with no
    games included), so mirror symmetry is a property of connected boards only."""
    players = draw(st.lists(_ids, min_size=2, max_size=max_players, unique=True))
    chain = [(a, b) if draw(st.booleans()) else (b, a) for a, b in zip(players, players[1:])]
    pair = st.tuples(st.sampled_from(players), st.sampled_from(players)).filter(
        lambda m: m[0] != m[1]
    )
    return players, chain + draw(st.lists(pair, max_size=max_extra))


_prior = st.sampled_from([(0.0, 0.0), (0.25, 1.0)])


def _fit(players, matches, prior=(0.0, 0.0), **kw):
    return ranking.bradley_terry(players, matches, prior_frac=prior[0], prior_floor=prior[1], **kw)


# ------------------------------------------------------------------ Elo


@PROPS
@given(
    st.floats(-1e12, 1e12, allow_nan=False),
    st.floats(-1e12, 1e12, allow_nan=False),
    st.floats(0.0, 1e6, allow_nan=False),
)
def test_expected_score_is_a_monotone_probability(a, b, step):
    e = ranking.expected_score(a, b)
    assert 0.0 <= e <= 1.0
    assert ranking.expected_score(a + step, b) >= e  # a stronger A never expects less
    assert ranking.expected_score(a, a) == 0.5


@PROPS
@given(
    st.floats(-1e6, 1e6, allow_nan=False),
    st.floats(-1e6, 1e6, allow_nan=False),
    st.sampled_from([0.0, 0.5, 1.0]),
    st.floats(0.0, 100.0, allow_nan=False),
)
def test_elo_update_moves_each_side_toward_its_result(a, b, score, k):
    na, nb = ranking.elo_update(a, b, score, k=k)
    if score == 1.0:
        assert na >= a and nb <= b
    elif score == 0.0:
        assert na <= a and nb >= b
    assert na - a == pytest.approx(b - nb, abs=1e-6)  # zero-sum
    assert abs(na - a) <= k + 1e-9  # one game moves a rating by at most K


# ------------------------------------------------------------------ Bradley-Terry


@PROPS
@given(_board(), _prior, st.integers(0, 6))
def test_every_player_gets_a_finite_ordered_interval_and_its_game_count(board, prior, boot):
    players, matches = board
    res = _fit(players, matches, prior, bootstrap=boot)
    for d in (res.scores, res.lower, res.upper, res.n_games):
        assert set(d) == set(players)
    for p in players:
        assert math.isfinite(res.scores[p])
        assert res.lower[p] <= res.upper[p]
        assert res.n_games[p] == sum((m[0] == p) + (m[1] == p) for m in matches)


@PROPS
@given(_board(), _prior)
def test_scores_are_centred_on_bt_base(board, prior):
    """Strengths are normalised to geometric mean 1, so the Elo-scaled scores average BT_BASE."""
    players, matches = board
    scores = _fit(players, matches, prior, bootstrap=0).scores
    assert sum(scores.values()) / len(scores) == pytest.approx(ranking.BT_BASE, abs=1e-6)


@PROPS
@given(_board(), _prior, st.randoms(use_true_random=False))
def test_the_fit_does_not_depend_on_player_order_or_naming(board, prior, rnd):
    players, matches = board
    base = _fit(players, matches, prior, bootstrap=0).scores
    shuffled = list(players)
    rnd.shuffle(shuffled)
    assert _fit(shuffled, matches, prior, bootstrap=0).scores == pytest.approx(base, abs=1e-6)
    # Relabel through a bijection that also reverses the id order (pair keys flip min/max).
    rename = {p: 1000 - p for p in players}
    renamed = _fit(
        [rename[p] for p in players],
        [(rename[w], rename[lo]) for w, lo in matches],
        prior,
        bootstrap=0,
    ).scores
    assert {p: renamed[rename[p]] for p in players} == pytest.approx(base, abs=1e-6)


@PROPS
@given(_connected_board())
def test_reversing_every_result_mirrors_the_board(board):
    """The unpenalised fit only: with the judge prior on, the loop renormalises the strengths
    every iteration while the prior anchors them to a fixed strength-1 opponent, so it settles
    a fraction of an Elo point away from the MAP, on a side that depends on which way the results
    point (raised for the owner in the PR, not changed here)."""
    players, matches = board
    fwd = _fit(players, matches, bootstrap=0).scores
    rev = _fit(players, [(lo, w) for w, lo in matches], bootstrap=0).scores
    mirrored = {p: 2 * ranking.BT_BASE - s for p, s in rev.items()}
    # The MM loop stops at a strength tolerance, not at the exact optimum, and a sparse chain
    # converges slowly from each side, so the two fits agree to well under the 0.1 Elo the boards
    # display rather than bit for bit.
    assert mirrored == pytest.approx(fwd, abs=0.01)


@PROPS
@given(_board(), _prior, st.data())
def test_self_matches_change_nothing(board, prior, data):
    """Self-matches anywhere in the list, with or without ballot groups, leave every field of the
    fit exactly as it is without them."""
    players, matches = board
    groups = data.draw(st.lists(st.integers(0, 3), min_size=len(matches), max_size=len(matches)))
    polluted, pgroups = list(matches), list(groups)
    for _ in range(data.draw(st.integers(1, 4))):
        at = data.draw(st.integers(0, len(polluted)))
        p = data.draw(st.sampled_from(players))
        polluted.insert(at, (p, p))
        pgroups.insert(at, data.draw(st.integers(0, 5)))
    clean = _fit(players, matches, prior, bootstrap=5, groups=groups)
    dirty = _fit(players, polluted, prior, bootstrap=5, groups=pgroups)
    assert (dirty.scores, dirty.lower, dirty.upper, dirty.n_games) == (
        clean.scores,
        clean.lower,
        clean.upper,
        clean.n_games,
    )
    assert ranking.significance_matrix(
        players, polluted, bootstrap=5, groups=pgroups
    ) == ranking.significance_matrix(players, matches, bootstrap=5, groups=groups)


@PROPS
@given(_board(), st.integers(0, 2**31))
def test_the_bootstrap_is_reproducible_from_its_seed(board, seed):
    players, matches = board
    a = ranking.bradley_terry(players, matches, bootstrap=4, seed=seed)
    b = ranking.bradley_terry(players, matches, bootstrap=4, seed=seed)
    assert (a.lower, a.upper) == (b.lower, b.upper)


@PROPS
@given(_board(), st.integers(1, 6))
def test_a_match_naming_an_unlisted_id_is_refused(board, extra):
    players, matches = board
    stranger = max(players) + extra
    with pytest.raises(ValueError, match=rf"matches reference ids not in players: \[{stranger}\]"):
        ranking.bradley_terry(players, [*matches, (players[0], stranger)], bootstrap=0)


# ------------------------------------------------------------------ significance


@PROPS
@given(_board(), st.integers(0, 6))
def test_significance_probabilities_are_complementary(board, boot):
    players, matches = board
    res = ranking.significance_matrix(players, matches, bootstrap=boot)
    assert sorted(res.order) == sorted(players)
    assert [res.scores[p] for p in res.order] == sorted(res.scores.values(), reverse=True)
    for i in players:
        for j in players:
            if i != j:
                assert 0.0 <= res.p_better[(i, j)] <= 1.0
                assert res.p_better[(i, j)] + res.p_better[(j, i)] == pytest.approx(1.0)
    assert res.p_beats_next[res.order[-1]] is None
    for a, b in zip(res.order, res.order[1:]):
        assert res.p_beats_next[a] == res.p_better[(a, b)]


# ------------------------------------------------------------------ CI rank


_bounds = st.lists(
    st.tuples(st.floats(-1e4, 1e4, allow_nan=False), st.floats(0, 1e3, allow_nan=False)).map(
        lambda t: (t[0], t[0] + t[1])
    ),
    max_size=10,
)


@PROPS
@given(_bounds)
def test_ci_rank_orders_by_upper_bound(bounds):
    ranks = ranking.rank_by_ci(bounds)
    assert len(ranks) == len(bounds)
    for (_, hi_i), r_i in zip(bounds, ranks):
        assert 1 <= r_i <= len(bounds)
        for (_, hi_j), r_j in zip(bounds, ranks):
            if hi_i <= hi_j:
                assert r_i >= r_j
    if bounds:
        assert min(ranks) == 1  # whoever has the highest upper bound is never outranked


@PROPS
@given(_bounds, st.integers(-1000, 1000))
def test_ci_rank_ignores_a_shift_of_the_whole_scale(bounds, shift):
    assume(all(abs(lo) < 1e4 and abs(hi) < 2e4 for lo, hi in bounds))
    shifted = [(lo + shift, hi + shift) for lo, hi in bounds]
    # Integer shifts of values this small are exact in floating point only when no rounding
    # changes a strict comparison; compare on the exact order of the bounds instead.
    if all(
        (a_lo > b_hi) == (a_lo + shift > b_hi + shift) for a_lo, _ in bounds for _, b_hi in bounds
    ):
        assert ranking.rank_by_ci(shifted) == ranking.rank_by_ci(bounds)
