# tests/test_aprime_voter_sd_review.py
"""Correctness review of scripts/paper/aprime_voter_sd.py (2026-12-15).

Each regression test here was seen failing on the unfixed module; each sits next to a positive
control that the valid path still works. The database is mocked: `_load` gets a fake session
and, where the arithmetic is the point, a fake `_fit_strengths` with known strengths. Nothing
touches a network, a GPU or a subprocess.
"""

from __future__ import annotations

import json
import math
import sys
from contextlib import contextmanager

import numpy as np
import pytest

from scripts.paper import aprime_voter_sd as mod
from scripts.paper.aprime_voter_sd import (
    estimate_sd_voter,
    simulate_ballots,
    upper_bound_sd,
)

# ---------------------------------------------------------------- _load (mocked database)


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return list(self._rows)


class _FakeSession:
    def __init__(self, rows):
        self.rows = rows
        self.params = None
        self.closed = False

    def execute(self, _query, params):
        self.params = params
        return _FakeResult(self.rows)

    def close(self):
        self.closed = True


def _patch_db(monkeypatch, rows):
    """Point `_load` at a fake session that returns `rows` for any query."""
    import app.database

    session = _FakeSession(rows)

    @contextmanager
    def fake_session_local():
        try:
            yield session
        finally:
            session.close()

    monkeypatch.setattr(app.database, "SessionLocal", fake_session_local)
    return session


def test_load_turns_multiplicative_strengths_into_the_bt_probability(monkeypatch):
    """`_fit_strengths` returns MULTIPLICATIVE strengths (geometric mean 1), so Bradley-Terry
    says P(a beats b) = s_a / (s_a + s_b) = sigmoid(log s_a - log s_b). The module took
    sigmoid(s_a - s_b), which treats a strength ratio as a logit: 4.0 vs 0.25 is 94% under BT,
    97.7% under the bug, and 0.1 vs 0.01 (a 10:1 ratio, 91%) read as a coin flip (52%). Every
    residual, and so the voter SD the power budget is planned on, sat on the wrong scale."""
    import app.ranking

    rows = [("v1", "gA", "gB", 1), ("v2", "gA", "gB", 0)]
    _patch_db(monkeypatch, rows)
    monkeypatch.setattr(
        app.ranking, "_fit_strengths", lambda players, matches, reg: {0: 4.0, 1: 0.25}
    )

    voter, p, y, meta = mod._load("2026-08-27")

    assert p == pytest.approx([4.0 / 4.25, 4.0 / 4.25])
    assert y.tolist() == [1.0, 0.0]
    assert voter.tolist() == [0, 1]
    assert meta == {"ballots": 2, "voters": 2, "generators": 2, "day": "2026-08-27"}


def test_load_ten_to_one_ratio_is_not_a_coin_flip(monkeypatch):
    import app.ranking

    _patch_db(monkeypatch, [("v1", "gA", "gB", 1)])
    monkeypatch.setattr(
        app.ranking, "_fit_strengths", lambda players, matches, reg: {0: 0.1, 1: 0.01}
    )
    _, p, _, _ = mod._load("2026-08-27")
    assert p[0] == pytest.approx(0.1 / 0.11)


def test_load_equal_strengths_is_one_half(monkeypatch):
    """Positive control: the old and new formulas agree at equal strength; this must hold."""
    import app.ranking

    _patch_db(monkeypatch, [("v1", "gA", "gB", 1), ("v1", "gB", "gA", 0)])
    monkeypatch.setattr(
        app.ranking, "_fit_strengths", lambda players, matches, reg: {0: 1.0, 1: 1.0}
    )
    _, p, y, _ = mod._load("2026-08-27")
    assert p.tolist() == [0.5, 0.5]
    assert y.tolist() == [1.0, 0.0]


def test_load_is_leave_one_voter_out_with_the_real_fitter(monkeypatch):
    """Each voter's predictions come from a fit that never saw that voter's ballots, and the
    prediction matches the fitted strengths under the BT link (real `_fit_strengths`)."""
    import app.ranking

    real_fit = app.ranking._fit_strengths
    fits = []

    def spy(players, matches, reg):
        s = real_fit(players, matches, reg=reg)
        fits.append((list(matches), s))
        return s

    rows = [("v1", "gA", "gB", 1)] * 6 + [("v2", "gA", "gB", 1)] * 2 + [("v2", "gB", "gA", 1)] * 4
    _patch_db(monkeypatch, rows)
    monkeypatch.setattr(app.ranking, "_fit_strengths", spy)
    voter, p, _, meta = mod._load("2026-08-27")

    assert meta["voters"] == 2 and len(fits) == 2
    # Held v1: fit only on v2's ballots (2 A-wins, 4 B-wins), so A is the weaker generator.
    m1, s1 = fits[0]
    assert len(m1) == 6
    assert p[voter == 0] == pytest.approx(s1[0] / (s1[0] + s1[1]))
    assert (p[voter == 0] < 0.5).all()
    # Held v2: fit only on v1's six A-wins, so gA is predicted to beat gB. p is P(side a),
    # and v2's last four ballots put gB on side a, so those predictions flip.
    _, s2 = fits[1]
    pa = s2[0] / (s2[0] + s2[1])
    assert pa > 0.5
    assert p[voter == 1] == pytest.approx([pa, pa, 1 - pa, 1 - pa, 1 - pa, 1 - pa])


def test_load_passes_the_day_as_a_bound_parameter(monkeypatch):
    """The day is a bound parameter, never spliced into the SQL."""
    import app.ranking

    session = _patch_db(monkeypatch, [("v1", "gA", "gB", 1)])
    monkeypatch.setattr(
        app.ranking, "_fit_strengths", lambda players, matches, reg: {0: 1.0, 1: 1.0}
    )
    mod._load("2026-08-27'; DROP TABLE vote; --")
    assert session.params == {"day": "2026-08-27'; DROP TABLE vote; --"}
    assert session.closed


def test_load_refuses_an_empty_day(monkeypatch):
    session = _patch_db(monkeypatch, [])
    with pytest.raises(ValueError, match="no decisive non-gold ballots on 2026-01-01"):
        mod._load("2026-01-01")
    assert session.closed


# ---------------------------------------------------------------- upper_bound_sd


def test_upper_bound_refuses_to_report_the_grid_top_as_a_bound():
    """A panel whose voters spread wider than the grid reaches: the old loop returned the
    grid's top value (3.0) although 3.0 itself was NOT ruled out and nothing above it was
    tried. That is the edge of the search, not a bound; reporting it understates the SD,
    which is the direction that flatters the budget."""
    v, p, y = simulate_ballots(n_voters=80, n_ballots=40, sd_voter=4.5, seed=21)
    with pytest.raises(ValueError, match="not ruled out"):
        upper_bound_sd(v, p, y, reps=40, seed=21)


def test_upper_bound_on_a_short_grid_is_not_below_the_point_estimate():
    """Same defect, starker: with grid (0, 0.1, 0.2) and a panel whose point estimate is
    ~0.9, the old code reported a '95% upper bound' of 0.2."""
    v, p, y = simulate_ballots(n_voters=40, n_ballots=20, sd_voter=1.0, seed=22)
    assert estimate_sd_voter(v, p, y) > 0.5
    with pytest.raises(ValueError, match="not ruled out"):
        upper_bound_sd(v, p, y, reps=40, seed=22, grid=(0.0, 0.1, 0.2))


def test_upper_bound_within_the_grid_still_reports():
    """Positive control for the grid-top refusal: an ordinary panel still gets its bound."""
    v, p, y = simulate_ballots(n_voters=40, n_ballots=20, sd_voter=0.5, seed=29)
    ub = upper_bound_sd(v, p, y, reps=60, seed=29)
    assert 0.5 <= ub < 3.0


def test_upper_bound_of_an_unsorted_grid_is_the_largest_not_the_last():
    """'the largest true SD that would still produce an estimate as small' — the loop kept the
    LAST passing grid value, so a grid given high-to-low returned its smallest passing value."""
    v, p, y = simulate_ballots(n_voters=40, n_ballots=20, sd_voter=0.0, seed=23)
    # Clear separation so Monte Carlo noise cannot move the answer: 0.0 and 0.1 sit at the
    # observed estimate (~0.13) and pass; 2.0 and 3.0 sit far above it and are ruled out.
    up = upper_bound_sd(v, p, y, reps=60, seed=23, grid=(0.0, 0.1, 2.0, 3.0))
    down = upper_bound_sd(v, p, y, reps=60, seed=23, grid=(3.0, 2.0, 0.1, 0.0))
    assert up == 0.1
    assert down == 0.1  # the old loop returned 0.0, the last passing value


def test_upper_bound_refuses_when_the_whole_grid_is_ruled_out():
    """A grid that starts above the data's range: every value was ruled out and the old loop
    returned 0.0, a bound it never tested and one that claims more than the data shows."""
    v, p, y = simulate_ballots(n_voters=150, n_ballots=40, sd_voter=0.0, seed=24)
    with pytest.raises(ValueError, match="below the grid"):
        upper_bound_sd(v, p, y, reps=30, seed=24, grid=(1.5, 2.0, 3.0))


def test_upper_bound_refuses_an_empty_grid():
    """An empty grid tested nothing and returned 0.0, a 'bound' that rules out every SD."""
    v, p, y = simulate_ballots(n_voters=12, n_ballots=12, sd_voter=0.0, seed=25)
    with pytest.raises(ValueError, match="grid is empty"):
        upper_bound_sd(v, p, y, reps=10, grid=())


@pytest.mark.parametrize("reps", [0, -5])
def test_upper_bound_refuses_non_positive_reps(reps):
    """reps=0 was a ZeroDivisionError; reps<0 ran no simulations and returned 0.0."""
    v, p, y = simulate_ballots(n_voters=12, n_ballots=12, sd_voter=0.0, seed=25)
    with pytest.raises(ValueError, match="reps"):
        upper_bound_sd(v, p, y, reps=reps)


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.0, 1.5, float("nan")])
def test_upper_bound_refuses_an_alpha_outside_zero_one(alpha):
    """alpha<=0 passes every grid value; alpha>1 passes none and returned 0.0."""
    v, p, y = simulate_ballots(n_voters=12, n_ballots=12, sd_voter=0.0, seed=26)
    with pytest.raises(ValueError, match="alpha"):
        upper_bound_sd(v, p, y, reps=10, alpha=alpha)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_upper_bound_refuses_a_bad_grid_value(bad):
    v, p, y = simulate_ballots(n_voters=12, n_ballots=12, sd_voter=0.0, seed=27)
    with pytest.raises(ValueError, match="grid"):
        upper_bound_sd(v, p, y, reps=10, grid=(0.0, bad, 0.5))


def test_upper_bound_is_deterministic_for_a_seed():
    v, p, y = simulate_ballots(n_voters=20, n_ballots=15, sd_voter=0.3, seed=28)
    assert upper_bound_sd(v, p, y, reps=40, seed=5) == upper_bound_sd(v, p, y, reps=40, seed=5)


def test_upper_bound_refuses_when_no_voter_clears_the_cut():
    v = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError, match="no voter"):
        upper_bound_sd(v, np.full(4, 0.5), np.array([1.0, 0.0, 1.0, 0.0]), reps=5)


# ---------------------------------------------------------------- estimate_sd_voter inputs


def _panel():
    return simulate_ballots(n_voters=30, n_ballots=15, sd_voter=0.6, seed=31)


def test_nan_probability_is_refused_not_returned_as_a_nan_sd():
    """A NaN p survived the clip, made one voter's information NaN, slipped past `info <= 0`
    (NaN compares False) and came out as sd = nan: a 'result' that json.dumps writes as NaN."""
    v, p, y = _panel()
    p = p.copy()
    p[3] = np.nan
    with pytest.raises(ValueError, match="p"):
        estimate_sd_voter(v, p, y)


def test_nan_outcome_is_refused():
    v, p, y = _panel()
    y = y.copy()
    y[7] = np.nan
    with pytest.raises(ValueError, match="y"):
        estimate_sd_voter(v, p, y)


@pytest.mark.parametrize("bad", [-0.2, 1.7])
def test_probability_outside_unit_interval_is_refused_not_clipped(bad):
    """The clip exists to keep exactly-0/1 predictions finite on the logit scale; it also
    silently turned p=1.7 (a caller bug) into 0.999999."""
    v, p, y = _panel()
    p = p.copy()
    p[0] = bad
    with pytest.raises(ValueError, match="p"):
        estimate_sd_voter(v, p, y)


@pytest.mark.parametrize("bad", [-1.0, 2.0])
def test_outcome_outside_unit_interval_is_refused(bad):
    v, p, y = _panel()
    y = y.copy()
    y[0] = bad
    with pytest.raises(ValueError, match="y"):
        estimate_sd_voter(v, p, y)


def test_length_mismatch_is_a_value_error_naming_the_lengths():
    """Was a numpy IndexError about a boolean index, which names neither argument."""
    v, p, y = _panel()
    with pytest.raises(ValueError, match="same length"):
        estimate_sd_voter(v, p[:-1], y)
    with pytest.raises(ValueError, match="same length"):
        estimate_sd_voter(v, p, y[:-1])


def test_upper_bound_validates_before_clipping():
    """upper_bound_sd clipped p before handing it to the estimator, so p=1.7 passed there."""
    v, p, y = _panel()
    p = p.copy()
    p[0] = 1.7
    with pytest.raises(ValueError, match="p"):
        upper_bound_sd(v, p, y, reps=5)


def test_exact_zero_and_one_probabilities_are_still_accepted():
    """Positive control for the range check: 0 and 1 are legal probabilities; they are clipped
    to keep the logit finite, as before."""
    v, p, y = _panel()
    p = p.copy()
    p[0], p[1] = 0.0, 1.0
    sd = estimate_sd_voter(v, p, y)
    assert math.isfinite(sd) and sd >= 0.0


def test_empty_input_says_no_voter():
    with pytest.raises(ValueError, match="no voter"):
        estimate_sd_voter(np.array([]), np.array([]), np.array([]))


def test_string_voter_ids_work():
    """Voter ids are session ids (strings) in the real data path."""
    v, p, y = _panel()
    sv = np.array([f"session-é-{i}" for i in v])
    assert estimate_sd_voter(sv, p, y) == pytest.approx(estimate_sd_voter(v, p, y))


# ---------------------------------------------------------------- main (CLI)


def test_main_writes_the_report(monkeypatch, tmp_path, capsys):
    v, p, y = simulate_ballots(n_voters=15, n_ballots=12, sd_voter=0.0, seed=41)
    meta = {"ballots": len(v), "voters": 15, "generators": 4, "day": "2026-08-27"}
    calls = {}

    def fake_load(day):
        calls["day"] = day
        return v, p, y, meta

    monkeypatch.setattr(mod, "_load", fake_load)
    out = tmp_path / "nested" / "sd.json"
    monkeypatch.setattr(
        sys, "argv", ["aprime_voter_sd", "--day", "2026-08-28", "--reps", "20", "--out", str(out)]
    )
    assert mod.main() == 0
    written = json.loads(out.read_text())
    printed = json.loads(capsys.readouterr().out)
    assert written == printed
    assert calls["day"] == "2026-08-28"
    assert written["voters_used"] == 15
    assert written["min_ballots"] == mod.MIN_BALLOTS
    assert written["sd_voter_upper_95"] >= written["sd_voter_point"]
    assert {"ballots", "voters", "generators", "day", "note"} <= written.keys()


def test_main_without_out_only_prints(monkeypatch, tmp_path, capsys):
    v, p, y = simulate_ballots(n_voters=12, n_ballots=12, sd_voter=0.0, seed=42)
    monkeypatch.setattr(mod, "_load", lambda day: (v, p, y, {"day": day}))
    monkeypatch.setattr(sys, "argv", ["aprime_voter_sd", "--reps", "10"])
    monkeypatch.chdir(tmp_path)
    assert mod.main() == 0
    assert json.loads(capsys.readouterr().out)["day"] == "2026-08-27"
    assert list(tmp_path.iterdir()) == []
