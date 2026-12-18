# tests/test_aprime_power_edges.py
"""Edge inputs for the Study A′ power simulation (scripts/paper/aprime_power.py).

Each regression below was seen failing on the code before its fix, and sits beside a positive
control that the valid path still gives the old answer. Nothing here runs the full simulation:
`main()` is driven with `power` replaced by a deterministic stand-in, so the file takes seconds.
"""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest

from scripts.paper import aprime_power as ap

# --- the conditional effect must keep the sign and validity the caller asked for ------------


def test_positive_delta_above_the_ceiling_is_refused_not_reversed():
    """The visual arm's rate was clamped to 0.999 even when the baseline was already above it,
    so a POSITIVE delta became a negative logit shift: realized_gap(0.9995, 0.1) came back
    negative and simulate_trial simulated the opposite of H1."""
    with pytest.raises(ValueError, match="0.999"):
        ap.realized_gap(0.9995, 0.1)
    with pytest.raises(ValueError, match="0.999"):
        ap.simulate_trial(10, 0.9995, 0.1, rng=np.random.default_rng(0))


def test_the_ceiling_still_shrinks_an_overlarge_delta():
    """Positive control: below the ceiling the existing clamp is unchanged — 0.95 + 0.1 is
    simulated as 0.999, so with no random intercepts the gap is exactly 0.049."""
    g = ap.realized_gap(0.95, 0.1, sd_voter=0.0, sd_pair=0.0, n=10)
    assert g == pytest.approx(0.999 - 0.95)


@pytest.mark.parametrize("p_bot", [0.0, 1.0, -0.1, 1.5, math.nan])
def test_baseline_outside_the_open_unit_interval_is_a_value_error(p_bot):
    """p_bot is a probability on the logit scale. 1.0 raised ZeroDivisionError; 0.0, negatives,
    >1 and NaN returned NaN gaps and simulated NaN linear predictors without a word."""
    with pytest.raises(ValueError, match="p_bot"):
        ap.realized_gap(p_bot, 0.1)
    with pytest.raises(ValueError, match="p_bot"):
        ap.simulate_trial(10, p_bot, 0.1, rng=np.random.default_rng(0))


@pytest.mark.parametrize("p_bot, delta", [(0.1, -0.2), (0.1, -0.1), (0.35, math.nan)])
def test_visual_rate_at_or_below_zero_is_a_value_error(p_bot, delta):
    """p_bot + delta <= 0 has no logit; it returned NaN (or a -inf shift) silently."""
    with pytest.raises(ValueError, match="delta"):
        ap.realized_gap(p_bot, delta)
    with pytest.raises(ValueError, match="delta"):
        ap.simulate_trial(10, p_bot, delta, rng=np.random.default_rng(0))


def test_a_valid_negative_delta_still_simulates():
    """Positive control: a negative effect inside (0, 1) is a legitimate wrong-direction check."""
    g = ap.realized_gap(0.35, -0.1, sd_voter=0.0, sd_pair=0.0, n=10)
    assert g == pytest.approx(-0.1)
    p = ap.simulate_trial(20, 0.35, -0.1, rng=np.random.default_rng(1))
    assert 0.0 <= p <= 1.0


# --- simulate_trial returns a p-value, never NaN ---------------------------------------------


def test_identical_constant_arms_give_p_one_not_nan():
    """When every voter-level mean is the same in both arms Welch's t is 0/0 and scipy returns
    NaN; simulate_trial passed that NaN on as its "p-value". No difference is no evidence."""
    p = ap.simulate_trial(
        10, 1e-12, 0.0, rng=np.random.default_rng(0),
        ballots_per_voter=1, mixed_frac=1.0, sd_voter=0.0, sd_pair=0.0,
    )  # fmt: skip
    assert p == 1.0


@pytest.mark.filterwarnings("ignore:Precision loss:RuntimeWarning")
def test_perfectly_separated_arms_still_give_p_zero():
    """Positive control: constant but DIFFERENT arms are t = +inf, which scipy answers with
    p = 0; that path must keep rejecting."""
    p = ap.simulate_trial(
        10, 1e-12, 0.998, rng=np.random.default_rng(0),
        ballots_per_voter=1, mixed_frac=1.0, sd_voter=0.0, sd_pair=0.0,
    )  # fmt: skip
    assert p == 0.0


# --- power and solve_voters reject inputs they cannot answer ---------------------------------


@pytest.mark.parametrize("n_sims", [0, -3])
def test_power_needs_at_least_one_simulation(n_sims):
    """n_sims=0 raised ZeroDivisionError; n_sims=-3 returned a power of -0.0."""
    with pytest.raises(ValueError, match="n_sims"):
        ap.power(20, 0.35, 0.1, n_sims=n_sims)


def test_power_with_one_simulation_is_zero_or_one():
    assert ap.power(20, 0.35, 0.1, n_sims=1, seed=0) in (0.0, 1.0)


def test_solve_voters_with_an_empty_grid_is_a_value_error():
    """An empty grid raised IndexError from `grid[-1]`."""
    with pytest.raises(ValueError, match="grid"):
        ap.solve_voters(0.35, 0.1, grid=())


def test_solve_voters_returns_the_smallest_reaching_point_whatever_the_grid_order(monkeypatch):
    """The docstring promises the SMALLEST grid point reaching the target; on an unsorted grid
    it returned the first one in iteration order (320 here, although 80 reaches 0.8)."""
    monkeypatch.setattr(ap, "power", lambda n, *a, **k: min(1.0, n / 100))
    assert ap.solve_voters(0.35, 0.1, grid=(320, 80, 20)) == (80, 0.8)


def test_solve_voters_reports_the_largest_point_when_none_reaches(monkeypatch):
    """Positive control for the censored case: the answer is the largest grid point and its
    power, whatever order the grid came in."""
    monkeypatch.setattr(ap, "power", lambda n, *a, **k: n / 1000)
    assert ap.solve_voters(0.35, 0.1, grid=(320, 20, 80)) == (320, 0.32)
    assert ap.solve_voters(0.35, 0.1, grid=(20, 80, 320)) == (320, 0.32)


# --- the CLI ---------------------------------------------------------------------------------


def test_every_flag_the_docstring_names_is_one_the_cli_accepts(monkeypatch, capsys):
    """The module docstring said `--check-glmm` prints a grid point for lme4; no such option
    exists, so following the documented command was an argparse error."""
    named = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", ap.__doc__))
    monkeypatch.setattr("sys.argv", ["aprime_power.py", "--help"])
    with pytest.raises(SystemExit):
        ap.main()
    help_text = capsys.readouterr().out
    assert named, "the docstring's usage line should name at least --out"
    assert {f for f in named if f not in help_text} == set()


@pytest.mark.parametrize("sims", ["0", "-5", "many"])
def test_cli_rejects_a_non_positive_sim_count_as_a_usage_error(monkeypatch, tmp_path, sims):
    """`--sims 0` crashed with ZeroDivisionError deep inside the solve, after the run started."""
    monkeypatch.setattr("sys.argv", ["aprime_power.py", "--out", str(tmp_path / "p.json"), "--sims", sims])  # fmt: skip
    with pytest.raises(SystemExit) as exc:
        ap.main()
    assert exc.value.code == 2
    assert not (tmp_path / "p.json").exists()


def test_main_writes_the_report_with_every_section(monkeypatch, tmp_path, capsys):
    """Positive control for the CLI: with `power` stubbed (power = voters / 200, so 160 is the
    first grid point at 0.8), main writes the JSON the R figure and the docs read, creating the
    parent directory, and prints the same document."""
    calls = []

    def fake_power(n, p_bot, delta, *, n_sims, seed, **kw):
        calls.append((n, n_sims, seed, kw.get("sd_voter")))
        return min(1.0, n / 200)

    monkeypatch.setattr(ap, "power", fake_power)
    out = tmp_path / "nested" / "power.json"
    monkeypatch.setattr("sys.argv", ["aprime_power.py", "--out", str(out), "--sims", "30", "--seed", "7"])  # fmt: skip
    assert ap.main() == 0

    doc = json.loads(out.read_text())
    assert json.loads(capsys.readouterr().out) == doc
    assert doc["sims"] == 30 and doc["seed"] == 7
    assert len(doc["rows"]) == 9
    for row in doc["rows"]:
        assert row["voters_for_80pct"] == 160
        assert row["power_at_that_n"] == 0.8
        assert row["censored"] is False
        assert row["cost_usd"] == round(ap.cost_for(160), 2)
        assert 0.0 < row["gap_marginal"] < row["delta_conditional"]
    assert [s["sd_voter"] for s in doc["sd_voter_sensitivity"]] == [0.4, 0.5, 0.8, 1.2]
    assert [len(c["points"]) for c in doc["curve"]] == [len(ap.DEFAULT_GRID)] * 3
    assert [p["voters"] for p in doc["curve"][0]["points"]] == list(ap.DEFAULT_GRID)
    # The curve runs at least 400 sims per point however few the solve used.
    assert {c[1] for c in calls} == {30, 400}
    assert {c[2] for c in calls} == {7}
    assert doc["wave2_reference"] == {"ballots": 943, "sessions": 46, "approved": 40, "cost_usd": 85.33}  # fmt: skip


def test_main_marks_a_grid_that_never_reaches_80pct_as_censored(monkeypatch, tmp_path):
    monkeypatch.setattr(ap, "power", lambda *a, **k: 0.5)
    out = tmp_path / "power.json"
    monkeypatch.setattr("sys.argv", ["aprime_power.py", "--out", str(out), "--sims", "5"])
    assert ap.main() == 0
    doc = json.loads(out.read_text())
    assert all(r["censored"] and r["voters_for_80pct"] == max(ap.DEFAULT_GRID) for r in doc["rows"])  # fmt: skip
    assert all(s["censored"] for s in doc["sd_voter_sensitivity"])
