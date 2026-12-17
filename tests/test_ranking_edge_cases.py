"""Edge inputs to `app.ranking`: self-matches, ballot groups that do not line up with the
matches, and the significance matrix compared as whole values.

Every regression here sits beside a positive control on the same data without the defect, and
compares whole results (every player's score, bound and count) rather than one field."""

from __future__ import annotations

import json
import math

import pytest

from app import ranking

# 1 beats 2 three times, 2 beats 1 once. With reg=0.1 the MLE is s1/s2 = 3.1/1.1 exactly, so the
# Elo-scaled scores are BT_BASE +/- (BT_SCALE / 2) * log10(31/11).
_PAIR = [(1, 2), (1, 2), (1, 2), (2, 1)]
_HALF_GAP = ranking.BT_SCALE / 2.0 * math.log10(3.1 / 1.1)


def _whole(res: ranking.BTResult) -> tuple:
    return (res.scores, res.lower, res.upper, res.n_games)


# ------------------------------------------------------------------ self-matches


def test_pair_fit_matches_the_closed_form():
    """Positive control: the two-player fit is the closed form, so the self-match tests below
    compare against a number derived by hand, not against the code under test."""
    res = ranking.bradley_terry([1, 2], _PAIR, bootstrap=0)
    assert res.scores[1] == pytest.approx(ranking.BT_BASE + _HALF_GAP, abs=1e-6)
    assert res.scores[2] == pytest.approx(ranking.BT_BASE - _HALF_GAP, abs=1e-6)
    assert res.n_games == {1: 4.0, 2: 4.0}


def test_a_self_match_does_not_move_the_fit():
    """A (G, G) match is a model beating itself: under Bradley-Terry its likelihood is s/(s+s) =
    1/2 whatever s is, so it carries no information. The MM update counted it as a win for G
    (plus 2*reg pseudo-wins) but put only one of its two sides in G's denominator, so three
    self-matches of the loser dragged 1090/910 to 1028/972 and credited it six games.

    The site skips such votes (`service._scope_rows`), but the public preferences export keeps
    them, so `scripts/reproduce_board.py`, which feeds that export straight to `bradley_terry`,
    rebuilt a different board from the one it is meant to check."""
    clean = ranking.bradley_terry([1, 2], _PAIR, bootstrap=0)
    polluted = ranking.bradley_terry([1, 2], _PAIR + [(2, 2)] * 3, bootstrap=0)
    assert _whole(polluted) == _whole(clean)
    assert polluted.n_games == {1: 4.0, 2: 4.0}


def test_a_self_match_does_not_move_the_bootstrap_or_its_groups():
    """With ballot groups the self-match's group label is dropped with it, so the resample is the
    same one the clean data draws."""
    clean = ranking.bradley_terry([1, 2], _PAIR, bootstrap=60, groups=[10, 11, 12, 13])
    polluted = ranking.bradley_terry(
        [1, 2],
        [(2, 2), *_PAIR[:2], (1, 1), *_PAIR[2:]],
        bootstrap=60,
        groups=[99, 10, 11, 98, 12, 13],
    )
    assert _whole(polluted) == _whole(clean)
    assert clean.lower[1] < clean.upper[1]  # control: the bootstrap really ran


def test_a_player_whose_only_games_are_self_matches_has_none():
    res = ranking.bradley_terry([1, 2, 3], _PAIR + [(3, 3)] * 5, bootstrap=20)
    assert res.n_games == {1: 4.0, 2: 4.0, 3: 0.0}
    assert res.scores == ranking.bradley_terry([1, 2, 3], _PAIR, bootstrap=0).scores


def test_fit_strengths_ignores_self_matches_for_direct_callers():
    """`scripts/paper/aprime_voter_sd.py` calls `_fit_strengths` itself."""
    clean = ranking._fit_strengths([1, 2], _PAIR)
    assert ranking._fit_strengths([1, 2], [(1, 1), *_PAIR, (2, 2)]) == clean
    assert clean[1] / clean[2] == pytest.approx(3.1 / 1.1, rel=1e-9)


def test_significance_matrix_ignores_self_matches():
    clean = ranking.significance_matrix([1, 2], _PAIR, bootstrap=40)
    polluted = ranking.significance_matrix([1, 2], _PAIR + [(1, 1), (2, 2)], bootstrap=40)
    assert polluted == clean


def test_reproduce_board_agrees_with_the_site_on_same_generator_votes(tmp_path):
    """The user-facing path: a same-generator vote in `preferences.jsonl` must not change the
    rebuilt board, because the site's fit never sees it."""
    from scripts.reproduce_board import load_preferences, rebuild

    def row(a, b, winner):
        return {
            "a_generator_slug": a,
            "b_generator_slug": b,
            "winner": winner,
            "criterion": "overall",
            "voter": "v1",
        }

    clean_rows = [row("A", "B", "a")] * 3 + [row("A", "B", "b")]
    p_clean = tmp_path / "clean.jsonl"
    p_clean.write_text("\n".join(json.dumps(r) for r in clean_rows) + "\n")
    p_self = tmp_path / "self.jsonl"
    p_self.write_text(
        "\n".join(json.dumps(r) for r in clean_rows + [row("B", "B", "a")] * 3) + "\n"
    )
    clean = rebuild(load_preferences(p_clean), criterion="overall", bootstrap=0)
    assert clean == [
        {
            "slug": "A",
            "bt_score": round(ranking.BT_BASE + _HALF_GAP, 1),
            "bt_lower": round(ranking.BT_BASE + _HALF_GAP, 1),
            "bt_upper": round(ranking.BT_BASE + _HALF_GAP, 1),
            "n_games": 4,
        },
        {
            "slug": "B",
            "bt_score": round(ranking.BT_BASE - _HALF_GAP, 1),
            "bt_lower": round(ranking.BT_BASE - _HALF_GAP, 1),
            "bt_upper": round(ranking.BT_BASE - _HALF_GAP, 1),
            "n_games": 4,
        },
    ]
    assert rebuild(load_preferences(p_self), criterion="overall", bootstrap=0) == clean


# ------------------------------------------------------------------ ballot groups


@pytest.mark.parametrize("groups", [[0], [0, 1, 2, 3, 4], []])
def test_groups_that_do_not_line_up_with_matches_are_refused(groups):
    """`groups` labels each match with its ballot. `zip` stopped at the shorter list, so a short
    list silently dropped matches from every resample: `groups=[0]` bootstrapped one match out of
    four, and the 95% CI collapsed to a single point (1208..1208) with nothing said."""
    with pytest.raises(ValueError, match=r"groups has %d labels for 4 matches" % len(groups)):
        ranking.bradley_terry([1, 2], _PAIR, bootstrap=50, groups=groups)
    with pytest.raises(ValueError, match=r"groups has %d labels for 4 matches" % len(groups)):
        ranking.significance_matrix([1, 2], _PAIR, bootstrap=50, groups=groups)


def test_groups_that_line_up_are_used():
    """Positive control: one label per match is accepted, and grouping changes the resample (two
    ballots of two matches each cannot draw what four singleton groups draw)."""
    singles = ranking.bradley_terry([1, 2], _PAIR, bootstrap=50, groups=[0, 1, 2, 3])
    ungrouped = ranking.bradley_terry([1, 2], _PAIR, bootstrap=50)
    paired = ranking.bradley_terry([1, 2], _PAIR, bootstrap=50, groups=[0, 0, 1, 1])
    assert singles.lower[1] < singles.upper[1]
    assert _whole(paired) != _whole(ungrouped)
    assert paired.n_games == ungrouped.n_games == {1: 4.0, 2: 4.0}


def test_mismatched_groups_are_refused_even_without_a_bootstrap():
    """The check does not depend on whether resampling runs: the same call is wrong either way."""
    with pytest.raises(ValueError, match="groups has 1 labels for 4 matches"):
        ranking.bradley_terry([1, 2], _PAIR, bootstrap=0, groups=[0])


# ------------------------------------------------------------------ empty and vote-less boards


def test_an_empty_board_is_empty():
    assert ranking.bradley_terry([], [], bootstrap=10) == ranking.BTResult({}, {}, {}, {})
    assert ranking.significance_matrix([], [], bootstrap=10) == ranking.SignificanceResult(
        order=[], scores={}, p_better={}, p_beats_next={}
    )


def test_players_with_no_votes_sit_at_the_base_with_no_interval():
    res = ranking.bradley_terry([3, 1], [], bootstrap=10)
    base = ranking.BT_BASE
    assert res == ranking.BTResult(
        scores={3: base, 1: base},
        lower={3: base, 1: base},
        upper={3: base, 1: base},
        n_games={3: 0.0, 1: 0.0},
    )


def test_significance_without_a_bootstrap_is_uninformative_but_ordered():
    """No resamples: every pairwise probability is the uninformative 0.5, the order still follows
    the point fit, and the last-ranked player has no next to beat."""
    res = ranking.significance_matrix([2, 1], _PAIR, bootstrap=0)
    assert res == ranking.SignificanceResult(
        order=[1, 2],
        scores=pytest.approx({1: ranking.BT_BASE + _HALF_GAP, 2: ranking.BT_BASE - _HALF_GAP}),
        p_better={(2, 1): 0.5, (1, 2): 0.5},
        p_beats_next={1: 0.5, 2: None},
    )


def test_significance_of_a_one_sided_record_is_certain():
    """Every resample of an all-(1, 2) record is all-(1, 2), so 1 is ahead in all of them."""
    res = ranking.significance_matrix([1, 2], [(1, 2)] * 5, bootstrap=30)
    assert res.order == [1, 2]
    assert res.p_better == {(1, 2): 1.0, (2, 1): 0.0}
    assert res.p_beats_next == {1: 1.0, 2: None}
