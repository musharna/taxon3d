"""`ranking.bradley_terry(..., ties=...)`: a tie the caller split into one win each way is ONE
game in `n_games` (BTResult: "ties count as 1"; `service.apply_vote` and `head_to_head_record`
count it once), while the fit and the bootstrap see both halves exactly as before.

Each test failed on the unfixed module, which had no way to tell a tie's two halves from two
decisive votes and counted both."""

from __future__ import annotations

import pytest

from app import ranking

PLAYERS = [1, 2, 3]
MATCHES = [(1, 2), (2, 1), (1, 2), (2, 3)]  # one split tie 1~2, then 1>2 and 2>3
GROUPS = [7, 7, 8, 9]
TIES = [True, True, False, False]


def test_a_flagged_split_tie_is_one_game():
    r = ranking.bradley_terry(PLAYERS, MATCHES, bootstrap=0, ties=TIES)
    assert r.n_games == {1: 2.0, 2: 3.0, 3: 1.0}


def test_tie_flags_move_only_the_game_counts():
    flagged = ranking.bradley_terry(PLAYERS, MATCHES, bootstrap=30, groups=GROUPS, ties=TIES)
    plain = ranking.bradley_terry(PLAYERS, MATCHES, bootstrap=30, groups=GROUPS)
    assert (flagged.scores, flagged.lower, flagged.upper) == (
        plain.scores,
        plain.lower,
        plain.upper,
    )
    # Positive control: without flags every credited match is a game, as before.
    assert plain.n_games == {1: 3.0, 2: 4.0, 3: 1.0}


def test_tie_flags_must_be_one_per_match():
    with pytest.raises(ValueError, match="ties has 1 flags for 4 matches"):
        ranking.bradley_terry(PLAYERS, MATCHES, bootstrap=0, ties=[True])


def test_a_self_tie_is_no_game():
    r = ranking.bradley_terry(
        [1, 2], [(1, 1), (1, 1), (1, 2)], bootstrap=0, ties=[True, True, False]
    )
    assert r.n_games == {1: 1.0, 2: 1.0}
