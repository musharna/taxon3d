"""Ranking methodology — online Elo + batch Bradley-Terry with bootstrap CIs.

Mirrors Chatbot Arena: Elo gives instant per-vote feedback; Bradley-Terry MLE on
the full pairwise win record is the authoritative leaderboard, with bootstrap
confidence intervals so generators are ranked with uncertainty, not just points.

Pure functions, no DB or framework dependencies, so they are trivially testable.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass

# --------------------------------------------------------------------------- Elo


def expected_score(rating_a: float, rating_b: float) -> float:
    """Probability that A beats B under the logistic Elo model.

    Computed as a numerically stable logistic: the textbook `1 / (1 + 10 ** (diff / 400))`
    raises OverflowError once the gap passes ~123,000 points (10.0 ** 308), so a single
    corrupted rating row took down every vote that touched it. Only `exp` of a non-positive
    number is ever taken here, which underflows to 0.0 instead of overflowing.
    """
    z = (rating_a - rating_b) * math.log(10.0) / 400.0  # P(A wins) = sigmoid(z)
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def elo_update(
    rating_a: float, rating_b: float, score_a: float, k: float = 32.0
) -> tuple[float, float]:
    """Return updated (rating_a, rating_b) after a game.

    score_a is A's realized score: 1.0 win, 0.0 loss, 0.5 tie.
    """
    exp_a = expected_score(rating_a, rating_b)
    delta = k * (score_a - exp_a)
    return rating_a + delta, rating_b - delta


# ------------------------------------------------------------------ Bradley-Terry

# Convert multiplicative BT strengths (geometric-mean-normalized to 1.0) to an
# Elo-like readable scale centered on BASE.
BT_SCALE = 400.0
BT_BASE = 1000.0


@dataclass
class BTResult:
    """Bradley-Terry fit: per-player Elo-scaled scores + bootstrap CIs + game counts."""

    scores: dict[int, float]  # player_id -> Elo-scaled BT score
    lower: dict[int, float]  # 2.5th percentile
    upper: dict[int, float]  # 97.5th percentile
    n_games: dict[int, float]  # games played (ties count as 1)


def _strength_to_elo(strength: dict[int, float]) -> dict[int, float]:
    """Normalize strengths to geometric mean 1, map to Elo-like scale."""
    if not strength:
        return {}
    log_vals = [math.log(s) for s in strength.values()]
    mean_log = sum(log_vals) / len(log_vals)
    return {
        pid: BT_BASE + BT_SCALE / math.log(10.0) * (math.log(s) - mean_log)
        for pid, s in strength.items()
    }


def _decisive_matches(
    matches: list[tuple[int, int]], groups: list[int] | None = None
) -> tuple[list[tuple[int, int]], list[int] | None]:
    """Drop self-matches, and the ballot label of each, from a match list.

    A (G, G) match is a model beating itself. Its Bradley-Terry likelihood is s/(s+s) = 1/2 for
    every s, so it carries no information about anyone's strength, and it is not a game. Counted
    as one (winner, loser) record, the MM update credited G with a win (plus 2*reg pseudo-wins)
    but put only one of its two sides in G's denominator, so G rose. It never reaches the fit,
    the game count or the bootstrap.

    `groups`, when given, labels each match with its ballot and must be one label per match:
    `zip` would otherwise stop at the shorter list and silently resample a subset of the matches.
    """
    if groups is not None and len(groups) != len(matches):
        raise ValueError(f"groups has {len(groups)} labels for {len(matches)} matches")
    if groups is None:
        return [m for m in matches if m[0] != m[1]], None
    kept = [(m, g) for m, g in zip(matches, groups) if m[0] != m[1]]
    return [m for m, _ in kept], [g for _, g in kept]


def _fit_strengths(
    players: list[int],
    matches: list[tuple[int, int]],
    reg: float = 0.1,
    prior_frac: float = 0.0,
    prior_floor: float = 0.0,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> dict[int, float]:
    """Bradley-Terry MLE via the MM (minorization-maximization) algorithm.

    matches: list of (winner_id, loser_id). Ties should be excluded by the caller. A
         self-match (G, G) is dropped: see `_decisive_matches`.
    reg: symmetric pseudo-count added to each ordered player pair that played, to
         keep co-played strengths finite when a player has only wins or only losses.
    prior_frac / prior_floor: an optional EVIDENCE-SCALED neutral-center prior
         (penalized MLE / MAP). Each player also plays `a_p = max(prior_floor,
         prior_frac * games_p)` virtual wins AND `a_p` virtual losses against a
         fictitious opponent of fixed strength 1 (the geometric-mean normalization
         center). Because the virtual game count scales WITH a player's real games,
         the prior does not wash out at high volume — it bounds every player's
         strength toward the center regardless of game count OR graph connectivity.
         This is what keeps the K-wise VLM-judge board finite: its ballots are
         same-paradigm quads, so the comparison graph is disconnected by construction
         (paradigms never cross-play) and full of all-win/all-loss records, which a
         plain MLE (and a fixed-count prior) drives to ±thousands of Elo. Both default
         to 0.0 → the prior is OFF and the fit is the exact unpenalized MLE (the human
         pairwise board is unchanged; only the judge path opts in).
    Returns multiplicative strengths (un-normalized).
    """
    _require_listed(players, matches)  # before the empty-board return: then every id is unlisted
    if not players:
        return {}
    matches, _ = _decisive_matches(matches)

    wins: dict[int, float] = defaultdict(float)  # total wins per player
    games: dict[int, float] = defaultdict(float)  # decisive games per player (for the prior)
    pair_games: dict[tuple[int, int], float] = defaultdict(float)  # unordered pair -> games
    for w, loser in matches:
        wins[w] += 1.0
        games[w] += 1.0
        games[loser] += 1.0
        key = (min(w, loser), max(w, loser))
        pair_games[key] += 1.0

    # Apply symmetric regularization on pairs that actually played: pretend each
    # such pair also had `reg` wins in each direction. Keeps the MLE well-posed.
    for (i, j), _ in list(pair_games.items()):
        wins[i] += reg
        wins[j] += reg
        pair_games[(i, j)] += 2.0 * reg

    # Per-player evidence-scaled center-anchor strength (0.0 everywhere when the prior is off).
    prior_on = prior_frac > 0.0 or prior_floor > 0.0
    anchor: dict[int, float] = (
        {p: max(prior_floor, prior_frac * games.get(p, 0.0)) for p in players} if prior_on else {}
    )

    strength = {p: 1.0 for p in players}
    for _ in range(max_iter):
        new_strength: dict[int, float] = {}
        max_change = 0.0
        for p in players:
            # Neutral-center prior: `a_p` virtual wins + `a_p` virtual losses vs a fixed
            # strength-1 opponent → 2*a_p games in the denominator, a_p in the win count.
            a_p = anchor.get(p, 0.0)
            denom = (2.0 * a_p / (strength[p] + 1.0)) if a_p else 0.0
            for (i, j), n in pair_games.items():
                if i == p:
                    denom += n / (strength[p] + strength[j])
                elif j == p:
                    denom += n / (strength[p] + strength[i])
            eff_wins = wins[p] + a_p
            if denom <= 0.0 or eff_wins <= 0.0:
                new_strength[p] = strength[p]  # untouched (no games) — stays at prior
            else:
                new_strength[p] = eff_wins / denom
        # Renormalize to geometric mean 1 to prevent drift (keeps the anchor's fixed
        # strength-1 opponent AT the center, so the prior stays self-consistent).
        log_mean = sum(math.log(max(v, 1e-12)) for v in new_strength.values()) / len(new_strength)
        norm = math.exp(log_mean)
        for p in players:
            new_strength[p] /= norm
            max_change = max(max_change, abs(new_strength[p] - strength[p]))
        strength = new_strength
        if max_change < tol:
            break
    return strength


def _bootstrap_scores(
    players: list[int],
    matches: list[tuple[int, int]],
    bootstrap: int,
    reg: float = 0.1,
    seed: int = 12345,
    groups: list[int] | None = None,
    prior_frac: float = 0.0,
    prior_floor: float = 0.0,
) -> dict[int, list[float]]:
    """Resample the match list `bootstrap` times; return per-player Elo-score samples.

    If `groups` is given (same length as matches), resample whole BALLOT GROUPS with
    replacement instead of individual pairs — the K-1 pairs derived from one K-ballot are
    NOT independent, so per-pair resampling fake-tightens the CIs. Native pairwise votes each
    form their own singleton group. Index b across players is the SAME resample (paired)."""
    samples: dict[int, list[float]] = defaultdict(list)
    if bootstrap <= 0 or not matches:
        return samples
    rng = random.Random(seed)
    if groups is not None:
        by_group: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for m, g in zip(matches, groups):
            by_group[g].append(m)
        keys = list(by_group.keys())
        gk = len(keys)
        for _ in range(bootstrap):
            resampled: list[tuple[int, int]] = []
            for _ in range(gk):
                resampled.extend(by_group[keys[rng.randrange(gk)]])
            elo = _strength_to_elo(
                _fit_strengths(
                    players, resampled, reg=reg, prior_frac=prior_frac, prior_floor=prior_floor
                )
            )
            for pid, val in elo.items():
                samples[pid].append(val)
        return samples
    n = len(matches)
    for _ in range(bootstrap):
        resampled = [matches[rng.randrange(n)] for _ in range(n)]
        elo = _strength_to_elo(
            _fit_strengths(
                players, resampled, reg=reg, prior_frac=prior_frac, prior_floor=prior_floor
            )
        )
        for pid, val in elo.items():
            samples[pid].append(val)
    return samples


def _require_listed(players: list[int], matches: list[tuple[int, int]]) -> None:
    """Every id a match names must be a player: the MM update looks up each opponent's strength,
    so an unlisted id is not a game it can score. Name the ids instead of letting a bare KeyError
    take down the whole leaderboard (a stale generator id in the vote log)."""
    listed = set(players)
    unknown = sorted({pid for m in matches for pid in m if pid not in listed}, key=repr)
    if unknown:
        raise ValueError(f"matches reference ids not in players: {unknown}")


def _connected_boards(matches: list[tuple[int, int]]) -> list[list[int]]:
    """The players linked by any chain of games: one sorted list per group, lowest id first.

    Two groups that never met cannot be compared, but fitting them together still ties their
    scales through the shared geometric mean, so each bootstrap resample moved every group by the
    noise of the sparsest. On the site, 135 votes on two new boards widened the text board's
    intervals until models that ranked apart shared a rank."""
    root: dict[int, int] = {}

    def find(p: int) -> int:
        root.setdefault(p, p)
        while root[p] != p:
            root[p] = root[root[p]]
            p = root[p]
        return p

    for w, loser in matches:
        a, b = find(w), find(loser)
        root[max(a, b)] = min(a, b)
    boards: dict[int, list[int]] = defaultdict(list)
    for p in sorted(root):
        boards[find(p)].append(p)
    return list(boards.values())


def _fit_boards(
    boards: list[list[int]],
    matches: list[tuple[int, int]],
    bootstrap: int,
    *,
    reg: float,
    seed: int,
    groups: list[int] | None,
    prior_frac: float = 0.0,
    prior_floor: float = 0.0,
) -> tuple[dict[int, float], dict[int, list[float]]]:
    """(score, bootstrap samples) per player, each board fitted and resampled on its own."""
    point: dict[int, float] = {}
    samples: dict[int, list[float]] = {}
    for board in boards:
        members = set(board)
        keep = [i for i, (w, _loser) in enumerate(matches) if w in members]
        board_matches = matches if len(keep) == len(matches) else [matches[i] for i in keep]
        point.update(
            _strength_to_elo(
                _fit_strengths(
                    board, board_matches, reg=reg, prior_frac=prior_frac, prior_floor=prior_floor
                )
            )
        )
        samples.update(
            _bootstrap_scores(
                board,
                board_matches,
                bootstrap,
                reg=reg,
                seed=seed,
                groups=None if groups is None else [groups[i] for i in keep],
                prior_frac=prior_frac,
                prior_floor=prior_floor,
            )
        )
    return point, samples


def bradley_terry(
    players: list[int],
    matches: list[tuple[int, int]],
    bootstrap: int = 200,
    reg: float = 0.1,
    seed: int = 12345,
    groups: list[int] | None = None,
    prior_frac: float = 0.0,
    prior_floor: float = 0.0,
    ties: list[bool] | None = None,
) -> BTResult:
    """Fit Bradley-Terry and bootstrap a 95% CI on the Elo-scaled scores.

    Players no chain of games connects are fitted apart, each group centered on BT_BASE (see
    `_connected_boards`), so votes on one board never move another.

    players: all generator ids that should appear (even with 0 games).
    matches: (winner, loser) pairs; a tie arrives split into one win each way (see `ties`),
        bad votes are excluded by the caller. Self-matches (G, G) are dropped from the fit,
        the game counts and the bootstrap.
    groups: one ballot label per match, or None (each match its own group).
    prior_frac / prior_floor: evidence-scaled neutral-center prior — see
        `_fit_strengths`. Both default to 0.0 (OFF → exact MLE) so the human
        pairwise board is unchanged; the VLM-judge path opts in to keep its
        disconnected-by-construction, near-deterministic fit finite.
    ties: one flag per match, True where the match is one half of a tie the caller split into
        a win each way (`service._bt_matches_for_scope`). Both halves are fitted and resampled as
        given, but a tie is ONE game, so each half adds 1/2 to `n_games`. Without the flags a
        split tie is indistinguishable from two decisive votes and counted as two games.
    """
    matches = list(matches)  # read twice below (game counts, then the fit): take any iterable
    if ties is not None and len(ties) != len(matches):
        raise ValueError(f"ties has {len(ties)} flags for {len(matches)} matches")
    # Game counts: one per decisive vote, one per tie (1/2 per half). A self-match is no game.
    n_games: dict[int, float] = defaultdict(float)
    for i, (w, loser) in enumerate(matches):
        if w != loser:
            share = 0.5 if ties is not None and ties[i] else 1.0
            n_games[w] += share
            n_games[loser] += share

    matches, groups = _decisive_matches(matches, groups)
    _require_listed(players, matches)
    # The prior plays everyone against one fixed center, so with it on the board is all connected.
    prior_on = prior_frac > 0.0 or prior_floor > 0.0
    boards = [players] if prior_on else _connected_boards(matches)
    point, samples = _fit_boards(
        boards,
        matches,
        bootstrap,
        reg=reg,
        seed=seed,
        groups=groups,
        prior_frac=prior_frac,
        prior_floor=prior_floor,
    )
    lower, upper = dict(point), dict(point)
    for pid in point:
        vals = sorted(samples.get(pid, []))
        if vals:
            lower[pid] = vals[max(0, int(0.025 * len(vals)) - 1)]
            upper[pid] = vals[min(len(vals) - 1, int(0.975 * len(vals)))]

    return BTResult(
        # A player with no games has nothing to fit and stays at BT_BASE.
        scores={p: point.get(p, BT_BASE) for p in players},
        lower={p: lower.get(p, BT_BASE) for p in players},
        upper={p: upper.get(p, BT_BASE) for p in players},
        n_games={p: n_games.get(p, 0.0) for p in players},
    )


def rank_by_ci(bounds: list[tuple[float, float]]) -> list[int]:
    """CI-grouped 'Rank (Upper Bound)' — overlapping 95% CIs share a rank.

    bounds[i] = (lower_i, upper_i). A model j outranks i only when its lower bound
    is strictly above i's upper bound (non-overlapping intervals), so
    rank_i = 1 + #{ j : lower_j > upper_i }. Mirrors LMArena's 'Rank (UB)': models
    that are not statistically separable share a rank number.
    """
    return [1 + sum(1 for (lo_j, _hi_j) in bounds if lo_j > hi_i) for (_lo_i, hi_i) in bounds]


@dataclass
class SignificanceResult:
    """Pairwise superiority probabilities from the paired bootstrap."""

    order: list[int]  # players ranked by point score, best first
    scores: dict[int, float]  # Elo-scaled BT point scores
    p_better: dict[tuple[int, int], float]  # P(score_i > score_j) over resamples
    p_beats_next: dict[int, float | None]  # P(beats the next-ranked player); None for last


def significance_matrix(
    players: list[int],
    matches: list[tuple[int, int]],
    bootstrap: int = 200,
    reg: float = 0.1,
    seed: int = 12345,
    groups: list[int] | None = None,
) -> SignificanceResult:
    """Bootstrap P(A ranks above B) for every pair — answers "is A *meaningfully* ahead?".

    `groups` mirrors `bradley_terry`: when given, whole ballot groups are resampled
    together so correlated K-wise-derived pairs don't fake-tighten the probabilities.
    Self-matches are dropped and each connected board is fitted alone, as in `bradley_terry`.
    Players on different boards never met, so their pair stays at the uninformative 0.5.
    """
    matches, groups = _decisive_matches(matches, groups)
    _require_listed(players, matches)
    boards = _connected_boards(matches)
    board_of = {pid: n for n, board in enumerate(boards) for pid in board}
    fitted, samples = _fit_boards(boards, matches, bootstrap, reg=reg, seed=seed, groups=groups)
    point = {p: fitted.get(p, BT_BASE) for p in players}
    order = sorted(players, key=lambda p: point[p], reverse=True)

    p_better: dict[tuple[int, int], float] = {}
    for i in players:
        for j in players:
            if i == j:
                continue
            si, sj = samples.get(i, []), samples.get(j, [])
            if not si or not sj or board_of[i] != board_of[j]:
                p_better[(i, j)] = 0.5  # no bootstrap data, or never comparable → uninformative
                continue
            wins = sum(1.0 for a, b in zip(si, sj) if a > b)
            wins += 0.5 * sum(1.0 for a, b in zip(si, sj) if a == b)
            p_better[(i, j)] = wins / len(si)

    p_beats_next: dict[int, float | None] = {}
    for idx, p in enumerate(order):
        nxt = order[idx + 1] if idx + 1 < len(order) else None
        p_beats_next[p] = p_better.get((p, nxt), 0.5) if nxt is not None else None

    return SignificanceResult(
        order=order, scores=point, p_better=p_better, p_beats_next=p_beats_next
    )
