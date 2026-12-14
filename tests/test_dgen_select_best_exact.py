"""Exact choices for `dgen._select_best`, which picks the D-Gen round promoted to the arena
(#195). Each test checks which round object comes back (by identity), so the validity filter and
each part of the tie-break are pinned on their own."""

from __future__ import annotations

from app.dgen import _select_best


def _r(n, fid, *, status="ok", cat="complete", score=True):
    return {
        "round": n,
        "status": status,
        "comp_cat": cat,
        "score": ({"fidelity": fid} if score else None),
    }


def test_highest_fidelity_wins_regardless_of_completeness_or_order():
    a, b, c = _r(0, 0.25, cat="complete"), _r(1, 0.75, cat="fragment"), _r(2, 0.5)
    assert _select_best([a, b, c]) is b


def test_fidelity_tie_prefers_complete_then_the_earliest_round():
    a = _r(0, 0.5, cat="partial-organism")
    b = _r(1, 0.5, cat="complete")
    c = _r(2, 0.5, cat="complete")
    assert _select_best([a, b, c]) is b
    assert _select_best([c, b, a]) is b
    # no complete round: the earliest wins
    d, e = _r(3, 0.5, cat="fragment"), _r(4, 0.5, cat="fragment")
    assert _select_best([e, d]) is d


def test_rounds_that_are_not_ok_or_have_no_score_or_fidelity_are_skipped():
    bad_status = _r(0, 1.0, status="error")
    render_err = _r(1, 1.0, status="render_error")
    no_score = _r(2, 1.0, score=False)
    empty_score = {"round": 3, "status": "ok", "comp_cat": "complete", "score": {}}
    no_fid = _r(4, None)
    good = _r(5, 0.0, cat="fragment")
    assert _select_best([bad_status, render_err, no_score, empty_score, no_fid, good]) is good
    assert _select_best([bad_status, render_err, no_score, empty_score, no_fid]) is None
    assert _select_best([]) is None
