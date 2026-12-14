"""`app.main._group_rank_judge_rows`: the exact rank and CI-bar geometry of a judge board (#195).

The function ranks and lays out each paradigm on its own. Every expected number below is worked
by hand from its formulas, with the paradigm's own lo/hi: left = 100 * (lower - lo) / span,
width = 100 * (upper - lower) / span, point = 100 * (score - lo) / span, each rounded to one
decimal, and span = (hi - lo) or 1.0. The bounds are chosen so that most rounded values differ
from their unrounded ones, so a change to any rounding shows.
"""

from __future__ import annotations

from app.main import _group_rank_judge_rows


def _row(name, paradigm, score, lower, upper):
    return {
        "generator": name,
        "paradigm": paradigm,
        "bt_score": score,
        "bt_lower": lower,
        "bt_upper": upper,
    }


def test_each_paradigm_is_ranked_and_laid_out_on_its_own():
    rows = [
        # Input order is not the output order: paradigms come out sorted, rows by score desc.
        _row("D", "text_native", 500.5, 500.0, 500.0),
        _row("A", "image_recon", 1000.0, 980.0, 1020.0),
        _row("C", "image_recon", 950.5, 900.3, 1000.1),
        _row("B", "image_recon", 1100.0, 1090.0, 1110.0),
    ]

    out = _group_rank_judge_rows(rows)

    # image_recon: lo = 900.3, hi = 1110.0, span = 209.7.
    # B's CI clears both others, so A and C (whose CIs B's lower bound clears) are both rank 2:
    # only B's lower bound (1090) is above A's upper (1020) and C's upper (1000.1).
    assert out == [
        {
            **_row("B", "image_recon", 1100.0, 1090.0, 1110.0),
            "rank": 1,
            "ci_left": 90.5,  # 100 * 189.7 / 209.7 = 90.46...
            "ci_width": 9.5,  # 100 * 20 / 209.7 = 9.537...
            "ci_point": 95.2,  # 100 * 199.7 / 209.7 = 95.23...
            "ci_lo": 900.3,
            "ci_hi": 1110.0,
        },
        {
            **_row("A", "image_recon", 1000.0, 980.0, 1020.0),
            "rank": 2,
            "ci_left": 38.0,  # 100 * 79.7 / 209.7 = 38.006...
            "ci_width": 19.1,  # 100 * 40 / 209.7 = 19.074...
            "ci_point": 47.5,  # 100 * 99.7 / 209.7 = 47.544...
            "ci_lo": 900.3,
            "ci_hi": 1110.0,
        },
        {
            **_row("C", "image_recon", 950.5, 900.3, 1000.1),
            "rank": 2,
            "ci_left": 0.0,
            "ci_width": 47.6,  # 100 * 99.8 / 209.7 = 47.591...
            "ci_point": 23.9,  # 100 * 50.2 / 209.7 = 23.939...
            "ci_lo": 900.3,
            "ci_hi": 1110.0,
        },
        # text_native alone, with a zero-width CI: span falls back to 1.0, so nothing divides by
        # zero and the point sits 100 * 0.5 / 1.0 to the right of it.
        {
            **_row("D", "text_native", 500.5, 500.0, 500.0),
            "rank": 1,
            "ci_left": 0.0,
            "ci_width": 0.0,
            "ci_point": 50.0,
            "ci_lo": 500.0,
            "ci_hi": 500.0,
        },
    ]


def test_the_domain_endpoints_keep_one_decimal():
    """ci_lo / ci_hi are rounded to one decimal, not to whole numbers and not left raw."""
    out = _group_rank_judge_rows(
        [_row("A", "agentic", 10.26, 10.24, 10.66), _row("B", "agentic", 10.4, 10.34, 10.46)]
    )
    assert [(r["generator"], r["ci_lo"], r["ci_hi"]) for r in out] == [
        ("B", 10.2, 10.7),
        ("A", 10.2, 10.7),
    ]


def test_no_rows_is_no_board():
    assert _group_rank_judge_rows([]) == []
