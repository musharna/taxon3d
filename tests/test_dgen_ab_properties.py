"""Hypothesis properties for `app/dgen_ab.py`, the independent cross-judge A/B.

Each test states an invariant the module documents and lets Hypothesis look for a breaking input:
the parser only ever answers A, B or None and never raises on text; a reply that starts with a
letter is that letter; a letter wrapped in quotes, brackets or markdown is read (regression: tests/test_dgen_ab_parse_wrapped.py);
the two-order verdict is "refined"/"baseline" only when both orders agree and is mirrored by
swapping the letters; the aggregate is a pure count that ignores row order and adds up; and the
composite is the two sheets side by side at one height under a label strip. No network, GPU or
Blender: the judge is a lambda and the sheets are tiny in-memory PNGs. Derandomized and bounded,
with no example database, so every run is the same run.
"""

from __future__ import annotations

import io

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

from app.dgen_ab import (
    _LABEL_H,
    _WRAP,
    _parse_ab,
    aggregate,
    composite_ab,
    judge_pair,
    verdict_both_orders,
)


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )


FAST = _settings(300)
SLOW = _settings(40)

PICKS = st.sampled_from(["A", "B", None])
_FLIP = {"A": "B", "B": "A", None: None}
VERDICTS = ("refined", "baseline", "inconsistent")


# --- _parse_ab / judge_pair -------------------------------------------------------------------


@FAST
@given(st.one_of(st.none(), st.text()))
def test_parse_answers_only_a_b_or_none(reply):
    assert _parse_ab(reply) in ("A", "B", None)


@FAST
@given(st.sampled_from("AaBb"), st.text())
def test_a_reply_that_starts_with_a_letter_is_that_letter(letter, rest):
    assert _parse_ab(letter + rest) == letter.upper()
    assert _parse_ab("  \n" + letter + rest) == letter.upper()


@FAST
@given(
    st.sampled_from("AaBb"),
    st.text(alphabet=_WRAP, min_size=1, max_size=4),
    st.text(alphabet=_WRAP, max_size=4),
)
def test_a_wrapped_letter_alone_is_that_letter(letter, left, right):
    # left is non-empty, so the first character is never the letter: the fallback must find it
    assert _parse_ab(left + letter + right) == letter.upper()


@FAST
@given(
    st.lists(
        st.text(alphabet="cdefghijklmnopqrstuvwxyz", min_size=2, max_size=8), min_size=1, max_size=6
    ),
    st.sampled_from("AaBb"),
    st.text(alphabet=_WRAP, max_size=3),
    st.text(alphabet=_WRAP, max_size=3),
)
def test_the_last_standalone_letter_after_words_is_read(words, letter, left, right):
    # words carry no a/b, so the first letter is never A/B and no earlier token competes
    reply = " ".join(words) + " " + left + letter + right
    assert _parse_ab(reply) == letter.upper()


@FAST
@given(st.text(alphabet=st.characters(blacklist_characters="AaBb")))
def test_a_reply_with_no_a_or_b_is_no_pick(reply):
    assert _parse_ab(reply) is None


@FAST
@given(st.one_of(st.none(), st.text()), st.text(), st.text())
def test_judge_pair_is_the_parse_of_the_reply(reply, taxon, common):
    seen = []

    def vision(prompt, png):
        seen.append((prompt, png))
        return reply

    assert judge_pair(vision, b"png", taxon, common) == _parse_ab(reply)
    assert len(seen) == 1 and seen[0][1] == b"png"
    assert taxon in seen[0][0] and common in seen[0][0]


# --- verdict_both_orders ----------------------------------------------------------------------


@FAST
@given(PICKS, PICKS)
def test_verdict_needs_both_orders_to_agree(p1, p2):
    v = verdict_both_orders(p1, p2)
    assert v in VERDICTS
    assert (v == "refined") == (p1 == "B" and p2 == "A")
    assert (v == "baseline") == (p1 == "A" and p2 == "B")


@FAST
@given(PICKS, PICKS)
def test_swapping_the_letters_swaps_the_winner(p1, p2):
    mirror = {"refined": "baseline", "baseline": "refined", "inconsistent": "inconsistent"}
    assert verdict_both_orders(_FLIP[p1], _FLIP[p2]) == mirror[verdict_both_orders(p1, p2)]


@FAST
@given(st.sampled_from(["A", "B"]))
def test_a_judge_that_always_names_one_position_is_inconsistent(pick):
    # pure position bias: the same letter in both orders is never a win for either model
    assert verdict_both_orders(pick, pick) == "inconsistent"


# --- aggregate --------------------------------------------------------------------------------

ROWS = st.lists(
    st.fixed_dictionaries(
        {},
        optional={
            "bucket": st.sampled_from(["ab", "repair", "no-refinement", "error", "other"]),
            "verdict": st.sampled_from([*VERDICTS, "other"]),
        },
    ),
    max_size=30,
)


@FAST
@given(ROWS)
def test_aggregate_counts_match_the_rows(rows):
    a = aggregate(rows)
    ab = [r for r in rows if r.get("bucket") == "ab"]
    assert a["n_ab"] == len(ab)
    for v in VERDICTS:
        assert a[v] == sum(1 for r in ab if r.get("verdict") == v)
    assert a["refined"] + a["baseline"] + a["inconsistent"] <= a["n_ab"]
    assert a["n_ab"] + a["repairs"] + a["no_refinement"] <= len(rows)
    if a["n_ab"]:
        assert a["refined_rate"] == a["refined"] / a["n_ab"]
        assert 0.0 <= a["refined_rate"] <= 1.0
    else:
        assert a["refined_rate"] is None


@FAST
@given(ROWS, st.randoms(use_true_random=False))
def test_aggregate_ignores_row_order_and_does_not_mutate(rows, rnd):
    before = [dict(r) for r in rows]
    shuffled = list(rows)
    rnd.shuffle(shuffled)
    assert aggregate(shuffled) == aggregate(rows)
    assert rows == before


@FAST
@given(ROWS, ROWS)
def test_aggregate_counts_add_up_over_concatenation(xs, ys):
    a, b, ab = aggregate(xs), aggregate(ys), aggregate(xs + ys)
    for k in ("n_ab", "refined", "baseline", "inconsistent", "repairs", "no_refinement"):
        assert ab[k] == a[k] + b[k]


# --- composite_ab -----------------------------------------------------------------------------

SIDE = st.integers(min_value=1, max_value=24)
COLOR = st.tuples(*(st.integers(0, 255),) * 3)


def _png(w, h, color, mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, (w, h), color if mode == "RGB" else (*color, 255)).save(buf, format="PNG")
    return buf.getvalue()


@SLOW
@given(SIDE, SIDE, SIDE, SIDE, COLOR, COLOR, st.sampled_from(["RGB", "RGBA"]))
def test_composite_is_both_sheets_at_one_height(wa, ha, wb, hb, ca, cb, mode):
    out = Image.open(io.BytesIO(composite_ab(_png(wa, ha, ca, mode), _png(wb, hb, cb, mode))))
    h = max(ha, hb)
    wa2 = wa if ha == h else round(wa * h / ha)
    wb2 = wb if hb == h else round(wb * h / hb)
    assert out.format == "PNG" and out.mode == "RGB"
    assert out.size == (wa2 + wb2, h + _LABEL_H)
    # a solid sheet stays solid when scaled: every pixel of each half is its sheet's colour
    left = out.crop((0, _LABEL_H, wa2, h + _LABEL_H))
    right = out.crop((wa2, _LABEL_H, wa2 + wb2, h + _LABEL_H))
    assert left.getcolors() == [(wa2 * h, ca)]
    assert right.getcolors() == [(wb2 * h, cb)]


@SLOW
@given(SIDE, SIDE, COLOR, COLOR)
def test_swapping_the_sheets_mirrors_the_halves(w, h, ca, cb):
    ab = Image.open(io.BytesIO(composite_ab(_png(w, h, ca), _png(w, h, cb))))
    ba = Image.open(io.BytesIO(composite_ab(_png(w, h, cb), _png(w, h, ca))))
    box_l, box_r = (0, _LABEL_H, w, h + _LABEL_H), (w, _LABEL_H, 2 * w, h + _LABEL_H)
    assert ab.crop(box_l).tobytes() == ba.crop(box_r).tobytes()
    assert ab.crop(box_r).tobytes() == ba.crop(box_l).tobytes()
