"""app/og.py on its own: the share-card drawing helpers and the honesty logic, edge inputs first.

Pure PIL, no DB, no network. Each regression test below failed on the code before its fix and
sits beside a positive control showing the ordinary path still does what it did. The property
tests at the bottom are derandomized, like tests/test_property_fuzz.py.
"""

from __future__ import annotations

import io
import logging

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image, ImageFont

from app import og

INNER = og.W - 2 * og.MARGIN

_SETTINGS = settings(
    max_examples=40,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


class _TextLog:
    """Records every `text` call on the card's ImageDraw, then makes it on the real one."""

    def __init__(self, draw):
        self._draw = draw
        self.texts: list[tuple[str, object]] = []

    def text(self, xy, text, *args, **kwargs):
        self.texts.append((text, kwargs.get("font")))
        return self._draw.text(xy, text, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._draw, name)


@pytest.fixture
def drawn(monkeypatch):
    """Patch `og.new_card` so a test can read back the strings a card drew (and their fonts)."""
    logs: list[_TextLog] = []
    real = og.new_card

    def new_card():
        img, d = real()
        logs.append(_TextLog(d))
        return img, logs[-1]

    monkeypatch.setattr(og, "new_card", new_card)
    return logs


def _model_card(**over) -> bytes:
    facts = dict(
        name="Plain Model",
        modality="Sketch→3D",
        bt_score=1180.0,
        rank=1,
        rank_of=4,
        votes=40,
        firm=True,
        firm_label="firm",
    )
    facts.update(over)
    return og.render_model_card(**facts)


def _is_card_png(png: bytes) -> bool:
    img = Image.open(io.BytesIO(png))
    return png[:8] == b"\x89PNG\r\n\x1a\n" and img.size == (og.W, og.H)


# ------------------------------------------------------------------ a line break in a drawn name


@pytest.mark.parametrize(
    "name",
    # "\n" made PIL raise ValueError; "\r", "\x1c"-"\x1e", "\x85" and U+2029 made raqm raise
    # RuntimeError("raqm_layout() failed.") where PIL is built with raqm (found by the property
    # test below).
    [
        "Line one\nLine two",
        "CR\r\nLF",
        "Tab\there",
        "U+2028\u2028x",
        "Rec\x1esep",
        "NEL\x85x",
        "P\u2029x",
    ],
)
def test_model_card_draws_a_name_with_a_line_break_on_one_line(drawn, name):
    """PIL's `textlength` raises ValueError on any text holding "\\n", so a generator name with a
    line break 500'd /og/models/{slug}.png. The name is a one-line headline: drawn on one line."""
    assert _is_card_png(_model_card(name=name))
    texts = [t for t, _ in drawn[0].texts]
    assert " ".join(name.split()) in texts
    assert not any("\n" in t or "\r" in t for t in texts)


def test_model_card_draws_a_modality_with_a_line_break_on_one_line(drawn):
    assert _is_card_png(_model_card(modality="Image→3D\nreconstruction"))
    assert "Image→3D reconstruction" in [t for t, _ in drawn[0].texts]


def test_leaderboard_card_draws_a_scope_with_a_line_break_on_one_line(drawn):
    png = og.render_leaderboard_card(
        scope_label="Fungi\nand lichens", n_models=3, n_methods=2, votes=9
    )
    assert _is_card_png(png)
    assert "Fungi and lichens leaderboard" in [t for t, _ in drawn[0].texts]


def test_a_plain_name_and_modality_are_drawn_unchanged(drawn):
    """Positive control: ordinary text, inner single spaces and non-ASCII included, is untouched."""
    _model_card(name="Hunyuan3D 2.1 — Ünïcode", modality="Image→3D reconstruction")
    texts = [t for t, _ in drawn[0].texts]
    assert "Hunyuan3D 2.1 — Ünïcode" in texts
    assert "Image→3D reconstruction" in texts


# ------------------------------------------------------------------ fit_font keeps its floor


def test_fit_font_never_goes_below_min_size_when_the_span_is_odd():
    """The loop stepped by 2 from `max_size`, so an odd span (75 → 40) stepped past the floor to 39
    when the text did not fit even at the minimum."""
    _, d = og.new_card()
    assert og.fit_font(d, "W" * 400, True, 75, 40, 100).size == 40


def test_fit_font_even_span_reaches_min_and_short_text_keeps_max():
    _, d = og.new_card()
    assert og.fit_font(d, "W" * 400, True, 76, 40, 100).size == 40
    assert og.fit_font(d, "Hi", True, 75, 40, 1000).size == 75


# ------------------------------------------------------------------ the font fallback keeps its size


def test_font_fallback_keeps_the_requested_size_and_says_so(monkeypatch, caplog):
    """With no DejaVu on disk, `ImageFont.load_default()` was called without a size, so every
    heading on every card came out at PIL's 10px default and nothing said why."""
    monkeypatch.setattr(og, "_FONTS", {})
    monkeypatch.setattr(og.glob, "glob", lambda *a, **k: [])
    with caplog.at_level(logging.WARNING, logger="app.og"):
        f = og.font(True, 76)
    assert f.size == 76
    assert og.font(True, 76) is f  # cached
    assert any("DejaVuSans-Bold.ttf" in r.getMessage() for r in caplog.records)


def test_font_resolves_dejavu_when_it_is_on_disk(monkeypatch):
    """Positive control: the real lookup still finds a DejaVu face at the requested size."""
    monkeypatch.setattr(og, "_FONTS", {})
    f = og.font(False, 26)
    assert isinstance(f, ImageFont.FreeTypeFont)
    assert f.size == 26
    assert "DejaVu" in f.getname()[0]


# ------------------------------------------------------------------ votes that do not (yet) rank


def _unranked(votes: int) -> dict:
    return og.model_standing(
        modality="Sketch→3D",
        rank=None,
        rank_of=0,
        bt_score=None,
        votes=votes,
        firm=False,
        firm_label="",
    )


def test_unranked_model_with_votes_is_not_said_to_have_none():
    """A 'both bad' vote counts toward a model's votes (`service.apply_vote` bumps
    `n_comparisons`) but never enters the Bradley–Terry fit, so a model can have votes and no
    rank. The card, its sub-line and the og:description all said "No blind votes yet"."""
    st_ = _unranked(3)
    assert st_["rated"] is False and st_["rank_text"] is None
    assert "no blind votes" not in st_["sub"].lower()
    assert "3 blind votes" in st_["sub"]
    desc = og.share_description(
        name="M", modality="Sketch→3D", standing=st_, bt_score=None, votes=3
    )
    assert "no blind votes" not in desc.lower()
    assert "3 blind votes" in desc
    assert _unranked(1)["sub"].startswith("1 blind vote ")


def test_unranked_card_with_votes_draws_the_count(drawn):
    _model_card(rank=None, rank_of=0, bt_score=None, votes=3, firm=False)
    texts = " | ".join(t for t, _ in drawn[0].texts)
    assert "No blind votes" not in texts
    assert "3 blind votes" in texts


def test_unranked_model_with_no_votes_still_says_none(drawn):
    """Positive control: zero votes keeps the original wording on the card and in the text."""
    st_ = _unranked(0)
    assert st_["sub"] == "No blind votes yet in Sketch→3D — evaluation in progress"
    desc = og.share_description(
        name="M", modality="Sketch→3D", standing=st_, bt_score=None, votes=0
    )
    assert "no blind votes yet, so no rank" in desc
    _model_card(rank=None, rank_of=0, bt_score=None, votes=0, firm=False)
    assert "No blind votes yet — this model is still being evaluated." in [
        t for t, _ in drawn[0].texts
    ]


# ------------------------------------------------------------------ one vote, one model


def test_one_vote_and_one_model_are_singular(drawn):
    st_ = og.model_standing(
        modality="Sketch→3D",
        rank=1,
        rank_of=1,
        bt_score=1000.0,
        votes=1,
        firm=False,
        firm_label="29 more votes → firm",
    )
    desc = og.share_description(
        name="M", modality="Sketch→3D", standing=st_, bt_score=1000.0, votes=1
    )
    assert "from 1 blind human vote," in desc
    _model_card(rank=1, rank_of=1, bt_score=1000.0, votes=1, firm=False, firm_label="x")
    og.render_leaderboard_card(scope_label="Taxon3D", n_models=1, n_methods=1, votes=1)
    model_texts = [t for t, _ in drawn[0].texts]
    board_texts = [t for t, _ in drawn[1].texts]
    assert "blind human vote" in model_texts
    assert "model ranked" in board_texts and "blind human vote" in board_texts


def test_many_votes_and_models_stay_plural(drawn):
    st_ = og.model_standing(
        modality="Sketch→3D",
        rank=1,
        rank_of=3,
        bt_score=1000.0,
        votes=40,
        firm=True,
        firm_label="firm",
    )
    desc = og.share_description(
        name="M", modality="Sketch→3D", standing=st_, bt_score=1000.0, votes=40
    )
    assert "from 40 blind human votes," in desc
    _model_card()
    og.render_leaderboard_card(scope_label="Taxon3D", n_models=12, n_methods=3, votes=40)
    assert "blind human votes" in [t for t, _ in drawn[0].texts]
    assert "models ranked" in [t for t, _ in drawn[1].texts]


# ------------------------------------------------------------------ the sub-line stays on the card


def test_sub_line_with_a_long_unregistered_modality_stays_inside_the_card(drawn):
    """`modality` falls back to the raw `Generator.paradigm` when it has no display name; the
    unrated sub-line embeds it and was drawn untruncated, off the right edge of the card."""
    _model_card(modality="an_unregistered_paradigm_" * 4, rank=None, bt_score=None, votes=0)
    _, d = og.new_card()
    for text, f in drawn[0].texts:
        assert d.textlength(text, font=f) <= INNER, text


# ------------------------------------------------------------------ _truncate


def test_truncate_keeps_text_that_fits_and_cuts_text_that_does_not():
    _, d = og.new_card()
    f = og.font(True, 40)
    assert og._truncate(d, "Short", f, INNER) == "Short"
    cut = og._truncate(d, "W" * 200, f, 300)
    assert cut.endswith("…") and d.textlength(cut, font=f) <= 300
    assert set(cut[:-1]) == {"W"}


@pytest.mark.parametrize(
    "text",
    ["W" * 60, "il.,'" * 20, "AVAToTyWA" * 9, "Rosa × damascena (whole plant) " * 3, "é̂" * 40],
)
def test_truncate_cuts_where_dropping_one_character_at_a_time_would(text):
    """Bisection relies on a prefix never narrowing as it grows; checked on the real font, with
    kerned pairs and zero-width marks, against the longest fitting prefix found by trying all."""
    _, d = og.new_card()
    f = og.font(True, 40)
    full = d.textlength(text, font=f)
    for width in range(0, int(full), 37):
        fitting = [n for n in range(len(text)) if d.textlength(text[:n] + "…", font=f) <= width]
        assert og._truncate(d, text, f, width) == text[: max(fitting, default=0)] + "…"


# ------------------------------------------------------------------ the default card


def test_default_card_is_a_1200x630_canvas_with_the_accent_rule():
    img = og.render_default_card()
    assert img.size == (og.W, og.H)
    assert img.getpixel((600, 2)) == og.ACCENT
    assert img.getpixel((5, 620)) == og.BG


# ------------------------------------------------------------------ properties

_ints = st.integers(min_value=-5, max_value=10**6)
_opt_rank = st.none() | st.integers(min_value=1, max_value=500)
_opt_score = st.none() | st.floats(min_value=-1e4, max_value=1e4, allow_nan=False)


@_SETTINGS
@given(
    modality=st.text(max_size=40),
    rank=_opt_rank,
    rank_of=st.none() | st.integers(min_value=0, max_value=500),
    bt=_opt_score,
    votes=_ints,
    firm=st.booleans(),
    label=st.text(max_size=20),
    name=st.text(max_size=40),
)
def test_standing_and_description_invariants(modality, rank, rank_of, bt, votes, firm, label, name):
    s = og.model_standing(
        modality=modality,
        rank=rank,
        rank_of=rank_of,
        bt_score=bt,
        votes=votes,
        firm=firm,
        firm_label=label,
    )
    rated = votes > 0 and rank is not None and bt is not None
    assert s["rated"] is rated
    assert s["scope"] == f"in {modality}"
    assert s["chip"] == ("FIRM" if s["firm"] else ("PROVISIONAL" if rated else "AWAITING VOTES"))
    if rated:
        assert s["firm"] is firm
        assert s["rank_text"].startswith(f"#{rank}")
        assert s["headline"] == f"{s['rank_text']} in {modality}"
        assert str(votes) in s["sub"]
    else:
        # No rank is ever stated, and a vote count is never denied.
        assert s["firm"] is False and s["rank_text"] is None
        assert s["headline"] == "Not yet ranked"
        assert ("No blind votes yet" in s["sub"]) is (votes <= 0)
    desc = og.share_description(name=name, modality=modality, standing=s, bt_score=bt, votes=votes)
    assert desc.startswith(f"{name} — ")
    assert ("provisional" in desc) is (rated and not firm)


@_SETTINGS
@given(
    text=st.text(max_size=60),
    max_size=st.integers(min_value=10, max_value=80),
    span=st.integers(min_value=0, max_value=40),
    width=st.integers(min_value=1, max_value=1200),
)
def test_fit_font_stays_within_its_bounds(text, max_size, span, width):
    _, d = og.new_card()
    text = og._single_line(text)
    lo = max(1, max_size - span)
    f = og.fit_font(d, text, True, max_size, lo, width)
    assert lo <= f.size <= max_size
    assert f.size == lo or d.textlength(text, font=f) <= width


@_SETTINGS
@given(text=st.text(max_size=80), width=st.integers(min_value=0, max_value=1200))
def test_truncate_is_a_prefix_that_fits(text, width):
    _, d = og.new_card()
    f = og.font(False, 26)
    text = og._single_line(text)
    out = og._truncate(d, text, f, width)
    if out == text:
        assert d.textlength(text, font=f) <= width
    else:
        assert out.endswith("…") and text.startswith(out[:-1])
        if d.textlength("…", font=f) <= width:
            assert d.textlength(out, font=f) <= width


@settings(_SETTINGS, max_examples=15)
@given(
    name=st.text(max_size=60),
    modality=st.text(max_size=40),
    rank=_opt_rank,
    bt=_opt_score,
    votes=_ints,
    firm=st.booleans(),
)
def test_model_card_always_renders_a_card(name, modality, rank, bt, votes, firm):
    assert _is_card_png(
        og.render_model_card(
            name=name,
            modality=modality,
            bt_score=bt,
            rank=rank,
            rank_of=rank and rank + 3,
            votes=votes,
            firm=firm,
            firm_label="x",
        )
    )


@settings(_SETTINGS, max_examples=15)
@given(
    scope=st.text(max_size=40),
    n_models=st.integers(min_value=0, max_value=10**4),
    n_methods=st.integers(min_value=0, max_value=20),
    votes=st.integers(min_value=0, max_value=10**8),
)
def test_leaderboard_card_always_renders_a_card(scope, n_models, n_methods, votes):
    assert _is_card_png(
        og.render_leaderboard_card(
            scope_label=scope, n_models=n_models, n_methods=n_methods, votes=votes
        )
    )


def test_rated_card_without_a_board_size_draws_the_bare_rank(drawn):
    """`rank_of` falsy: the rank is stated alone ("#3"), never as "#3 of 0" or "of None"."""
    st_ = og.model_standing(
        modality="Sketch→3D",
        rank=3,
        rank_of=0,
        bt_score=1.0,
        votes=40,
        firm=True,
        firm_label="firm",
    )
    assert st_["rank_text"] == "#3" and st_["headline"] == "#3 in Sketch→3D"
    _model_card(rank=3, rank_of=None)
    texts = [t for t, _ in drawn[0].texts]
    assert "#3" in texts and not any(t.startswith("of ") for t in texts)
    _model_card(rank=3, rank_of=7)
    assert "of 7" in [t for t, _ in drawn[1].texts]  # positive control
