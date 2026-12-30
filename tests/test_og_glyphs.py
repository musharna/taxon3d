"""Every character a share card draws is one the card's font can actually draw.

The cards are the product's face on social media and nobody on the team sees one in the course
of using the site, so a glyph the font lacks is invisible until it is public. That is what
happened: the deployed image carried no font file at all, `app.og.font` fell back to PIL's
bundled face, and both `Bradley–Terry` (en dash) and `Image→3D` (arrow) unfurled with a .notdef
box where the character should be. The Dockerfile keeps the font in the image; this keeps the
TEXT within what a font can be expected to carry, so a future string with a typographic
character that DejaVu lacks fails here instead of on X.

The detector compares each character's rendering against a character the font certainly does
not have (a CJK ideograph): if they come out as the same pixels, what was drawn is the
missing-glyph box, not the character asked for.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw

from app import og

#: Not in DejaVu Sans and not in PIL's fallback: whatever a font draws for this IS its .notdef.
_DEFINITELY_ABSENT = "\u4e2d"


def _glyph(font, ch: str) -> bytes:
    img = Image.new("L", (120, 120), 0)
    ImageDraw.Draw(img).text((10, 10), ch, font=font, fill=255)
    return img.tobytes()


def missing_glyphs(text: str, font) -> list[str]:
    """The characters of `text` that `font` draws as its missing-glyph box."""
    notdef = _glyph(font, _DEFINITELY_ABSENT)
    return sorted({ch for ch in text if ch.strip() and _glyph(font, ch) == notdef})


class _TextLog:
    """Stands in for the card's ImageDraw and writes down every (text, font) pair drawn."""

    def __init__(self, draw):
        self._draw = draw
        self.drawn: list[tuple[str, object]] = []

    def __getattr__(self, name):
        method = getattr(self._draw, name)
        if name != "text":
            return method

        def text(xy, s, *args, font=None, **kwargs):
            self.drawn.append((s, font))
            return method(xy, s, *args, font=font, **kwargs)

        return text


def _text_drawn_by(monkeypatch, render) -> list[tuple[str, object]]:
    logs = []
    real_new_card = og.new_card

    def new_card():
        img, d = real_new_card()
        logs.append(_TextLog(d))
        return img, logs[-1]

    monkeypatch.setattr(og, "new_card", new_card)
    out = render()
    if isinstance(out, bytes):
        Image.open(io.BytesIO(out)).load()  # the PNG is real, not just a call log
    (log,) = logs
    assert log.drawn, "the card drew no text at all"
    return log.drawn


def _cards():
    """One renderer per card the site serves, with facts that exercise the typography."""
    yield (
        "leaderboard",
        lambda: og.render_leaderboard_card(
            scope_label="Taxon3D", n_models=12, n_methods=3, votes=12345
        ),
    )
    yield (
        "model",
        lambda: og.render_model_card(
            name="Meshy v6",
            modality="Image→3D reconstruction",
            rank=2,
            rank_of=16,
            bt_score=1543.0,
            votes=140,
            firm=True,
            firm_label="30+ votes",
        ),
    )
    yield "default", og.render_default_card


@pytest.mark.parametrize("card", [c for c, _ in _cards()])
def test_every_card_draws_only_characters_its_font_has(monkeypatch, card):
    render = dict(_cards())[card]
    monkeypatch.setattr(og, "_FONTS", {})
    bad = {s: missing_glyphs(s, f) for s, f in _text_drawn_by(monkeypatch, render)}
    assert not {s: m for s, m in bad.items() if m}


def test_the_detector_catches_the_fallback_font_this_bug_shipped_with(monkeypatch):
    """Control: with no font file on disk — the state the deployed image was in — the same
    check FAILS, and names the en dash. A detector that cannot fail proves nothing above."""
    monkeypatch.setattr(og, "_FONTS", {})
    monkeypatch.setattr(og.glob, "glob", lambda *a, **k: [])
    drawn = _text_drawn_by(monkeypatch, dict(_cards())["leaderboard"])
    found = {ch for s, f in drawn for ch in missing_glyphs(s, f)}
    assert "\u2013" in found, found
    # ...and the same strings are clean once a real font is resolved (positive control).
    monkeypatch.undo()
    monkeypatch.setattr(og, "_FONTS", {})
    clean = {
        ch
        for s, f in _text_drawn_by(monkeypatch, dict(_cards())["leaderboard"])
        for ch in missing_glyphs(s, f)
    }
    assert not clean, clean


def test_both_faces_resolve_to_a_real_font_not_the_fallback(monkeypatch):
    """Regular and bold are two files, found by two searches, each with its own fallback.

    Having one says nothing about the other, and the arrow this PR exists to fix is drawn bold
    (`render_model_card` sets the modality in bold), so a check that only knows about the
    regular face would miss the exact character class that shipped broken. A resolved face
    carries a `str` path; PIL's fallback carries a BytesIO.
    """
    monkeypatch.setattr(og, "_FONTS", {})
    assert [b for b in (False, True) if not isinstance(og.font(b, 30).path, str)] == []

    # Control: with the lookup emptied — the state the deployed image was in — both faces fail
    # this check, so it is capable of failing.
    monkeypatch.setattr(og, "_FONTS", {})
    monkeypatch.setattr(og.glob, "glob", lambda *a, **k: [])
    assert [b for b in (False, True) if not isinstance(og.font(b, 30).path, str)] == [False, True]


def test_the_wordmark_is_the_name_the_site_uses(monkeypatch):
    """The card used to introduce the product as BIO 3D ARENA, a name retired before launch."""
    assert og.WORDMARK == "TAXON3D"
    for card, render in _cards():
        drawn = [s for s, _ in _text_drawn_by(monkeypatch, render)]
        assert og.WORDMARK in drawn, card
        assert not [s for s in drawn if "ARENA" in s], card
