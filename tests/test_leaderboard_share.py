"""The leaderboard is the most linkable page on the site, so it carries the same growth loop the
per-model pages have: a share control (copy-link + X-intent) and a branded Open Graph card that
unfurls when the link is posted. The card is kingdom-scoped and states NO cross-method ranking —
every board ranks one paradigm (disconnected match pools), so a single "top model" would be a
claim the ranking math does not back.
"""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import og
from app.database import init_db
from app.main import app


def setup_module(_m):
    init_db()


client = TestClient(app)


def test_leaderboard_og_card_renders_png():
    r = client.get("/og/leaderboard.png")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"  # PNG magic


def test_leaderboard_og_card_accepts_scope():
    # `scope`, not `kingdom`: the kingdom rides under a distinct query param so fetching a
    # kingdom's card never flips the viewer's own board scope (the middleware reads `?kingdom=`).
    for scope in ("all", "plants", "fungi", "animals"):
        r = client.get(f"/og/leaderboard.png?scope={scope}")
        assert r.status_code == 200, scope
        assert r.headers["content-type"] == "image/png"


def test_leaderboard_og_fetch_does_not_flip_viewer_kingdom():
    """Fetching a kingdom-scoped card must not carry into a later page request. The OG image URL
    uses `?scope=`, not `?kingdom=`, precisely so the kingdom middleware's cookie is never set by
    an unfurl — the regression a shared cookie jar exposed."""
    c = TestClient(app)
    c.get("/og/leaderboard.png?scope=plants")
    r = c.get("/leaderboard")
    assert "b3d-share" in r.text, "the OG fetch must not change the viewer's board scope"


def test_leaderboard_page_has_share_control_and_og_card():
    r = client.get("/leaderboard")
    assert r.status_code == 200
    assert "b3d-share" in r.text, "leaderboard should carry the share control"
    assert "/og/leaderboard.png" in r.text, "og:image should point at the leaderboard card"


# ------------------------------------------------------------------ what the card draws, exactly
#
# The route tests above see a PNG come back and nothing of what is on it, so a changed position,
# font, colour or word on the card passed them all: 96 of the 167 mutants of
# og.render_leaderboard_card survived the nightly (#195). The tests below read the drawing back.


def _font_key(f):
    """A card font as the `og.font` cache key it was made under, `(bold, size)`; anything else
    (None, PIL's default font) as itself, so a failing comparison shows what was passed."""
    for key, cached in og._FONTS.items():
        if cached is f:
            return key
    return f


class _DrawLog:
    """Stands in for the card's ImageDraw: each drawing call is written down, then made.

    The calls still reach the real ImageDraw, so the PNG the card returns is this drawing and its
    pixels can be checked as well. Coordinates are logged as tuples, fonts as `_font_key`s.
    `measure`, when given, replaces `textlength`, so a test knows in advance the size a long title
    is drawn at and where it is cut, whichever font file this machine resolves."""

    def __init__(self, draw, measure=None):
        self._draw = draw
        self._measure = measure
        self.calls = []

    def textlength(self, text, font=None):
        if self._measure is None:
            return self._draw.textlength(text, font=font)
        return self._measure(text, font)

    def __getattr__(self, name):
        method = getattr(self._draw, name)

        def logged(*args, **kwargs):
            self.calls.append(
                (
                    name,
                    tuple(tuple(a) if isinstance(a, list | tuple) else a for a in args),
                    {k: _font_key(v) if k == "font" else v for k, v in kwargs.items()},
                )
            )
            return method(*args, **kwargs)

        return logged


def _render(monkeypatch, measure=None, **facts):
    """Render the leaderboard card; return the decoded PNG and the drawing calls that made it."""
    logs = []
    real_new_card = og.new_card

    def new_card():
        img, d = real_new_card()
        logs.append(_DrawLog(d, measure))
        return img, logs[-1]

    monkeypatch.setattr(og, "new_card", new_card)
    png = og.render_leaderboard_card(**facts)
    (log,) = logs
    return Image.open(io.BytesIO(png)), log.calls


def _half_em(text, font):
    """A width the test can work out by hand: every character is half the font's size wide."""
    key = _font_key(font)
    assert isinstance(key, tuple), f"{text!r} was measured with {font!r}, not a card font"
    return len(text) * key[1] / 2


def test_leaderboard_card_draws_exactly_its_scope_size_and_votes(monkeypatch):
    img, calls = _render(monkeypatch, scope_label="Taxon3D", n_models=12, n_methods=3, votes=12345)
    assert calls == [
        ("ellipse", ((72, 62, 94, 84),), {"fill": og.ACCENT}),
        ("text", ((108, 56), "BIO 3D ARENA"), {"font": (True, 30), "fill": og.TEXT}),
        # The longest label the route passes (865 px in DejaVu Sans Bold 72) fits at full size.
        ("text", ((72, 122), "Taxon3D leaderboard"), {"font": (True, 72), "fill": og.TEXT}),
        (
            "text",
            ((72, 214), "Bradley–Terry rankings from blind human votes"),
            {"font": (False, 30), "fill": og.MUTED},
        ),
        (
            "rounded_rectangle",
            ((72, 300, 1128, 494),),
            {"radius": 18, "fill": og.PANEL, "outline": og.BORDER, "width": 2},
        ),
        # Three columns 325 px apart; only the first number is in the accent colour.
        ("text", ((112, 344), "12"), {"font": (True, 60), "fill": og.ACCENT}),
        ("text", ((112, 430), "models ranked"), {"font": (False, 24), "fill": og.MUTED}),
        ("text", ((437, 344), "3"), {"font": (True, 60), "fill": og.TEXT}),
        ("text", ((437, 430), "generation methods"), {"font": (False, 24), "fill": og.MUTED}),
        ("text", ((762, 344), "12,345"), {"font": (True, 60), "fill": og.TEXT}),
        ("text", ((762, 430), "blind human votes"), {"font": (False, 24), "fill": og.MUTED}),
        (
            "text",
            ((72, 520), "Ranked within each method · scores across methods aren't comparable"),
            {"font": (True, 24), "fill": og.ACCENT},
        ),
    ]
    # The PNG returned is the canvas those calls drew on. Only geometry no font can move is read:
    # the panel's 2-px border lies on the rectangle above, panel colour inside, canvas outside,
    # and the top-left corner is rounded off.
    assert (img.format, img.mode, img.size) == ("PNG", "RGB", (1200, 630))
    expected = {
        (600, 299): og.BG,
        (600, 300): og.BORDER,
        (600, 301): og.BORDER,
        (600, 302): og.PANEL,
        (600, 493): og.BORDER,
        (600, 494): og.BORDER,
        (600, 495): og.BG,
        (71, 400): og.BG,
        (72, 400): og.BORDER,
        (74, 400): og.PANEL,
        (1126, 400): og.PANEL,
        (1128, 400): og.BORDER,
        (1129, 400): og.BG,
        (72, 300): og.BG,
    }
    assert {xy: img.getpixel(xy) for xy in expected} == expected


@pytest.mark.parametrize(
    ("n_methods", "label"),
    [(1, "generation method"), (2, "generation methods"), (0, "generation methods")],
)
def test_leaderboard_card_counts_methods_in_the_singular_only_for_one(
    monkeypatch, n_methods, label
):
    _, calls = _render(monkeypatch, scope_label="Fungi", n_models=4, n_methods=n_methods, votes=40)
    # The second stat column, drawn eighth and ninth (see the full list above).
    assert calls[7:9] == [
        ("text", ((437, 344), str(n_methods)), {"font": (True, 60), "fill": og.TEXT}),
        ("text", ((437, 430), label), {"font": (False, 24), "fill": og.MUTED}),
    ]


@pytest.mark.parametrize(
    ("scope_label", "title", "size"),
    [
        # Widths by _half_em. 30 characters: 1080 px at size 72 is wider than the 1056 px between
        # the margins; 1050 px at 70 is not, so the title is drawn whole at 70.
        ("S" * 18, "S" * 18 + " leaderboard", 70),
        # 60 characters: 1200 px even at the 40 px floor, so it is cut to the longest prefix that
        # fits with the ellipsis: 51 characters + "…", 52 x 20 = 1040 px.
        ("S" * 48, "S" * 48 + " le…", 40),
    ],
)
def test_leaderboard_card_title_shrinks_then_truncates_to_the_width_between_margins(
    monkeypatch, scope_label, title, size
):
    _, calls = _render(
        monkeypatch, measure=_half_em, scope_label=scope_label, n_models=3, n_methods=2, votes=9
    )
    assert calls[2] == ("text", ((72, 122), title), {"font": (True, size), "fill": og.TEXT})
