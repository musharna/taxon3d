"""scripts/mobile_audit.py's in-page PROBE, run in a real Chromium on hand-built pages.

The probe is JavaScript that reads layout, so only a browser can run it. Skipped without
Python Playwright or a Chromium it can launch, like tests/test_viewer_lod_upgrade.py; CI
installs neither. Set BIO3D_CHROMIUM to a Chromium binary when Playwright's own download is
missing or a different revision.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import scripts.mobile_audit as ma

STYLE_CSS = Path(__file__).resolve().parent.parent / "app" / "static" / "style.css"
VW, VH = 390, 844


@pytest.fixture(scope="module")
def page():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(executable_path=os.environ.get("BIO3D_CHROMIUM") or None)
        except sync_api.Error as e:
            pytest.skip(f"no Chromium Playwright can launch: {str(e).splitlines()[0]}")
        pg = browser.new_page(viewport={"width": VW, "height": VH})
        yield pg
        browser.close()


def _measure(page, body, head=""):
    page.set_content(
        f'<!doctype html><html><head><meta charset="utf-8">{head}'
        f"<style>html,body{{margin:0}}</style></head><body>{body}</body></html>"
    )
    return page.evaluate(ma.PROBE)


def _culprits(d):
    return [w["sel"] for w in d["wideElements"]]


THUMBS = "".join('<img class="reference-img" alt="">' for _ in range(8))


def test_thumbnails_scrolling_inside_the_reference_gallery_are_not_culprits(page):
    # The arena's own markup and stylesheet at phone width: eight 72px thumbnails overrun the
    # gallery, which scrolls them inside its overflow-x:auto row, so the page does not widen.
    # The probe listed every thumbnail past the edge as an "element past right edge".
    css = STYLE_CSS.read_text(encoding="utf-8")
    body = (
        '<div id="reference-panel"><div id="reference-gallery" class="reference-gallery">'
        f"{THUMBS}</div></div>"
    )
    d = _measure(page, body, head=f"<style>{css}</style>")
    assert d["hOverflow"] is False
    assert _culprits(d) == []


def test_the_same_thumbnails_without_their_scroller_are_culprits(page):
    # Positive control: the same row with overflow visible does widen the page, and each
    # thumbnail past the edge is listed.
    row = '<div style="display:flex;width:300px">%s</div>' % "".join(
        '<i class="t" style="flex:0 0 72px;width:72px;height:72px"></i>' for _ in range(8)
    )
    d = _measure(page, row)
    assert d["hOverflow"] is True
    assert _culprits(d) == ["i.t"] * 3  # rights 432, 504, 576 are past 391


def test_a_box_inside_a_fixed_subtree_is_not_a_culprit(page):
    # The confetti layer and the lightbox are position:fixed; their children are absolute.
    body = (
        '<div style="position:fixed;inset:0;overflow:visible">'
        '<span id="piece" style="position:absolute;left:600px;width:20px;height:20px"></span>'
        "</div>"
    )
    d = _measure(page, body)
    assert d["hOverflow"] is False
    assert _culprits(d) == []


def test_a_fixed_box_inside_a_transformed_ancestor_is_a_culprit(page):
    # A transform makes the ancestor the fixed box's containing block, so it scrolls with the
    # page like an absolute box and widens it; found by the property test below.
    body = (
        '<div style="transform:translateX(0);width:1px;height:1px">'
        '<u id="fx" style="position:fixed;left:0;top:0;width:392px;height:1px"></u></div>'
    )
    d = _measure(page, body)
    assert d["hOverflow"] is True
    assert _culprits(d) == ["u#fx"]


@pytest.mark.parametrize(
    ("parent", "listed"),
    [
        # A static clipping parent is not the absolute child's containing block: the child
        # escapes the clip and widens the page, so it must stay a culprit.
        ("overflow:hidden", True),
        # A positioned (or transformed) clipping parent is its containing block and clips it.
        ("overflow:hidden;position:relative", False),
        ("overflow:hidden;transform:translateX(0)", False),
        ("overflow-x:auto;position:relative", False),
        ("overflow-x:clip;position:relative", False),
        # No clip anywhere: listed.
        ("position:relative", True),
    ],
)
def test_an_absolute_box_is_clipped_only_by_its_containing_block_chain(page, parent, listed):
    body = (
        f'<div style="{parent};width:200px;height:50px">'
        '<b id="abs" style="position:absolute;left:500px;top:0;width:30px;height:10px"></b>'
        "</div>"
    )
    d = _measure(page, body)
    assert d["hOverflow"] is listed
    assert (_culprits(d) == ["b#abs"]) is listed


def test_a_wide_box_whose_overflow_is_hidden_is_itself_listed(page):
    # Its own overflow clips its children, not itself; the box is the culprit, its child not.
    body = (
        '<div id="w" style="overflow:hidden;width:500px;height:20px">'
        '<p id="c" style="margin:0;width:800px;height:5px"></p></div>'
    )
    d = _measure(page, body)
    assert d["hOverflow"] is True
    assert _culprits(d) == ["div#w"]


# --- property: the culprit list agrees with the page's own scroll width -------------------

_POSITIONS = ["static", "relative", "absolute", "fixed"]
_OVERFLOWS = ["visible", "hidden", "auto", "clip"]


def _node(children):
    return st.fixed_dictionaries(
        {
            "pos": st.sampled_from(_POSITIONS),
            "ox": st.sampled_from(_OVERFLOWS),
            "transform": st.booleans(),
            "left": st.integers(-60, 600),
            "width": st.integers(1, 700),
            "height": st.integers(1, 30),
            "children": children,
        }
    )


_trees = st.recursive(
    _node(st.just([])),
    lambda kids: _node(st.lists(kids, max_size=3)),
    max_leaves=10,
)


def _html(n):
    style = (
        f"position:{n['pos']};left:{n['left']}px;top:0;width:{n['width']}px;"
        f"height:{n['height']}px;overflow-x:{n['ox']};margin:0"
    )
    if n["transform"]:
        style += ";transform:translateX(0)"
    return f'<div style="{style}">' + "".join(_html(c) for c in n["children"]) + "</div>"


@settings(
    derandomize=True,
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
@given(trees=st.lists(_trees, min_size=1, max_size=3))
def test_culprits_are_listed_exactly_when_the_page_scrolls_sideways(page, trees):
    d = _measure(page, "".join(_html(t) for t in trees))
    assert d["viewport"]["vw"] == VW and d["clientWidth"] == VW
    # Sound: anything listed really is past the edge, and a listed box means the page widened.
    for w in d["wideElements"]:
        assert w["right"] > VW + 1 and w["w"] > 0
        assert re.fullmatch(r"div", w["sel"])
    if d["wideElements"]:
        assert d["scrollWidth"] > d["clientWidth"]
    # Complete: a page wider than the probe's 1px tolerance names at least one culprit.
    if d["scrollWidth"] > d["clientWidth"] + 1:
        assert d["wideElements"]
    assert len(d["wideElements"]) <= 12
