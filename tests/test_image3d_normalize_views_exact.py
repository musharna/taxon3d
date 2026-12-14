"""_normalize_views pinned exactly (#195): which images come back, and every pixel of each tile.

Each sheet pixel (x, y) is painted (10x, 10y, 7), so a tile's pixels say exactly which part of
the sheet it was cut from.
"""

import io

import pytest
from PIL import Image

from app.image3d import Image3DError, _normalize_views


def sheet(w, h, mode="RGB"):
    im = Image.new("RGB", (w, h))
    im.putdata([(10 * x, 10 * y, 7) for y in range(h) for x in range(w)])
    buf = io.BytesIO()
    im.convert(mode).save(buf, "PNG")
    return buf.getvalue()


def tile_pixels(x0, y0, tw, th):
    return bytes(
        v for y in range(y0, y0 + th) for x in range(x0, x0 + tw) for v in (10 * x, 10 * y, 7)
    )


def decoded(png):
    im = Image.open(io.BytesIO(png))
    return im.format, im.mode, im.size, im.tobytes()


def test_enough_images_are_returned_as_given_up_to_n_views():
    outs = [b"a", b"b", b"c", b"d"]
    assert _normalize_views(outs, 3, (2, 3)) == [b"a", b"b", b"c"]
    assert _normalize_views(outs, 4, (2, 3)) == outs
    assert _normalize_views([b"x"], 1, (2, 3)) == [b"x"]


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_a_sheet_is_cut_left_to_right_then_top_to_bottom(mode):
    tiles = _normalize_views([sheet(4, 6, mode)], 6, (2, 3))
    assert [decoded(t) for t in tiles] == [
        ("PNG", "RGB", (2, 2), tile_pixels(x, y, 2, 2)) for y in (0, 2, 4) for x in (0, 2)
    ]


def test_a_sheet_that_does_not_divide_evenly_drops_the_remainder():
    tiles = _normalize_views([sheet(5, 7)], 4, (2, 3))
    assert [decoded(t) for t in tiles] == [
        ("PNG", "RGB", (2, 2), tile_pixels(x, y, 2, 2)) for y, x in [(0, 0), (0, 2), (2, 0), (2, 2)]
    ]


def test_the_grid_is_columns_then_rows():
    tiles = _normalize_views([sheet(9, 2)], 3, (3, 1))
    assert [decoded(t) for t in tiles] == [
        ("PNG", "RGB", (3, 2), tile_pixels(x, 0, 3, 2)) for x in (0, 3, 6)
    ]


def test_a_sheet_with_too_few_cells_is_refused():
    with pytest.raises(Image3DError) as e:
        _normalize_views([sheet(4, 6)], 7, (2, 3))
    assert str(e.value) == "NVS sheet de-tiled to 6 < 7"
    assert len(_normalize_views([sheet(4, 6)], 6, (2, 3))) == 6


@pytest.mark.parametrize("outs", [[], [b"a", b"b"]])
def test_neither_n_images_nor_one_sheet_is_refused(outs):
    with pytest.raises(Image3DError) as e:
        _normalize_views(outs, 3, (2, 3))
    assert str(e.value) == f"NVS returned {len(outs)} outputs; expected 3 images or 1 sheet"
    assert _normalize_views([b"a", b"b", b"c"], 3, (2, 3)) == [b"a", b"b", b"c"]
