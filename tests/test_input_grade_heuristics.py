"""`input_grade._heuristics`, pinned to exact values (nightly mutation survivors, #195).

`_heuristics` is the half of the input grade that always runs: the photo's size, whether its
short side meets the recipe's minimum, and how uniform its four corners are. Its only tests went
through `grade_input` on a 1200 px white square and 512 px noise and read the two booleans, so
the nightly left 18 of its mutants alive: the corner regions could grow, shrink or move, the
spread could be taken across the wrong axis or scaled by the wrong number, the size check could
read the long side, and none of it changed a boolean on those two photos.

Every image here is drawn pixel by pixel and saved losslessly, with its corners laid out so the
spread works out by hand to a number a float32 holds exactly (0, or 0.5 when half the sampled
pixels are black and half white), and so any other region than the one sampled gives another
number. Where the spread is not a binary fraction (1/3, 61/510) it is compared exactly too, as
the float32 it is computed in: reading the pixels at another precision changes its last bits.
The test images are a few pixels across; no test reads a real photo.

Five of the function's mutants are equivalent and stay alive: `reshape(-2, 3)` in place of
`reshape(-1, 3)` for each of the four corners (numpy reads any negative size as "the rest"), and
`<=` in place of `<` against the 0.12 threshold (the spread is a float32, and no float32 equals
the double 0.12, so the two never disagree).
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app.input_grade import _heuristics


def _png(arr: np.ndarray, mode: str = "RGB") -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr.astype("uint8"), mode).save(b, "PNG")
    return b.getvalue()


def _f32(x: float) -> float:
    """`x` as the float32 the spread is computed in: the pixels are read as float32, so a spread
    that is not a binary fraction comes back rounded to float32, not to float64."""
    return float(np.float32(x))


def _one_white_per_corner_region(w: int, h: int) -> np.ndarray:
    """A black w x h image whose four corner regions are each 1 x 2 pixels (h in 10..19, w in
    20..29), with the inner pixel of each region white. The sampled pixels are then half black
    and half white: a spread of 127.5 in every channel, 0.5 once divided by 255. A region one
    row taller or one column narrower, or one moved inward, samples another share of white."""
    assert 10 <= h < 20 and 20 <= w < 30
    arr = np.zeros((h, w, 3))
    for y, x in ((0, 1), (0, w - 2), (h - 1, 1), (h - 1, w - 2)):
        arr[y, x] = 255
    return arr


def test_size_and_corner_spread_are_returned_in_order():
    """20 wide, 12 high: the short side is the height, so the minimum is checked against 12."""
    got = _heuristics(_png(_one_white_per_corner_region(20, 12)), min_px=12)
    assert got == (20, 12, True, 0.5, False)
    assert [type(v) for v in got] == [int, int, bool, float, bool]


def test_the_short_side_must_reach_the_minimum():
    """Equal to the minimum passes, one pixel under does not, and the long side does not count."""
    image = _png(_one_white_per_corner_region(20, 12))
    assert _heuristics(image, min_px=12)[2] is True
    assert _heuristics(image, min_px=13)[2] is False
    assert _heuristics(image, min_px=20)[2] is False
    assert _heuristics(image, min_px=1)[2] is True


def test_a_landscape_and_a_portrait_photo_are_sampled_alike():
    """The same layout turned on its side: the corner regions are 2 x 1, not 1 x 2."""
    arr = np.zeros((20, 12, 3))
    for y, x in ((1, 0), (1, 11), (18, 0), (18, 11)):
        arr[y, x] = 255
    assert _heuristics(_png(arr), min_px=12) == (12, 20, True, 0.5, False)


def test_only_the_corner_regions_are_sampled():
    """Everything outside the four 1 x 2 regions is noise; inside them it is one flat grey, so
    the spread is 0 and the background passes."""
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(12, 20, 3)).astype(float)
    for y0, x0 in ((0, 0), (0, 18), (11, 0), (11, 18)):
        arr[y0, x0 : x0 + 2] = (90, 140, 200)
    assert _heuristics(_png(arr), min_px=12) == (20, 12, True, 0.0, True)
    # positive control: the same noise reaching into one region's pixel is seen
    arr[0, 1] = (0, 0, 0)
    assert _heuristics(_png(arr), min_px=12)[3] > 0.0


def test_each_channel_spread_is_averaged_not_the_spread_across_channels():
    """Corners of pure red and pure blue, half each: each of R and B spreads 127.5, G does not
    spread, so the mean is 85 and the result 1/3. The spread across a pixel's channels would be
    the same for every pixel."""
    arr = np.zeros((12, 20, 3))
    for y, x in ((0, 0), (0, 18), (11, 0), (11, 18)):
        arr[y, x] = (255, 0, 0)
    for y, x in ((0, 1), (0, 19), (11, 1), (11, 19)):
        arr[y, x] = (0, 0, 255)
    w, h, dims_ok, spread, bg_ok = _heuristics(_png(arr), min_px=12)
    assert (w, h, dims_ok, bg_ok) == (20, 12, True, False)
    assert spread == _f32(85 / 255)


def test_an_image_under_ten_pixels_samples_one_pixel_per_corner():
    """5 x 4: a tenth of either side rounds to 0, so each corner region is its one pixel. Two
    white corners and two black give 0.5; a 2 x 2 region would sample 2 white of 16."""
    arr = np.zeros((4, 5, 3))
    arr[0, 0] = arr[3, 4] = 255
    assert _heuristics(_png(arr), min_px=4) == (5, 4, True, 0.5, False)
    assert _heuristics(_png(arr), min_px=5) == (5, 4, False, 0.5, False)


@pytest.mark.parametrize(
    "grey, ok",
    [(61, True), (62, False)],
)
def test_the_background_passes_below_its_threshold(grey, ok):
    """Half the sampled pixels black and half at `grey`: a spread of grey / 2 in every channel,
    grey / 510 once divided by 255. 61 / 510 is just under the 0.12 threshold, 62 / 510 over."""
    arr = np.zeros((12, 20, 3))
    for y, x in ((0, 1), (0, 18), (11, 1), (11, 18)):
        arr[y, x] = grey
    w, h, dims_ok, spread, bg_ok = _heuristics(_png(arr), min_px=12)
    assert (w, h, dims_ok, bg_ok) == (20, 12, True, ok)
    assert spread == _f32(grey / 2 / 255)


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_a_photo_in_another_colour_mode_is_read_as_rgb(mode):
    """A greyscale, transparent or palette PNG is converted before it is sampled: the same
    layout in each mode gives the RGB result."""
    rgb = Image.fromarray(_one_white_per_corner_region(20, 12).astype("uint8"), "RGB")
    b = io.BytesIO()
    rgb.convert(mode).save(b, "PNG")
    assert Image.open(io.BytesIO(b.getvalue())).mode == mode
    assert _heuristics(b.getvalue(), min_px=12) == (20, 12, True, 0.5, False)
