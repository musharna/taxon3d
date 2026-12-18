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
number. Where the spread is not a binary fraction (1/3, 61/510) it is compared exactly too: it is
measured in float64, so it is the same double as the fraction written out in Python. The test
images are a few pixels across, except the two that measure a large photo; no test reads a real
photo.

`<=` in place of `<` against the 0.12 threshold is an equivalent mutant: no layout here measures
exactly the double 0.12.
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
    assert spread == 85 / 255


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
    assert spread == grey / 2 / 255


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_a_photo_in_another_colour_mode_is_read_as_rgb(mode):
    """A greyscale, transparent or palette PNG is converted before it is sampled: the same
    layout in each mode gives the RGB result."""
    rgb = Image.fromarray(_one_white_per_corner_region(20, 12).astype("uint8"), "RGB")
    b = io.BytesIO()
    rgb.convert(mode).save(b, "PNG")
    assert Image.open(io.BytesIO(b.getvalue())).mode == mode
    assert _heuristics(b.getvalue(), min_px=12) == (20, 12, True, 0.5, False)


def _encode(im: Image.Image, fmt: str) -> bytes:
    b = io.BytesIO()
    im.save(b, fmt)
    return b.getvalue()


def _sixteen_bit(arr8: np.ndarray, mode: str = "I;16") -> Image.Image:
    """`arr8` (8-bit grey levels) as a 16-bit greyscale image with the same tones: each level v
    becomes v * 257, so 0 stays 0, 255 becomes 65535 and every level in between keeps its place
    on the scale."""
    wide = arr8.astype(np.uint16) * 257
    raw = wide.astype(">u2" if mode == "I;16B" else "<u2").tobytes()
    return Image.frombytes(mode, (arr8.shape[1], arr8.shape[0]), raw)


@pytest.mark.parametrize("fmt, mode", [("PNG", "I;16"), ("TIFF", "I;16"), ("TIFF", "I;16B")])
def test_a_sixteen_bit_greyscale_photo_is_read_on_its_own_scale(fmt, mode):
    """A 16-bit greyscale PNG or TIFF opens as Pillow's I;16, and Pillow's RGB conversion clips
    a 16-bit sample at 255 instead of scaling it: every level from 255 to 65535 came back white,
    so a busy mid-grey background read as one flat white and passed. Corners half at grey 64 and
    half at grey 192 (16448 and 49344 on the 16-bit scale) spread 64 levels: 64/255, over the
    threshold."""
    arr8 = np.full((12, 20), 64, np.uint8)
    for y, x in ((0, 1), (0, 18), (11, 1), (11, 18)):
        arr8[y, x] = 192
    data = _encode(_sixteen_bit(arr8, mode), fmt)
    assert Image.open(io.BytesIO(data)).mode == mode
    assert _heuristics(data, min_px=12) == (20, 12, True, 64 / 255, False)
    # positive control: the same tones as an 8-bit greyscale PNG grade the same
    assert _heuristics(_encode(Image.fromarray(arr8, "L"), "PNG"), min_px=12) == (
        20,
        12,
        True,
        64 / 255,
        False,
    )


def test_a_plain_sixteen_bit_background_still_passes():
    """The other half of the 16-bit case: one flat mid-grey (not white) in every corner is a
    spread of 0, and a dark subject in the middle is not sampled."""
    arr8 = np.full((12, 20), 128, np.uint8)
    arr8[3:9, 5:15] = 10
    data = _encode(_sixteen_bit(arr8), "PNG")
    assert _heuristics(data, min_px=12) == (20, 12, True, 0.0, True)


def _flat_photo(w: int = 3000, h: int = 2000) -> bytes:
    """A w x h PNG of one colour whose channels are not powers of two (a power-of-two level
    sums exactly at any precision)."""
    return _encode(Image.new("RGB", (w, h), (200, 210, 220)), "PNG")


def test_a_flat_background_on_a_large_photo_measures_zero():
    """A 3000 x 2000 photo of one colour samples 240,000 corner pixels. In float32 the mean of
    that many 200s is not 200, and the spread of a flat colour came back 0.00087; it grows with
    the photo (0.02 at 48 MP), so a large photo's background was graded busier than it is."""
    assert _heuristics(_flat_photo(), min_px=1000) == (3000, 2000, True, 0.0, True)


def test_a_large_photo_is_not_copied_whole_to_float():
    """Only the four corner regions are measured, so only they are converted to float. The whole
    frame as float32 was 12 bytes a pixel: 576 MB for a 48 MP phone photo, on top of the decoded
    photo. A 3000 x 2000 photo must grade in less traced allocation than one full-frame float32
    copy (72 MB); its corners as float64 rows are 5.8 MB."""
    import tracemalloc

    data = _flat_photo()
    tracemalloc.start()
    try:
        got = _heuristics(data, min_px=1000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert got[:2] == (3000, 2000)
    assert peak < 3000 * 2000 * 3 * 4
