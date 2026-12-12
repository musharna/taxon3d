"""`texture_downscale`'s helpers, each compared whole: `target_size`, `_split` and `_assemble`.

The nightly mutation run (#195) left survivors in all three. `downscale_glb`'s own tests reach
them only through a few well-formed files, so the exact cap boundary, the one-pixel floor of a
very thin texture, every malformed container `_split` refuses and the padding `_assemble` writes
for each length a chunk can have were never pinned down. Each test here states the exact value
or the exact error, and every test of a refusal also shows a valid input going through.
"""

from __future__ import annotations

import pytest

from app import texture_downscale as td

# --------------------------------------------------------------------- target_size


@pytest.mark.parametrize(
    "size,cap,expected",
    [
        # Exactly at the cap is small enough: 1536 stays 1536, it is not "resized" to itself.
        ((1536, 1536), 1536, None),
        ((1536, 300), 1536, None),
        ((300, 1536), 1536, None),
        # One pixel over is not.
        ((1537, 300), 1536, (1536, 300)),
        ((300, 1537), 1536, (300, 1536)),
        # The scale is cap / longest, applied to both edges and rounded: 3000x1000 at 1500.
        ((3000, 1000), 1500, (1500, 500)),
        ((1000, 3000), 1500, (500, 1500)),
        # Rounded to nearest, not truncated: 300 * 100/700 = 42.86 and 333 * 100/1000 = 33.3.
        ((300, 700), 100, (43, 100)),
        ((700, 300), 100, (100, 43)),
        ((1000, 333), 100, (100, 33)),
        ((333, 1000), 100, (33, 100)),
    ],
)
def test_target_size_is_exact_at_and_around_the_cap(size, cap, expected):
    assert td.target_size(size, cap) == expected


@pytest.mark.parametrize(
    "size,expected",
    [
        # 4000x1 at 100 scales the short edge to 0.025, which rounds to 0: it is kept at one pixel.
        ((4000, 1), (100, 1)),
        ((1, 4000), (1, 100)),
        # 4000x60 scales it to 1.5, which rounds to 2: the floor only lifts what would vanish.
        ((4000, 60), (100, 2)),
        ((60, 4000), (2, 100)),
    ],
)
def test_a_very_thin_texture_keeps_at_least_one_pixel_on_its_short_edge(size, expected):
    """A zero-pixel edge is not an image Pillow can make; one pixel is the floor, and nothing
    above the floor is lifted to it."""
    assert td.target_size(size, 100) == expected
