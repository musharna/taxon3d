"""_downscale_image pinned exactly (#195): the size, mode and bytes it re-encodes to.

The expected bytes come from Pillow itself on the same pixels, so the test pins what the
function hands Pillow (RGB, a max_dim box, JPEG at the given quality), not Pillow's codec.
"""

import io

import pytest
from PIL import Image

from app.image3d import _downscale_image


def _png(size, mode="RGB"):
    im = Image.new(mode, size)
    im.putdata(
        [
            ((x * 7) % 256, (x * 13) % 256, (x * 29) % 256, 200)[: len(mode)]
            for x in range(size[0] * size[1])
        ]
    )
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _jpeg(im, quality):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _decoded(out):
    im = Image.open(io.BytesIO(out))
    return im.format, im.mode, im.size


def test_defaults_fit_1024_and_quality_88():
    src = _png((1025, 40))
    out = _downscale_image(src)
    assert _decoded(out) == ("JPEG", "RGB", (1024, 40))
    im = Image.open(io.BytesIO(src)).convert("RGB")
    im.thumbnail((1024, 1024))
    assert out == _jpeg(im, 88)
    assert out != _jpeg(im, 89) and out != _jpeg(im, 75)


def test_an_image_within_max_dim_keeps_its_size():
    src = _png((1024, 30))
    out = _downscale_image(src)
    assert _decoded(out) == ("JPEG", "RGB", (1024, 30))
    assert out == _jpeg(Image.open(io.BytesIO(src)).convert("RGB"), 88)


@pytest.mark.parametrize("size, fitted", [((300, 120), (100, 40)), ((60, 240), (25, 100))])
def test_max_dim_and_quality_are_honoured(size, fitted):
    src = _png(size)
    out = _downscale_image(src, max_dim=100, quality=40)
    assert _decoded(out) == ("JPEG", "RGB", fitted)
    im = Image.open(io.BytesIO(src)).convert("RGB")
    im.thumbnail((100, 100))
    assert out == _jpeg(im, 40)


@pytest.mark.parametrize("mode", ["RGBA", "L", "P"])
def test_any_mode_is_converted_to_rgb(mode):
    im = Image.new(mode, (20, 10))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    out = _downscale_image(buf.getvalue())
    assert _decoded(out) == ("JPEG", "RGB", (20, 10))
    assert out == _jpeg(im.convert("RGB"), 88)


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\ntruncated"])
def test_undecodable_bytes_are_returned_unchanged(data):
    assert _downscale_image(data) is data
    assert _decoded(_downscale_image(_png((4, 4)))) == ("JPEG", "RGB", (4, 4))
