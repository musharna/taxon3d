"""`texture_downscale` on the inputs its earlier tests never fed it, each seen failing first.

* A 16-bit greyscale PNG (Pillow opens it as `I;16`) came back almost white: `convert("RGB")`
  clips a 0..65535 sample at 255 instead of scaling it, so a mid-grey roughness or height map
  was shipped as a near-solid white one.
* A GLB whose buffer views run past the end of its BIN chunk (a truncated download, or a view
  that claims more bytes than the chunk holds) was rewritten anyway. The slice came back short,
  the rewrite stored the short length as the view's `byteLength`, and the result was a tidy,
  aligned container whose accessors read past their views: the "renders garbage geometry,
  silently" case the module docstring warns about, manufactured out of a file that had been
  visibly broken.
* `max_dim` below 1 shrank every texture to 1x1, and `target_size((0, 0), -1)` raised
  ZeroDivisionError. A `quality` that WebP refuses (outside 0..100) was swallowed by the
  per-image "unreadable codec" fallback, so every texture was reported `skipped` and nothing
  told the caller its own argument was wrong.
* A JSON chunk nested deeper than the parser's recursion limit raised RecursionError, which is
  not the ValueError the docstring promises and the public export catches to name the asset.

Each refusal sits beside a positive control showing the valid input still goes through.
"""

from __future__ import annotations

import io
import json
import struct

import pytest
from PIL import Image, ImageStat

from app import gltf_shape
from app import texture_downscale as td


def _png(im: Image.Image, **params) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG", **params)
    return buf.getvalue()


def _glb(parts: list[bytes], images: list[dict]) -> bytes:
    """A GLB whose buffer views hold `parts` in order, each 4-byte aligned."""
    blob = bytearray()
    views = []
    for data in parts:
        blob.extend(b"\x00" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "images": images,
    }
    return td._assemble(gltf, bytes(blob))


def _decoded(glb: bytes, view_index: int) -> Image.Image:
    gltf, blob = td._split(glb)
    v = gltf["bufferViews"][view_index]
    return Image.open(io.BytesIO(blob[v["byteOffset"] : v["byteOffset"] + v["byteLength"]]))


def _mean(im: Image.Image) -> float:
    return ImageStat.Stat(im).mean[0]


# --------------------------------------------------------------------- 16-bit greyscale


def _grey16(side: int = 32) -> Image.Image:
    """A horizontal ramp over the whole 16-bit range: mean 32767.5, i.e. mid-grey."""
    im = Image.new("I;16", (side, side))
    im.putdata([(x * 65535) // (side - 1) for _y in range(side) for x in range(side)])
    return im


def _grey8(side: int = 32) -> Image.Image:
    im = Image.new("L", (side, side))
    im.putdata([(x * 255) // (side - 1) for _y in range(side) for x in range(side)])
    return im


def test_a_16_bit_greyscale_texture_keeps_its_tones():
    src = _png(_grey16())
    assert Image.open(io.BytesIO(src)).mode == "I;16"  # the decoder path this test is about
    out, stats = td.downscale_glb(_glb([src], [{"bufferView": 0}]), max_dim=16)
    assert stats["resized"] == 1
    got = _decoded(out, 0).convert("L")
    assert got.size == (16, 16)
    # Mid-grey stays mid-grey (the clipped version averaged ~254), and the ramp still runs
    # from black to white.
    assert abs(_mean(got) - 127.5) < 6
    lo, hi = got.getextrema()
    assert lo <= 8 and hi >= 247


def test_an_8_bit_greyscale_texture_is_unchanged_by_the_16_bit_path():
    """Positive control: the ordinary greyscale path gives the same tones it always did."""
    out, stats = td.downscale_glb(_glb([_png(_grey8())], [{"bufferView": 0}]), max_dim=16)
    assert stats["resized"] == 1
    got = _decoded(out, 0)
    assert got.mode == "RGB"
    assert abs(_mean(got.convert("L")) - 127.5) < 6


def test_a_16_bit_greyscale_texture_with_a_transparent_value_stays_see_through():
    im = _grey16()
    src = _png(im, transparency=0)  # tRNS: sample value 0 (the left column) is see-through
    out, stats = td.downscale_glb(_glb([src], [{"bufferView": 0}]), max_dim=32 - 1)
    assert stats["resized"] == 1
    got = _decoded(out, 0)
    assert got.mode == "RGBA"
    alpha = got.getchannel("A")
    assert alpha.getpixel((0, 10)) < 128  # the transparent column
    assert alpha.getpixel((20, 10)) == 255  # everything else opaque
    assert abs(_mean(got.convert("RGB").convert("L")) - 127.5) < 8


# --------------------------------------------------------------------- views past the chunk


BIG = _png(Image.new("RGB", (64, 64), (200, 30, 30)))
GEOMETRY = bytes(range(256)) * 4


def test_an_intact_file_is_rewritten():
    """Positive control for the two truncated cases below: the same file, whole."""
    glb = _glb([BIG, GEOMETRY], [{"bufferView": 0}])
    out, stats = td.downscale_glb(glb, max_dim=32)
    assert stats["resized"] == 1
    gltf, blob = td._split(out)
    v = gltf["bufferViews"][1]
    assert blob[v["byteOffset"] : v["byteOffset"] + v["byteLength"]] == GEOMETRY


def test_a_truncated_file_is_handed_back_as_it_came_not_rewritten_with_shortened_views():
    glb = _glb([BIG, GEOMETRY], [{"bufferView": 0}])
    cut = glb[:-200]  # a partial download: the geometry view now runs 200 bytes past the end
    out, stats = td.downscale_glb(cut, max_dim=32)
    assert out is cut
    assert stats == {"resized": 0, "skipped": 1, "bytes_saved": 0}


def test_a_view_that_claims_more_bytes_than_the_chunk_holds_stops_the_rewrite():
    glb = _glb([BIG, GEOMETRY], [{"bufferView": 0}])
    gltf, blob = td._split(glb)
    gltf["bufferViews"][1]["byteLength"] += 64  # past the end of the BIN chunk
    bad = td._assemble(gltf, blob)
    out, stats = td.downscale_glb(bad, max_dim=32)
    assert out is bad
    assert stats == {"resized": 0, "skipped": 1, "bytes_saved": 0}


def test_a_view_in_another_buffer_is_not_measured_against_this_chunk():
    """A view into an external buffer addresses that file, not this chunk, so its offset may
    lie far past the chunk's end without anything being wrong."""
    glb = _glb([BIG, GEOMETRY], [{"bufferView": 0}])
    gltf, blob = td._split(glb)
    gltf["buffers"].append({"uri": "extra.bin", "byteLength": 10**6})
    gltf["bufferViews"].append({"buffer": 1, "byteOffset": 999_000, "byteLength": 1000})
    out, stats = td.downscale_glb(td._assemble(gltf, blob), max_dim=32)
    assert stats["resized"] == 1
    assert td._split(out)[0]["bufferViews"][2] == {
        "buffer": 1,
        "byteOffset": 999_000,
        "byteLength": 1000,
    }


# --------------------------------------------------------------------- arguments


@pytest.mark.parametrize("cap", [0, -1, -1536, float("nan")], ids=repr)
def test_a_cap_below_one_pixel_is_refused(cap):
    glb = _glb([BIG], [{"bufferView": 0}])
    with pytest.raises(ValueError, match="max_dim"):
        td.downscale_glb(glb, max_dim=cap)
    with pytest.raises(ValueError, match="max_dim"):
        td.target_size((64, 64), cap)


def test_target_size_of_an_empty_image_under_a_negative_cap_is_a_valueerror():
    with pytest.raises(ValueError, match="max_dim"):
        td.target_size((0, 0), -1)


def test_a_one_pixel_cap_is_still_honoured():
    """Positive control: 1 is the smallest cap there is, and it still works."""
    assert td.target_size((64, 32), 1) == (1, 1)
    out, stats = td.downscale_glb(_glb([BIG], [{"bufferView": 0}]), max_dim=1)
    assert stats["resized"] == 1
    assert _decoded(out, 0).size == (1, 1)


@pytest.mark.parametrize("quality", [-1, 101, 150, float("nan")], ids=repr)
def test_a_quality_webp_cannot_use_is_refused_not_reported_as_skipped_images(quality):
    glb = _glb([BIG], [{"bufferView": 0}])
    with pytest.raises(ValueError, match="quality"):
        td.downscale_glb(glb, max_dim=32, quality=quality)


@pytest.mark.parametrize("quality", [0, 50, 100])
def test_quality_at_either_end_of_the_range_is_accepted(quality):
    out, stats = td.downscale_glb(_glb([BIG], [{"bufferView": 0}]), max_dim=32, quality=quality)
    assert stats["resized"] == 1
    assert _decoded(out, 0).format == "WEBP"


def test_arguments_are_checked_even_when_nothing_would_be_resized():
    """A bad argument is the caller's bug whatever file it is paired with."""
    small = _glb([_png(Image.new("RGB", (8, 8)))], [{"bufferView": 0}])
    with pytest.raises(ValueError, match="quality"):
        td.downscale_glb(small, max_dim=32, quality=101)


# --------------------------------------------------------------------- JSON nesting


def _json_glb(raw: bytes) -> bytes:
    raw += b" " * (-len(raw) % 4)
    chunk = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    return b"glTF" + struct.pack("<II", 2, 12 + len(chunk)) + chunk


def test_json_nested_past_the_parser_s_limit_is_a_malformed_glb():
    depth = 200_000
    raw = b'{"x":' + b"[" * depth + b"]" * depth + b"}"
    with pytest.raises(gltf_shape.MalformedGLB, match="nested"):
        td.downscale_glb(_json_glb(raw))


def test_json_nested_a_reasonable_depth_still_parses():
    """Positive control: an extension tree a few hundred levels deep is fine."""
    raw = json.dumps({"x": json.loads("[" * 300 + "]" * 300)}).encode()
    out, stats = td.downscale_glb(_json_glb(raw))
    assert stats == {"resized": 0, "skipped": 0, "bytes_saved": 0}


def test_a_file_with_no_buffers_array_is_rewritten_without_one_being_invented():
    """`buffers[0].byteLength` is updated when there is a `buffers` array to update; a file
    without one keeps its shape, and its views are still laid out again."""
    glb = _glb([BIG, GEOMETRY], [{"bufferView": 0}])
    gltf, blob = td._split(glb)
    del gltf["buffers"]
    out, stats = td.downscale_glb(td._assemble(gltf, blob), max_dim=32)
    assert stats["resized"] == 1
    got, got_blob = td._split(out)
    assert "buffers" not in got
    v = got["bufferViews"][1]
    assert got_blob[v["byteOffset"] : v["byteOffset"] + v["byteLength"]] == GEOMETRY
