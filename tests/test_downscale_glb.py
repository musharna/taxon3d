"""`texture_downscale.downscale_glb`, compared whole.

The nightly mutation run (#195) left 70 of this function's 191 mutants alive. The tests in
`tests/test_texture_downscale.py` feed it megapixel noise and read back an image size, the
geometry bytes and the alignment of the offsets. Of the three numbers it reports they read one
(`resized`), and nothing looked at the encode itself, at an image that is skipped, or at a view
the rewrite only carries along. The filter, the WebP effort and quality, the alpha handling,
every skip counter and both "nothing to do" results could change with no test failing.

Each test here builds a GLB of a few kilobytes by hand and compares everything that comes back:
the stats, the whole glTF JSON and the whole binary chunk. A re-encoded texture is compared byte
for byte with the module's measured recipe written out a second time (`_webp`), and
`test_the_expected_bytes_tell_the_recipes_apart` shows those bytes move when the filter, the
effort or the quality does. The output is parsed by `_read`, not by the module's own `_split`.

Every test that shows an image skipped, or a file handed back untouched, also shows an oversized
texture rewritten.
"""

from __future__ import annotations

import copy
import io
import json
import random
import struct

import pytest
from PIL import Image

from app import texture_downscale as td

_JSON, _BIN = 0x4E4F534A, 0x004E4942

#: The long-edge cap these tests ask for, and a quality that is neither the module's default (97)
#: nor Pillow's (80): a call that dropped either argument could not land on the expected bytes.
CAP, QUALITY = 20, 91


def _glb(gltf: dict, blob: bytes = b"") -> bytes:
    """A binary glTF holding exactly this JSON and this buffer."""
    raw = json.dumps(gltf).encode()
    raw += b" " * (-len(raw) % 4)
    body = blob + b"\x00" * (-len(blob) % 4)
    chunks = struct.pack("<II", len(raw), _JSON) + raw + struct.pack("<II", len(body), _BIN) + body
    return b"glTF" + struct.pack("<II", 2, 12 + len(chunks)) + chunks


def _read(glb: bytes) -> tuple[dict, bytes]:
    """(JSON, binary chunk) of a GLB, with the container's own bookkeeping checked on the way."""
    magic, version, total = struct.unpack("<4sII", glb[:12])
    assert (magic, version, total) == (b"glTF", 2, len(glb))
    jlen, jtype = struct.unpack("<II", glb[12:20])
    assert jtype == _JSON and jlen % 4 == 0
    blen, btype = struct.unpack("<II", glb[20 + jlen : 28 + jlen])
    assert btype == _BIN and blen % 4 == 0 and 28 + jlen + blen == len(glb)
    return json.loads(glb[20 : 20 + jlen]), glb[28 + jlen :]


def _noise(mode: str, size: tuple[int, int], seed: int = 1) -> Image.Image:
    """Noise in every channel. A flat fill encodes to the same few bytes whatever the filter,
    the quality or the effort, and would hide a change to any of them."""
    blank = Image.new(mode, size)
    return Image.frombytes(mode, size, random.Random(seed).randbytes(len(blank.tobytes())))


def _cutout(size: tuple[int, int]) -> Image.Image:
    """Opaque RGBA noise with its left half cut away to transparent black: a leaf card."""
    im = _noise("RGBA", size)
    im.putalpha(255)
    im.paste((0, 0, 0, 0), (0, 0, size[0] // 2, size[1]))
    return im


def _png(im: Image.Image, **params) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG", **params)
    return buf.getvalue()


def _webp(src: bytes, size: tuple[int, int], *, mode: str, quality: int) -> bytes:
    """The module's measured recipe, written out a second time: Lanczos to `size`, then WebP at
    `quality` with the slowest search (method 6)."""
    buf = io.BytesIO()
    im = Image.open(io.BytesIO(src)).convert(mode)
    im.resize(size, Image.LANCZOS).save(buf, "WEBP", quality=quality, method=6)
    return buf.getvalue()


def _views(parts: list[bytes]) -> tuple[list[dict], bytes]:
    """bufferViews, and a buffer holding `parts` where no tidy writer would leave them: junk
    first, then the parts back to front with a junk byte after each. Where a view sits in the
    input must not matter to the rewrite, and nothing here sits where the rewrite will put it."""
    blob = bytearray(b"\xde\xad\xbe")
    at = {}
    for i in reversed(range(len(parts))):
        at[i] = len(blob)
        blob += parts[i] + b"\xee"
    views = [{"buffer": 0, "byteOffset": at[i], "byteLength": len(p)} for i, p in enumerate(parts)]
    return views, bytes(blob)


def _expect(gltf: dict, parts: list[bytes], images: list[dict]) -> tuple[dict, bytes]:
    """What `_read` must return for a rewrite of `gltf`: `parts` in view order, each on a 4-byte
    boundary and zero-padded up to it, `images` as given, and every other key as it went in."""
    want = copy.deepcopy(gltf)
    blob = bytearray()
    for view, data in zip(want["bufferViews"], parts, strict=True):
        while len(blob) % 4:
            blob.append(0)
        view["byteOffset"], view["byteLength"] = len(blob), len(data)
        blob += data
    want["images"] = images
    want["buffers"][0]["byteLength"] = len(blob)
    while len(blob) % 4:
        blob.append(0)
    return want, bytes(blob)


def _saved(glb: bytes, out: bytes) -> int:
    """What a rewrite that made the file smaller must report: the difference, to the byte."""
    assert len(out) < len(glb), "this fixture is meant to come back smaller"
    return len(glb) - len(out)


def _textures(glb: bytes) -> list[Image.Image]:
    """Every embedded image of a GLB, decoded."""
    gltf, blob = _read(glb)
    out = []
    for image in gltf["images"]:
        view = gltf["bufferViews"][image["bufferView"]]
        data = blob[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]
        out.append(Image.open(io.BytesIO(data)))
    return out


#: A 40x24 texture, twice the cap: it must come back as 20x12.
WIDE = _png(_noise("RGB", (40, 24)))
WIDE_WEBP = _webp(WIDE, (20, 12), mode="RGB", quality=QUALITY)
GEOMETRY = b"\x01\x02\x03\x04\x05"  # five bytes: whatever follows needs three bytes of padding


# --------------------------------------------------------------------- the rewrite


def test_oversized_textures_are_reencoded_and_the_buffer_is_laid_out_again():
    tall, small = _png(_cutout((24, 40))), _png(_noise("RGB", (20, 8), seed=2))
    parts = [GEOMETRY, WIDE, b"\x0a" * 7, small, tall, b"\x0b\x0c"]
    views, blob = _views(parts)
    views[0] |= {"byteStride": 5, "target": 34962, "name": "positions"}
    gltf = {
        "asset": {"version": "2.0", "generator": "by hand"},
        # Only the first buffer is the GLB's own; the second is a file beside it.
        "buffers": [{"byteLength": len(blob)}, {"uri": "elsewhere.bin", "byteLength": 9}],
        "bufferViews": views,
        "accessors": [{"bufferView": 0, "componentType": 5121, "count": 5, "type": "SCALAR"}],
        "images": [
            {"bufferView": 1, "mimeType": "image/png", "name": "bark"},
            {"bufferView": 3, "mimeType": "image/png"},
            {"bufferView": 4},
        ],
        "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
        "materials": [{"name": "m", "alphaMode": "MASK"}],
    }
    glb = _glb(gltf, blob)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    tall_webp = _webp(tall, (12, 20), mode="RGBA", quality=QUALITY)
    want = _expect(
        gltf,
        [GEOMETRY, WIDE_WEBP, b"\x0a" * 7, small, tall_webp, b"\x0b\x0c"],
        [
            {"bufferView": 1, "mimeType": "image/webp", "name": "bark"},
            {"bufferView": 3, "mimeType": "image/png"},
            {"bufferView": 4, "mimeType": "image/webp"},
        ],
    )
    assert _read(out) == want
    # `_expect` is this file's own arithmetic, so check it against numbers worked by hand: five
    # bytes of geometry, three of padding, and the first texture starts at 8.
    assert [v["byteOffset"] for v in want[0]["bufferViews"][:2]] == [0, 8]
    assert want[1][5:8] == b"\x00\x00\x00"
    assert all(v["byteOffset"] % 4 == 0 for v in want[0]["bufferViews"])
    assert stats == {"resized": 2, "skipped": 1, "bytes_saved": _saved(glb, out)}
    assert [(im.format, im.mode, im.size) for im in _textures(out)] == [
        ("WEBP", "RGB", (20, 12)),
        ("PNG", "RGB", (20, 8)),
        ("WEBP", "RGBA", (12, 20)),
    ]


def test_the_expected_bytes_tell_the_recipes_apart():
    """`_webp` proves something only if another filter, effort or quality gives other bytes."""
    im = Image.open(io.BytesIO(WIDE))

    def encode(resample, **params) -> bytes:
        buf = io.BytesIO()
        im.resize((20, 12), resample).save(buf, "WEBP", **params)
        return buf.getvalue()

    assert encode(Image.LANCZOS, quality=QUALITY, method=6) == WIDE_WEBP
    others = {
        "Pillow's default filter (bicubic)": encode(None, quality=QUALITY, method=6),
        "Pillow's default effort (method 4)": encode(Image.LANCZOS, quality=QUALITY),
        "Pillow's default quality (80)": encode(Image.LANCZOS, method=6),
        "the module's default quality (97)": encode(Image.LANCZOS, quality=97, method=6),
    }
    assert [name for name, data in others.items() if data == WIDE_WEBP] == []


def test_called_with_no_options_it_caps_at_1536px_and_encodes_at_quality_97():
    """The production call (`scripts/export_public.py`) passes neither option, so the defaults are
    the measured recipe. 1536 is left alone; 1537 is one pixel too many."""
    over, at_the_cap = _png(_noise("RGB", (1537, 3))), _png(_noise("RGB", (1536, 3), seed=2))
    views, blob = _views([over, at_the_cap])
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "images": [{"bufferView": 0, "mimeType": "image/png"}, {"bufferView": 1}],
    }
    glb = _glb(gltf, blob)

    out, stats = td.downscale_glb(glb)

    assert _read(out) == _expect(
        gltf,
        [_webp(over, (1536, 3), mode="RGB", quality=97), at_the_cap],
        [{"bufferView": 0, "mimeType": "image/webp"}, {"bufferView": 1}],
    )
    assert stats == {"resized": 1, "skipped": 1, "bytes_saved": _saved(glb, out)}
    assert (td.DEFAULT_MAX_DIM, td.DEFAULT_QUALITY) == (1536, 97)


def _left_half_only(im: Image.Image) -> Image.Image:
    """`im` with its left half painted black: the part a tRNS colour key will make transparent."""
    im.paste(0, (0, 0, im.width // 2, im.height))
    return im


#: Every way a PNG can say "this part is see-through", and three ways it can say nothing of the
#: kind. Name -> (PNG bytes, the mode Pillow opens it in, the mode it must be encoded from).
SOURCES = {
    "an alpha channel": (_png(_cutout((40, 24))), "RGBA", "RGBA"),
    "grey with an alpha channel": (_png(_cutout((40, 24)).convert("LA")), "LA", "RGBA"),
    "a palette with alpha (tRNS)": (_png(_cutout((40, 24)).quantize(256)), "P", "RGBA"),
    "one transparent colour (tRNS)": (
        _png(_left_half_only(_noise("RGB", (40, 24))), transparency=(0, 0, 0)),
        "RGB",
        "RGBA",
    ),
    "one transparent grey level (tRNS)": (
        _png(
            _left_half_only(_noise("L", (40, 24)).point(lambda v: max(v, 1))),
            transparency=0,
        ),
        "L",
        "RGBA",
    ),
    "opaque colour": (WIDE, "RGB", "RGB"),
    "opaque grey": (_png(_noise("L", (40, 24))), "L", "RGB"),
    "an opaque palette": (_png(_noise("RGB", (40, 24)).quantize(256)), "P", "RGB"),
}


@pytest.mark.parametrize("name", SOURCES)
def test_a_see_through_texture_stays_see_through_and_an_opaque_one_gains_no_alpha(name):
    """A leaf card whose cut-out comes back opaque is a green rectangle. Only two of the five
    transparent forms carry an alpha channel; the other three keep it in a tRNS chunk, which
    Pillow reports in `info`, not in the band names."""
    src, opens_as, encoded_from = SOURCES[name]
    source = Image.open(io.BytesIO(src))
    alpha = source.convert("RGBA").getchannel("A")
    # The fixture is what its name says: the mode Pillow reads, and whether anything is cut out.
    assert source.mode == opens_as
    assert alpha.getextrema() == ((0, 255) if encoded_from == "RGBA" else (255, 255))
    views, blob = _views([GEOMETRY, src])
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "images": [{"bufferView": 1, "mimeType": "image/png"}],
    }
    glb = _glb(gltf, blob)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    assert _read(out) == _expect(
        gltf,
        [GEOMETRY, _webp(src, (20, 12), mode=encoded_from, quality=QUALITY)],
        [{"bufferView": 1, "mimeType": "image/webp"}],
    )
    assert stats == {"resized": 1, "skipped": 0, "bytes_saved": _saved(glb, out)}
    (texture,) = _textures(out)
    assert (texture.mode, texture.size) == (encoded_from, (20, 12))
    if encoded_from == "RGBA":
        # Read off the result itself: the cut-away left edge is still clear, the right solid.
        cut = texture.getchannel("A")
        assert [cut.getpixel(xy) for xy in ((0, 0), (0, 11), (19, 0), (19, 11))] == [0, 0, 255, 255]


def test_bytes_saved_is_how_much_smaller_the_file_came_back():
    views, blob = _views([GEOMETRY, WIDE])
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "images": [{"bufferView": 1, "mimeType": "image/png"}],
    }
    glb = _glb(gltf, blob)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    assert len(out) < len(glb)
    assert stats == {"resized": 1, "skipped": 0, "bytes_saved": len(glb) - len(out)}

    # A PNG of one bit a pixel is smaller than any lossy encode of the greys Lanczos makes of
    # it, so this rewrite makes the file bigger. That saves nothing; it does not save -N.
    speckle = _png(_noise("1", (24, 24)))
    views, blob = _views([GEOMETRY, speckle])
    gltf = gltf | {"buffers": [{"byteLength": len(blob)}], "bufferViews": views}
    glb = _glb(gltf, blob)

    out, stats = td.downscale_glb(glb, max_dim=23, quality=QUALITY)

    assert _read(out) == _expect(
        gltf,
        [GEOMETRY, _webp(speckle, (23, 23), mode="RGB", quality=QUALITY)],
        [{"bufferView": 1, "mimeType": "image/webp"}],
    )
    assert len(out) > len(glb)
    assert stats == {"resized": 1, "skipped": 0, "bytes_saved": 0}


# --------------------------------------------------------------------- nothing to rewrite


@pytest.mark.parametrize("images", [None, []], ids=["no images key", "an empty images list"])
def test_a_file_with_no_images_is_handed_back_as_it_came(images):
    views, blob = _views([GEOMETRY, WIDE])
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
    }
    if images is not None:
        gltf["images"] = images
    glb = _glb(gltf, blob)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    assert out is glb, "mesh_lod.texture_lod tells 'nothing to do' by identity"
    assert stats == {"resized": 0, "skipped": 0, "bytes_saved": 0}

    # The same bytes, once the file says view 1 is an image, are rewritten.
    gltf["images"] = [{"bufferView": 1}]
    glb = _glb(gltf, blob)
    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)
    assert _read(out) == _expect(
        gltf, [GEOMETRY, WIDE_WEBP], [{"bufferView": 1, "mimeType": "image/webp"}]
    )
    assert stats == {"resized": 1, "skipped": 0, "bytes_saved": _saved(glb, out)}


@pytest.mark.parametrize(
    "views",
    [{}, {"bufferViews": []}, {"bufferViews": None}],
    ids=["no bufferViews key", "an empty bufferViews list", "bufferViews: null"],
)
def test_a_file_with_no_bufferviews_has_its_images_counted_and_is_handed_back(views):
    """With no views there is nothing an image's index could name, the third image's 0 included.
    `"bufferViews": null` is read as none as well."""
    gltf = {
        "asset": {"version": "2.0"},
        "images": [{"uri": "bark.png"}, {"uri": "leaf.png"}, {"bufferView": 0}],
        **views,
    }
    glb = _glb(gltf)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    assert out is glb
    assert stats == {"resized": 0, "skipped": 3, "bytes_saved": 0}

    # Give the third image the view it names and it is rewritten; the other two still are not.
    views, blob = _views([WIDE])
    gltf |= {"buffers": [{"byteLength": len(blob)}], "bufferViews": views}
    glb = _glb(gltf, blob)
    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)
    assert _read(out) == _expect(
        gltf,
        [WIDE_WEBP],
        [{"uri": "bark.png"}, {"uri": "leaf.png"}, {"bufferView": 0, "mimeType": "image/webp"}],
    )
    assert stats == {"resized": 1, "skipped": 2, "bytes_saved": _saved(glb, out)}


def test_textures_within_the_cap_keep_their_bytes():
    """Re-encoding a texture that is already small enough spends fidelity and buys nothing.
    A long edge of exactly the cap is within it; one pixel more is not."""
    at_the_cap, tiny = _png(_noise("RGB", (20, 8))), _png(_noise("RGB", (3, 5), seed=2))
    views, blob = _views([at_the_cap, tiny])
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "images": [{"bufferView": 0, "mimeType": "image/png"}, {"bufferView": 1}],
    }
    glb = _glb(gltf, blob)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    assert out is glb
    assert stats == {"resized": 0, "skipped": 2, "bytes_saved": 0}

    # Add a texture one pixel over the cap, after them: it alone is re-encoded.
    over = _png(_noise("RGB", (21, 8), seed=3))
    views, blob = _views([at_the_cap, tiny, over])
    gltf |= {"buffers": [{"byteLength": len(blob)}], "bufferViews": views}
    gltf["images"] = [*gltf["images"], {"bufferView": 2, "mimeType": "image/png"}]
    glb = _glb(gltf, blob)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    assert _read(out) == _expect(
        gltf,
        [at_the_cap, tiny, _webp(over, (20, 8), mode="RGB", quality=QUALITY)],
        [
            {"bufferView": 0, "mimeType": "image/png"},
            {"bufferView": 1},
            {"bufferView": 2, "mimeType": "image/webp"},
        ],
    )
    assert stats == {"resized": 1, "skipped": 2, "bytes_saved": _saved(glb, out)}


def test_images_that_are_not_embedded_are_skipped():
    views, blob = _views([GEOMETRY, WIDE])
    images = [
        {"uri": "bark.png"},
        {"uri": "data:image/png;base64,AAAA", "name": "inline"},
        {"bufferView": 1, "mimeType": "image/png"},
    ]
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "images": images,
    }
    glb = _glb(gltf, blob)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    assert _read(out) == _expect(
        gltf, [GEOMETRY, WIDE_WEBP], [*images[:2], {"bufferView": 1, "mimeType": "image/webp"}]
    )
    assert stats == {"resized": 1, "skipped": 2, "bytes_saved": _saved(glb, out)}


@pytest.mark.parametrize("index", [2, 9, -1, -3, "1", 1.0, True, [1]], ids=repr)
def test_an_image_whose_bufferview_is_not_one_of_the_files_views_is_skipped(index):
    """The file has views 0 and 1. An index past them, before them, or that is not an integer
    names no view: the image cannot be read, so its entry is left exactly as it came. Python
    would have read -1 as "the last view", and True as 1."""
    views, blob = _views([GEOMETRY, WIDE])
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "images": [{"bufferView": index, "mimeType": "image/png"}],
    }
    glb = _glb(gltf, blob)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    assert out is glb
    assert stats == {"resized": 0, "skipped": 1, "bytes_saved": 0}

    # Beside an image that does name a view, the valid one is rewritten and counted alone.
    gltf["images"] = [*gltf["images"], {"bufferView": 1, "mimeType": "image/png"}]
    glb = _glb(gltf, blob)
    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)
    assert _read(out) == _expect(
        gltf,
        [GEOMETRY, WIDE_WEBP],
        [
            {"bufferView": index, "mimeType": "image/png"},
            {"bufferView": 1, "mimeType": "image/webp"},
        ],
    )
    assert stats == {"resized": 1, "skipped": 1, "bytes_saved": _saved(glb, out)}


def test_bytes_that_cannot_be_decoded_are_carried_as_they_are():
    """An unsupported codec fails when the file is opened; a truncated PNG opens, reports a size
    over the cap, and fails only when its pixels are read. Both ship their original bytes."""
    ktx2 = b"\xabKTX 20\xbb\r\n\x1a\n" + bytes(40)
    truncated = WIDE[: len(WIDE) * 2 // 3]
    assert Image.open(io.BytesIO(truncated)).size == (40, 24)
    views, blob = _views([ktx2, truncated, WIDE])
    images = [
        {"bufferView": 0, "mimeType": "image/ktx2"},
        {"bufferView": 1, "mimeType": "image/png"},
        {"bufferView": 2, "mimeType": "image/png"},
    ]
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "images": images,
    }
    glb = _glb(gltf, blob)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    assert _read(out) == _expect(
        gltf,
        [ktx2, truncated, WIDE_WEBP],
        [*images[:2], {"bufferView": 2, "mimeType": "image/webp"}],
    )
    assert stats == {"resized": 1, "skipped": 2, "bytes_saved": _saved(glb, out)}


# --------------------------------------------------------------------- views with a field missing


@pytest.mark.parametrize(
    "texture_first", [True, False], ids=["the texture's view", "a view carried along"]
)
def test_a_view_with_no_byteoffset_starts_at_the_first_byte(texture_first):
    """glTF lets a bufferView leave `byteOffset` out; it then means 0."""
    first, second = (WIDE, GEOMETRY) if texture_first else (GEOMETRY, WIDE)
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(first) + len(second)}],
        "bufferViews": [
            {"buffer": 0, "byteLength": len(first)},
            {"buffer": 0, "byteOffset": len(first), "byteLength": len(second)},
        ],
        "images": [{"bufferView": 0 if texture_first else 1, "mimeType": "image/png"}],
    }
    glb = _glb(gltf, first + second)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    rewritten = [WIDE_WEBP, GEOMETRY] if texture_first else [GEOMETRY, WIDE_WEBP]
    want = _expect(
        gltf,
        rewritten,
        [{"bufferView": 0 if texture_first else 1, "mimeType": "image/webp"}],
    )
    assert _read(out) == want
    assert want[0]["bufferViews"][0]["byteOffset"] == 0, "written out, where it was implied"
    assert stats == {"resized": 1, "skipped": 0, "bytes_saved": _saved(glb, out)}


def test_a_view_with_no_bytelength_holds_nothing():
    """`byteLength` is required, so this file is already broken. The view is read as empty: its
    image cannot be decoded and is skipped, and the view is written back holding no bytes."""
    junk = b"\xde\xad\xbe\xef"
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(junk) + len(WIDE)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 1},
            {"buffer": 0, "byteOffset": len(junk), "byteLength": len(WIDE)},
        ],
        "images": [{"bufferView": 0}, {"bufferView": 1}],
    }
    glb = _glb(gltf, junk + WIDE)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    want = _expect(
        gltf, [b"", WIDE_WEBP], [{"bufferView": 0}, {"bufferView": 1, "mimeType": "image/webp"}]
    )
    assert _read(out) == want
    assert want[0]["bufferViews"][0] == {"buffer": 0, "byteOffset": 0, "byteLength": 0}
    assert stats == {"resized": 1, "skipped": 1, "bytes_saved": _saved(glb, out)}


# --------------------------------------------------------------------- views in another buffer


def test_a_view_in_a_buffer_outside_the_glb_is_neither_read_nor_moved():
    """Only `buffers[0]` is the GLB's binary chunk; a second buffer is a file beside it. A view in
    that file addresses that file, so the rewrite must leave it exactly as it is and copy none of
    the chunk's bytes into it, and an image kept there cannot be read from this chunk at all.

    Here the side file's two views sit at the same offsets as bytes in the chunk: an image there
    would decode the chunk's texture as if it were its own, and a moved geometry view would be
    filled with the chunk's bytes. Both come before the chunk's own view, and the side image
    after an image kept at a URI, so a skip must count on and move on to what follows it."""
    side_image = {"buffer": 1, "byteOffset": 0, "byteLength": len(WIDE)}
    side_geometry = {"buffer": 1, "byteOffset": 16, "byteLength": 48, "name": "in geo.bin"}
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(WIDE)}, {"uri": "geo.bin", "byteLength": len(WIDE)}],
        "bufferViews": [
            side_image,
            side_geometry,
            {"buffer": 0, "byteOffset": 0, "byteLength": len(WIDE)},
        ],
        "accessors": [{"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"}],
        "images": [{"uri": "bark.png"}, {"bufferView": 0, "mimeType": "image/png"}],
    }
    glb = _glb(gltf, WIDE)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    # No image is in the GLB's own buffer, so there is nothing here to rewrite.
    assert out is glb
    assert stats == {"resized": 0, "skipped": 2, "bytes_saved": 0}

    # Positive control: a texture in the GLB's own buffer, after them, is rewritten, and both
    # side-file views come back exactly as they went in.
    gltf["images"].append({"bufferView": 2, "mimeType": "image/png"})
    glb = _glb(gltf, WIDE)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    want = copy.deepcopy(gltf)
    want["bufferViews"][2]["byteLength"] = len(WIDE_WEBP)
    want["buffers"][0]["byteLength"] = len(WIDE_WEBP)
    want["images"][2]["mimeType"] = "image/webp"
    assert want["bufferViews"][:2] == [side_image, side_geometry]
    assert _read(out) == (want, WIDE_WEBP + b"\x00" * (-len(WIDE_WEBP) % 4))
    assert stats == {"resized": 1, "skipped": 2, "bytes_saved": _saved(glb, out)}


def test_a_view_that_names_no_buffer_is_read_as_the_glb_s_own():
    """`buffer` is required, so a view without it is already malformed; it is read as buffer 0,
    the only buffer a GLB carries, as it was before views in other buffers were told apart."""
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(GEOMETRY) + 3 + len(WIDE)}],
        "bufferViews": [
            {"byteOffset": 0, "byteLength": len(GEOMETRY)},
            {"byteOffset": len(GEOMETRY) + 3, "byteLength": len(WIDE)},
        ],
        "images": [{"bufferView": 1, "mimeType": "image/png"}],
    }
    glb = _glb(gltf, GEOMETRY + b"\x00" * 3 + WIDE)

    out, stats = td.downscale_glb(glb, max_dim=CAP, quality=QUALITY)

    assert _read(out) == _expect(
        gltf, [GEOMETRY, WIDE_WEBP], [{"bufferView": 1, "mimeType": "image/webp"}]
    )
    assert stats == {"resized": 1, "skipped": 0, "bytes_saved": _saved(glb, out)}
