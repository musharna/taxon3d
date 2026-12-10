"""`texture_downscale.downscale_glb`, compared whole.

Each test builds a GLB of a few kilobytes by hand and compares what comes back with what the
bytes must be. A re-encoded texture is compared byte for byte with the module's measured recipe
written out a second time (`_webp`), and the output is parsed by `_read`, not by the module's
own `_split`.
"""

from __future__ import annotations

import copy
import io
import json
import random
import struct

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


#: A 40x24 texture, twice the cap: it must come back as 20x12.
WIDE = _png(_noise("RGB", (40, 24)))
GEOMETRY = b"\x01\x02\x03\x04\x05"  # five bytes: whatever follows needs three bytes of padding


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
