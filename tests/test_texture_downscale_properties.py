"""Property tests for `texture_downscale`: the invariants every input must keep, not examples.

* `target_size` - None exactly when the long edge is within the cap; otherwise the long edge
  lands on the cap, no side grows, no side reaches zero, and orientation survives.
* `_split(_assemble(...))` gives back the JSON and the buffer it was given, in a container
  whose length fields and padding are exact.
* `downscale_glb` on generated files - geometry views come back byte for byte, every view is
  4-byte aligned and inside the chunk, `buffers[0].byteLength` is the chunk's payload, each
  image comes back at `target_size` of its source (or byte-identical when within the cap),
  the stats agree with the files, and a second pass at the same cap changes nothing.

Derandomized, no example database, no deadline, as in tests/test_property_fuzz.py.
"""

from __future__ import annotations

import io
import struct

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

from app import texture_downscale as td

PROPS = settings(
    max_examples=60,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

# --------------------------------------------------------------------- target_size

_side = st.integers(1, 20_000)
_cap = st.integers(1, 20_000)


@PROPS
@given(_side, _side, _cap)
def test_target_size_caps_the_long_edge_and_keeps_the_shape(w, h, cap):
    got = td.target_size((w, h), cap)
    if max(w, h) <= cap:
        assert got is None
        return
    nw, nh = got
    assert max(nw, nh) == cap
    assert 1 <= nw <= w and 1 <= nh <= h
    # Orientation: a landscape texture never comes back portrait, nor the other way round.
    assert (nw >= nh) == (w >= h) or nw == nh
    # Aspect: each side is the exact scaled value rounded, or 1 when that rounds to zero.
    scale = cap / max(w, h)
    assert abs(nw - w * scale) <= 0.5 or nw == 1
    assert abs(nh - h * scale) <= 0.5 or nh == 1


@PROPS
@given(_side, _side, _cap)
def test_target_size_never_enlarges_and_is_idempotent(w, h, cap):
    got = td.target_size((w, h), cap)
    if got is not None:
        assert td.target_size(got, cap) is None


# --------------------------------------------------------------------- container round trip

_json_leaf = st.one_of(st.none(), st.booleans(), st.integers(-(2**53), 2**53), st.text(max_size=12))
_json = st.recursive(
    _json_leaf,
    lambda inner: st.one_of(
        st.lists(inner, max_size=4), st.dictionaries(st.text(max_size=6), inner, max_size=4)
    ),
    max_leaves=20,
)


@PROPS
@given(st.dictionaries(st.text(max_size=8), _json, max_size=6), st.binary(max_size=64))
def test_assemble_then_split_gives_back_what_went_in(gltf, blob):
    glb = td._assemble(gltf, blob)
    assert glb[:4] == b"glTF"
    version, length = struct.unpack("<II", glb[4:12])
    assert (version, length) == (2, len(glb))
    assert len(glb) % 4 == 0
    got_gltf, got_blob = td._split(glb)
    assert got_gltf == gltf
    # The chunk is padded with zeros to a multiple of 4, and nothing else is added.
    assert got_blob == blob + b"\x00" * (-len(blob) % 4)


# --------------------------------------------------------------------- the rewrite


def _png(size: tuple[int, int], mode: str, seed: int) -> bytes:
    im = Image.new(mode, size, tuple((seed * k) % 256 for k in (37, 91, 53, 211))[: len(mode)])
    im.putpixel((0, 0), tuple(255 - c for c in im.getpixel((0, 0))))  # not a flat fill
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


_image = st.tuples(st.integers(1, 40), st.integers(1, 40), st.sampled_from(["RGB", "RGBA"]))
_part = st.one_of(
    st.tuples(st.just("image"), _image),
    st.tuples(st.just("geometry"), st.binary(min_size=0, max_size=37)),
)


def _build(parts, shared: bool) -> tuple[bytes, list[bytes]]:
    blob = bytearray()
    views, images, raw = [], [], []
    for n, (kind, spec) in enumerate(parts):
        data = _png(spec[:2], spec[2], n) if kind == "image" else spec
        blob.extend(b"\x00" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        raw.append(data)
        if kind == "image":
            images.append({"bufferView": n, "mimeType": "image/png"})
    if shared and images:
        images.append(dict(images[0]))  # two images naming one view
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "images": images,
    }
    return td._assemble(gltf, bytes(blob)), raw


@settings(PROPS, max_examples=40)
@given(st.lists(_part, min_size=1, max_size=5), st.integers(1, 48), st.booleans())
def test_the_rewrite_keeps_every_invariant(parts, cap, shared):
    glb, raw = _build(parts, shared)
    out, stats = td.downscale_glb(glb, max_dim=cap, quality=80)

    image_views = {n for n, (kind, _) in enumerate(parts) if kind == "image"}
    oversized = {n for n in image_views if max(parts[n][1][:2]) > cap}
    n_images = len(image_views) + (1 if shared and image_views else 0)

    assert stats["resized"] == len(oversized)
    assert stats["bytes_saved"] == max(0, len(glb) - len(out))
    if not oversized:
        assert out is glb
        assert stats["skipped"] == n_images
        return
    assert stats["skipped"] == n_images - len(oversized) - (
        1 if shared and min(image_views) in oversized else 0
    )

    gltf, blob = td._split(out)
    # The declared length is the payload; the chunk adds at most three bytes of padding.
    declared = gltf["buffers"][0]["byteLength"]
    assert len(blob) % 4 == 0 and declared <= len(blob) < declared + 4
    assert blob[declared:] == b"\x00" * (len(blob) - declared)
    for n, view in enumerate(gltf["bufferViews"]):
        assert view["byteOffset"] % 4 == 0
        assert view["byteOffset"] + view["byteLength"] <= gltf["buffers"][0]["byteLength"]
        data = blob[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]
        if n not in oversized:
            assert data == raw[n]  # geometry, and every image within the cap, byte for byte
            continue
        im = Image.open(io.BytesIO(data))
        w, h, mode = parts[n][1]
        assert im.format == "WEBP"
        assert im.size == td.target_size((w, h), cap)
        assert im.mode == mode
    for image in gltf["images"]:
        want = "image/webp" if image["bufferView"] in oversized else "image/png"
        assert image["mimeType"] == want

    # Everything is now within the cap, so a second pass has nothing to do.
    again, stats2 = td.downscale_glb(out, max_dim=cap, quality=80)
    assert again is out
    assert stats2["resized"] == 0


@PROPS
@given(st.lists(_part, min_size=1, max_size=4), st.integers(1, 2000), st.integers(1, 48))
def test_a_file_cut_short_anywhere_is_handed_back_or_refused_never_rewritten(parts, cut, cap):
    """However much of the end is missing, the rewrite never makes a whole-looking file."""
    glb, _ = _build(parts, shared=False)
    short = glb[: max(0, len(glb) - cut)]
    try:
        out, stats = td.downscale_glb(short, max_dim=cap, quality=80)
    except ValueError:
        return  # the header or the JSON chunk itself was cut: not a readable GLB
    gltf, blob = td._split(short)
    whole = all(v["byteOffset"] + v["byteLength"] <= len(blob) for v in gltf["bufferViews"])
    if not whole:
        assert out is short
        assert stats["resized"] == 0
