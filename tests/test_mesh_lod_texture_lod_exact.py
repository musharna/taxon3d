"""`mesh_lod.texture_lod`, pinned to exact values (nightly mutation survivors, #195).

test_texture_tier_lod.py runs the real downscale on real images, whose re-encode never loses an
image, so nothing read whether `texture_lod` drops a re-encode that is not smaller BEFORE asking
the integrity gate about it, nor what it passes to the downscale.
"""

from __future__ import annotations

import json
import struct

import pytest

from app import mesh_lod, texture_downscale
from tests.test_texture_downscale import build_glb


def _without_images(glb: bytes, extra: int = 0) -> bytes:
    """`glb` with its images and textures dropped, padded to its own length plus `extra`."""
    jlen = struct.unpack("<I", glb[12:16])[0]
    doc = json.loads(glb[20 : 20 + jlen])
    del doc["images"], doc["textures"]
    raw = json.dumps(doc).encode()
    raw += b" " * (jlen + extra - len(raw))
    body = struct.pack("<II", len(raw), 0x4E4F534A) + raw + glb[20 + jlen :]
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


@pytest.mark.parametrize("extra", [0, 4], ids=["same-size", "grown"])
def test_a_re_encode_that_is_not_smaller_is_dropped_without_reaching_the_gate(monkeypatch, extra):
    """The stand-in's output also lost the image, so asking `check_lod` about it would raise:
    returning None instead shows the size check came first and stopped there."""
    glb = build_glb([b"\x89PNG" + b"\x11" * 4000])
    not_smaller = _without_images(glb, extra)
    assert len(not_smaller) == len(glb) + extra
    smaller = build_glb([b"\x89PNG" + b"\x11" * 100])  # same structure, far fewer bytes
    calls = []

    def fake_downscale(data, *, max_dim, quality):
        calls.append((data, max_dim, quality))
        return (not_smaller if len(calls) == 1 else smaller), {}

    monkeypatch.setattr(texture_downscale, "downscale_glb", fake_downscale)

    assert mesh_lod.texture_lod(glb) is None
    assert mesh_lod.texture_lod(glb, max_dim=300) == smaller
    assert calls == [(glb, 768, 97), (glb, 300, 97)]
