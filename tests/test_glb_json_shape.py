"""GLB readers that walk the glTF JSON must refuse a malformed shape by name, not crash on it.

`hero_points` learned this in #194: a GLB's JSON chunk is the file's own claim, and a reader that
indexes it as the glTF schema promises (`js.get`, `mesh.get`, `for p in ...`) raises a bare
AttributeError or TypeError on a JSON array, a null mesh or a string where a list belongs. The
four other readers kept doing exactly that:

* `texture_audit.is_geometry_only_glb` promises False for malformed input (fail open) and raised;
* `texture_downscale.downscale_glb` runs in the public export, whose caller turns a ValueError
  into an error naming the asset, and a TypeError skipped that and aborted the export anonymously;
* `mesh_compress.structural_signature` and `mesh_lod.triangle_count` are the fidelity gates of
  the Draco and LOD passes.

Each now reads through `app.gltf_shape`, which raises `MalformedGLB` (a ValueError). Found by the
Hypothesis pass in tests/test_property_fuzz.py; every malformed document below crashed with
AttributeError or TypeError before the fix.
"""

from __future__ import annotations

import io
import json
import struct

import pytest
from PIL import Image

from app.gltf_shape import MalformedGLB
from app.mesh_compress import structural_signature
from app.mesh_lod import triangle_count
from app.texture_audit import is_geometry_only_glb
from app.texture_downscale import downscale_glb


def _glb(doc, blob: bytes = b"") -> bytes:
    raw = json.dumps(doc).encode("utf-8")
    raw += b" " * (-len(raw) % 4)
    blob += b"\x00" * (-len(blob) % 4)
    chunks = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    chunks += struct.pack("<II", len(blob), 0x004E4942) + blob
    return b"glTF" + struct.pack("<II", 2, 12 + len(chunks)) + chunks


_GREY = {"pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0]}}
_TRI = {
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    "accessors": [{"count": 4}, {"count": 6}],
    "materials": [_GREY],
}

# The JSON chunk itself is not an object, or a container every walk reads is the wrong kind.
_BAD_MESHES = [
    [],
    None,
    "glTF",
    {"meshes": 5},
    {"meshes": [None]},
    {"meshes": [{"primitives": {}}]},
    {"meshes": [{"primitives": [7]}]},
    {"meshes": [{"primitives": [{"attributes": ["POSITION"]}]}]},
]


# ------------------------------------------------------------------ mesh_compress


@pytest.mark.parametrize("doc", _BAD_MESHES + [{"materials": 3}, {"images": 2}])
def test_structural_signature_refuses_a_malformed_shape_by_name(doc):
    with pytest.raises(MalformedGLB):
        structural_signature(_glb(doc))


def test_structural_signature_still_reads_a_well_formed_glb():
    assert structural_signature(_glb(_TRI)) == {
        "meshes": 1,
        "materials": 1,
        "textures": 0,
        "images": 0,
        "attributes": ("POSITION",),
    }


# ------------------------------------------------------------------ mesh_lod

_ONE_INDEXED = {"meshes": [{"primitives": [{"indices": 0}]}]}


@pytest.mark.parametrize(
    "doc",
    _BAD_MESHES
    + [
        {**_ONE_INDEXED, "accessors": {"0": {"count": 3}}},
        {**_ONE_INDEXED, "accessors": [None]},
        {**_ONE_INDEXED, "accessors": [{"count": "9"}]},
    ],
)
def test_triangle_count_refuses_a_malformed_shape_by_name(doc):
    with pytest.raises(MalformedGLB):
        triangle_count(_glb(doc))


def test_triangle_count_still_counts_a_well_formed_glb():
    assert triangle_count(_glb(_TRI)) == 2  # 6 indices
    no_indices = {**_TRI, "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}
    assert triangle_count(_glb(no_indices)) == 1  # 4 positions, read as a triangle soup


def test_a_reference_that_names_no_accessor_adds_no_triangles():
    """Absent, out of range or not an integer: the old range check compared a str to an int."""
    stray = {**_TRI, "meshes": [{"primitives": [{"indices": 9}, {"indices": "1"}, {}]}]}
    assert triangle_count(_glb(stray)) == 0


# ------------------------------------------------------------------ texture_audit


@pytest.mark.parametrize(
    "doc",
    _BAD_MESHES
    + [
        {"materials": [1]},
        {"materials": [{"pbrMetallicRoughness": None}]},
        {"materials": [{"pbrMetallicRoughness": [0.5, 0.5, 0.5]}]},
    ],
)
def test_is_geometry_only_glb_fails_open_on_a_malformed_shape(doc):
    assert is_geometry_only_glb(_glb(doc)) is False


def test_is_geometry_only_glb_still_reads_a_well_formed_glb():
    assert is_geometry_only_glb(_glb(_TRI)) is True
    red = {"pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.1, 0.1, 1.0]}}
    assert is_geometry_only_glb(_glb({**_TRI, "materials": [_GREY, red]})) is False


# ------------------------------------------------------------------ texture_downscale


def _png(side: int) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (side, side), (200, 30, 30)).save(out, "PNG")
    return out.getvalue()


def _textured(image_view: dict | None = None) -> tuple[dict, bytes]:
    png = _png(64)
    view = {"buffer": 0, "byteOffset": 0, "byteLength": len(png)}
    if image_view:
        view.update(image_view)
    doc = {
        "buffers": [{"byteLength": len(png)}],
        "bufferViews": [view],
        "images": [{"bufferView": 0, "mimeType": "image/png"}],
    }
    return doc, png


@pytest.mark.parametrize(
    "doc",
    [
        [],
        None,
        {"images": 5},
        {"images": [{"bufferView": 0}], "bufferViews": 3},
        {"images": [None], "bufferViews": [{}]},
        {"images": [{"bufferView": 0}], "bufferViews": [None]},
        _textured({"byteOffset": "0"})[0],
        _textured({"byteLength": 1.5})[0],
        {**_textured()[0], "buffers": {"byteLength": 0}},
    ],
)
def test_downscale_glb_refuses_a_malformed_shape_by_name(doc):
    blob = _png(64) if isinstance(doc, dict) and "buffers" in doc else b""
    with pytest.raises(MalformedGLB):
        downscale_glb(_glb(doc, blob), max_dim=16)


def test_downscale_glb_still_shrinks_a_well_formed_texture():
    doc, png = _textured()
    out, stats = downscale_glb(_glb(doc, png), max_dim=16)
    assert stats["resized"] == 1
    js_len = struct.unpack("<I", out[12:16])[0]
    rewritten = json.loads(out[20 : 20 + js_len])
    assert rewritten["images"][0]["mimeType"] == "image/webp"
    assert rewritten["buffers"][0]["byteLength"] == rewritten["bufferViews"][0]["byteLength"]
