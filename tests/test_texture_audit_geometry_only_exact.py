"""`texture_audit.is_geometry_only_glb`, pinned to exact values (nightly mutation survivors, #195).

Every GLB in the detector's tests has a `meshes` list whose primitives all carry an
`attributes` object, so a GLB missing any of those three keys (all optional in glTF: a file of
materials only, a mesh with no primitives, a primitive with no attributes) was never read.
Each missing key must be read as empty, and each case below has a twin that differs only in
colour, so a detector that stopped early or answered one way for all of them fails.
"""

from __future__ import annotations

import json
import struct

import pytest

from app.texture_audit import is_geometry_only_glb

_RED = {"pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.1, 0.1, 1.0]}}
_GREY = {"pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0]}}


def _glb(doc: dict) -> bytes:
    raw = json.dumps(doc).encode("utf-8")
    raw += b" " * ((4 - len(raw) % 4) % 4)
    return (
        b"glTF"
        + struct.pack("<II", 2, 12 + 8 + len(raw))
        + struct.pack("<II", len(raw), 0x4E4F534A)
        + raw
    )


@pytest.mark.parametrize(
    "meshes",
    [
        None,  # no "meshes" key at all
        [{}],  # a mesh with no "primitives"
        [{"primitives": [{}]}],  # a primitive with no "attributes"
    ],
    ids=["no-meshes", "no-primitives", "no-attributes"],
)
def test_missing_optional_keys_are_read_as_empty(meshes):
    def doc(materials):
        d = {"asset": {"version": "2.0"}, "materials": materials}
        if meshes is not None:
            d["meshes"] = meshes
        return d

    assert is_geometry_only_glb(_glb(doc([_GREY]))) is True
    assert is_geometry_only_glb(_glb(doc([_GREY, _RED]))) is False


def test_a_colour_attribute_after_a_primitive_without_attributes_still_counts():
    """The bare primitive comes first, so stopping at it would miss the COLOR_0 after it."""
    doc = {
        "materials": [_GREY],
        "meshes": [
            {"primitives": [{}]},
            {"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}}]},
        ],
    }
    assert is_geometry_only_glb(_glb(doc)) is False
    del doc["meshes"][1]["primitives"][0]["attributes"]["COLOR_0"]
    assert is_geometry_only_glb(_glb(doc)) is True
