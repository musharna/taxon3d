"""Read a POINTS GLB back by its own layout (header, JSON chunk, binary chunk), not by the
library that wrote it, so a test compares the positions and colours a viewer is handed."""

from __future__ import annotations

import json
import struct

import numpy as np

_DTYPES = {5121: np.uint8, 5126: np.float32}
_WIDTH = {"VEC3": 3, "VEC4": 4}


def glb_points(glb):
    """(positions, colours or None) as the GLB stores them, from its single POINTS primitive."""
    magic, version, total = struct.unpack_from("<4sII", glb, 0)
    assert (magic, version, total) == (b"glTF", 2, len(glb))
    json_len, json_tag = struct.unpack_from("<I4s", glb, 12)
    doc = json.loads(glb[20 : 20 + json_len])
    bin_len, bin_tag = struct.unpack_from("<I4s", glb, 20 + json_len)
    assert (json_tag, bin_tag) == (b"JSON", b"BIN\x00")
    blob = glb[28 + json_len : 28 + json_len + bin_len]

    def read(index):
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        width = _WIDTH[accessor["type"]]
        flat = np.frombuffer(
            blob, _DTYPES[accessor["componentType"]], accessor["count"] * width, start
        )
        return flat.reshape(-1, width)

    (mesh,) = doc["meshes"]
    (primitive,) = mesh["primitives"]
    assert primitive["mode"] == 0  # POINTS
    # No node moves the cloud, so the stored positions are where a viewer draws them.
    assert all(set(node) <= {"name", "mesh"} for node in doc["nodes"])
    attributes = primitive["attributes"]
    assert set(attributes) <= {"POSITION", "COLOR_0"}
    colors = read(attributes["COLOR_0"]) if "COLOR_0" in attributes else None
    return read(attributes["POSITION"]), colors
