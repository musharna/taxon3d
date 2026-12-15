"""Pack a GLB from literal numbers for the `app.topology` tests: which meshes there are, which
nodes place them where, and exactly what their index buffers say (in range or not)."""

from __future__ import annotations

import json
import struct

import numpy as np


def pack_glb(meshes, nodes=None, *, mode=4) -> bytes:
    """A GLB of `meshes` [(positions, indices-or-None)], placed by `nodes` [(mesh, translation)].

    With `nodes` omitted every mesh gets one node at the origin.
    """
    if nodes is None:
        nodes = [(i, (0.0, 0.0, 0.0)) for i in range(len(meshes))]
    blob = b""
    views, accessors, gltf_meshes = [], [], []

    def add(data: bytes, **acc) -> int:
        nonlocal blob
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob += data + b"\0" * (-len(data) % 4)
        accessors.append({"bufferView": len(views) - 1, **acc})
        return len(accessors) - 1

    for positions, indices in meshes:
        pos = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
        prim = {
            "attributes": {
                "POSITION": add(
                    pos.tobytes(),
                    componentType=5126,
                    count=len(pos),
                    type="VEC3",
                    min=pos.min(axis=0).tolist(),
                    max=pos.max(axis=0).tolist(),
                )
            },
            "mode": mode,
        }
        if indices is not None:
            idx = np.asarray(indices, dtype=np.uint32).ravel()
            prim["indices"] = add(idx.tobytes(), componentType=5125, count=len(idx), type="SCALAR")
        gltf_meshes.append({"primitives": [prim]})

    doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "accessors": accessors,
        "meshes": gltf_meshes,
        "nodes": [{"mesh": m, "translation": list(t)} for m, t in nodes],
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "scene": 0,
    }
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    return (
        b"glTF"
        + struct.pack("<II", 2, total)
        + struct.pack("<I", len(js))
        + b"JSON"
        + js
        + struct.pack("<I", len(blob))
        + b"BIN\0"
        + blob
    )
