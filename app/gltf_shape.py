"""Shape checks for walking a GLB's glTF JSON before any reader indexes it.

A GLB's JSON chunk is the file's own claim about itself. Every reader here walks the same path
(meshes -> primitives -> attributes, accessors, bufferViews, images, materials), and a reader
that indexes it as the glTF schema promises raises a bare AttributeError or TypeError on a JSON
array, a null mesh or a string where a list belongs. `hero_points` was fixed for that in #194;
`texture_audit`, `texture_downscale`, `mesh_compress` and `mesh_lod` kept their own unchecked
walks until the 2026-12-14 property pass. These helpers turn every such shape into
`MalformedGLB`, a ValueError that names the field, which is what each caller already treats as
an unreadable GLB.
"""

from __future__ import annotations

from collections.abc import Iterator


class MalformedGLB(ValueError):
    """The bytes are a GLB container whose glTF JSON does not have the shape a reader walks
    (meshes -> primitives -> attributes -> accessors -> bufferViews, images, materials)."""


def need(cond: bool, what: str) -> None:
    if not cond:
        raise MalformedGLB(f"malformed GLB: {what}")


def document(js) -> dict:
    """The parsed JSON chunk, which glTF requires to be an object."""
    need(isinstance(js, dict), "glTF JSON chunk is not an object")
    return js


def items(parent: dict, key: str, kind: type, where: str, *, null_is_absent: bool = False) -> list:
    """parent[key] as a list whose every item is a `kind` (absent -> []). A JSON null is
    malformed unless the caller has decided to read it as absent."""
    seq = parent.get(key, [])
    if seq is None and null_is_absent:
        return []
    need(isinstance(seq, list), f"{where}.{key} is not an array")
    for i, item in enumerate(seq):
        need(isinstance(item, kind), f"{where}.{key}[{i}] is not a {kind.__name__}")
    return seq


def obj(parent: dict, key: str, where: str) -> dict:
    """parent[key] as an object (absent -> {})."""
    value = parent.get(key, {})
    need(isinstance(value, dict), f"{where}.{key} is not an object")
    return value


def is_count(value) -> bool:
    """A non-negative int, and not a bool (JSON true is not an index or a length)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def count(parent: dict, key: str, where: str, default: int = 0) -> int:
    """parent[key] as a non-negative int (absent -> default): an offset, a length or a count."""
    value = parent.get(key, default)
    need(is_count(value), f"{where}.{key} {value!r} is not a non-negative integer")
    return value


def primitives(js: dict) -> Iterator[dict]:
    """Every primitive (a dict whose `attributes`, if present, is an object) of every mesh."""
    for mi, m in enumerate(items(js, "meshes", dict, "glTF")):
        for pi, pr in enumerate(items(m, "primitives", dict, f"meshes[{mi}]")):
            obj(pr, "attributes", f"meshes[{mi}].primitives[{pi}]")
            yield pr
