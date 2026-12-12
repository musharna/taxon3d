"""Exact-value tests for `hero_points._meshes` (#195).

`_meshes` walks glTF meshes -> primitives and yields each primitive whose `attributes`, if
present, is an object. Its tests reached it through the public readers and asked for *some*
"malformed GLB" error, so the nightly left 6 of its 29 mutants alive: every place a refusal
names (`glTF.meshes`, `meshes[i].primitives`, `meshes[i].primitives[j].attributes`) could
change with no test failing. Each refusal below names the second mesh or the third
primitive, so a message that always named the first would fail too, and sits beside a
document that walks.
"""

from __future__ import annotations

import pytest

from app import hero_points as hp

_A = {"attributes": {"POSITION": 0}}
_B = {"attributes": {"POSITION": 1}, "mode": 0}
_C = {"indices": 2}  # no attributes at all: yielded, and each reader then skips it
_D = {"attributes": {}}


def _doc() -> dict:
    return {"meshes": [{"primitives": [_A]}, {"primitives": [_B, _C, _D]}, {}]}


def _assert_the_document_walks() -> None:
    walked = list(hp._meshes(_doc()))
    assert walked == [_A, _B, _C, _D]
    assert [id(p) for p in walked] == [id(_A), id(_B), id(_C), id(_D)]  # the objects, in order


def _refusal(js: dict) -> str:
    with pytest.raises(hp.MalformedGLB) as refused:
        list(hp._meshes(js))
    return str(refused.value)


def test_every_primitive_of_every_mesh_is_yielded_in_order():
    _assert_the_document_walks()
    assert list(hp._meshes({})) == []  # no meshes
    assert list(hp._meshes({"meshes": []})) == []
    assert list(hp._meshes({"meshes": [{}, {"primitives": []}]})) == []


@pytest.mark.parametrize(
    ("js", "message"),
    [
        ({"meshes": {"0": {}}}, "malformed GLB: glTF.meshes is not an array"),
        ({"meshes": [{}, None]}, "malformed GLB: glTF.meshes[1] is not a dict"),
        (
            {"meshes": [{"primitives": [_A]}, {"primitives": _A}]},
            "malformed GLB: meshes[1].primitives is not an array",
        ),
        (
            {"meshes": [{"primitives": [_A]}, {"primitives": [_B, _C, [_D]]}]},
            "malformed GLB: meshes[1].primitives[2] is not a dict",
        ),
        (
            {"meshes": [{"primitives": [_A]}, {"primitives": [_B, _C, {"attributes": [0]}]}]},
            "malformed GLB: meshes[1].primitives[2].attributes is not an object",
        ),
        (
            {"meshes": [{"primitives": [_A]}, {"primitives": [_B, _C, {"attributes": None}]}]},
            "malformed GLB: meshes[1].primitives[2].attributes is not an object",
        ),
    ],
)
def test_a_refusal_names_the_mesh_and_primitive_it_found(js, message):
    _assert_the_document_walks()
    assert _refusal(js) == message
