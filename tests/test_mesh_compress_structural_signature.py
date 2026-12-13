"""Exact values for `mesh_compress.structural_signature`, the fidelity guard every served
mesh passes through.

The test beside it read three counts of one single-primitive document, so the mesh count, the
union of attributes across primitives and every missing-key default could change unseen. These
compare the whole signature with a literal.
"""

from __future__ import annotations

from app import mesh_compress
from tests.test_mesh_compress import build_glb


def _sig(doc):
    return mesh_compress.structural_signature(build_glb(doc))


def test_signature_counts_everything_and_unions_attributes_across_primitives():
    doc = {
        "asset": {"version": "2.0"},
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0}}, {"attributes": {"NORMAL": 1}}]},
            {"primitives": [{"attributes": {"TEXCOORD_0": 2, "POSITION": 3}}]},
            {"primitives": [{"attributes": {"COLOR_0": 4}}]},
        ],
        "materials": [{}, {}],
        "textures": [{}, {}, {}],
        "images": [{}, {}, {}, {}, {}],
    }
    assert _sig(doc) == {
        "meshes": 3,
        "materials": 2,
        "textures": 3,
        "images": 5,
        "attributes": ("COLOR_0", "NORMAL", "POSITION", "TEXCOORD_0"),
    }


def test_signature_of_a_document_with_nothing_in_it():
    assert _sig({"asset": {"version": "2.0"}}) == {
        "meshes": 0,
        "materials": 0,
        "textures": 0,
        "images": 0,
        "attributes": (),
    }


def test_a_mesh_without_primitives_and_a_primitive_without_attributes_add_nothing():
    doc = {
        "meshes": [{}, {"primitives": [{}, {"attributes": {"POSITION": 0}}]}],
    }
    assert _sig(doc) == {
        "meshes": 2,
        "materials": 0,
        "textures": 0,
        "images": 0,
        "attributes": ("POSITION",),
    }
