"""Exact values for `mesh_compress.cli_entry`, the gltf-transform CLI the export runs.

No test read it with the variable set, unset or empty, so its name and the `None` an empty value
maps to could change unseen.
"""

from __future__ import annotations

from app import mesh_compress


def test_unset_is_none(monkeypatch):
    monkeypatch.delenv("BIO3D_GLTF_TRANSFORM_CLI", raising=False)
    assert mesh_compress.cli_entry() is None


def test_empty_is_none_beside_a_set_value(monkeypatch):
    monkeypatch.setenv("BIO3D_GLTF_TRANSFORM_CLI", "")
    assert mesh_compress.cli_entry() is None
    monkeypatch.setenv("BIO3D_GLTF_TRANSFORM_CLI", "/srv/gt/cli.js")
    assert mesh_compress.cli_entry() == "/srv/gt/cli.js"
