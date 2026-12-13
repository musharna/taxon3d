"""Exact values for `mesh_compress.node_binary`, the Node the export runs.

No test read it with the variable set or unset, so its name and the `node` default could
change unseen.
"""

from __future__ import annotations

from app import mesh_compress


def test_defaults_to_node_on_path(monkeypatch):
    monkeypatch.delenv("BIO3D_NODE_BIN", raising=False)
    assert mesh_compress.node_binary() == "node"


def test_the_variable_names_the_binary(monkeypatch):
    monkeypatch.setenv("BIO3D_NODE_BIN", "/opt/conda/envs/n/bin/node")
    assert mesh_compress.node_binary() == "/opt/conda/envs/n/bin/node"
