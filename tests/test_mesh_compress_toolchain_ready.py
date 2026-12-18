"""Exact values for `mesh_compress.toolchain_ready`, which decides whether the real-CLI test runs.

No test called it with the CLI set, missing or present, so each of its three ways to say no, the
Node it asks about and its one way to say yes could change unseen. Node detection is a recorder.
"""

from __future__ import annotations

from app import mesh_compress


def _detect(monkeypatch, major):
    seen = []

    def fake(binary):
        seen.append(binary)
        return major

    monkeypatch.setattr(mesh_compress, "detect_node_major", fake)
    return seen


def test_no_cli_is_not_ready_and_node_is_not_asked(monkeypatch):
    monkeypatch.delenv("BIO3D_GLTF_TRANSFORM_CLI", raising=False)
    seen = _detect(monkeypatch, 22)
    assert mesh_compress.toolchain_ready() is False
    assert seen == []


def test_a_cli_path_that_does_not_exist_is_not_ready(monkeypatch, tmp_path):
    monkeypatch.setenv("BIO3D_GLTF_TRANSFORM_CLI", str(tmp_path / "missing.js"))
    seen = _detect(monkeypatch, 22)
    assert mesh_compress.toolchain_ready() is False
    assert seen == []


def test_an_existing_cli_with_node_is_ready(monkeypatch, tmp_path):
    cli = tmp_path / "cli.js"
    cli.write_text("")
    monkeypatch.setenv("BIO3D_GLTF_TRANSFORM_CLI", str(cli))
    monkeypatch.setenv("BIO3D_NODE_BIN", "/opt/n/node")
    seen = _detect(monkeypatch, 20)
    assert mesh_compress.toolchain_ready() is True
    assert seen == ["/opt/n/node"]


def test_an_existing_cli_without_node_is_not_ready(monkeypatch, tmp_path):
    cli = tmp_path / "cli.js"
    cli.write_text("")
    monkeypatch.setenv("BIO3D_GLTF_TRANSFORM_CLI", str(cli))
    monkeypatch.setenv("BIO3D_NODE_BIN", "/opt/n/node")
    seen = _detect(monkeypatch, None)
    assert mesh_compress.toolchain_ready() is False
    assert seen == ["/opt/n/node"]
