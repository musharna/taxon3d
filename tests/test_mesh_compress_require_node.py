"""Exact values for `mesh_compress.require_node`, the export's up-front Node check.

Its tests asked whether "20" and "18" occurred in a message, so the binary it asks about, the
floor's exact edge (19 refused, 20 accepted) and the wording of both refusals could change
unseen. Each refusal here is compared whole, beside a Node that is accepted.
"""

from __future__ import annotations

import pytest

from app import mesh_compress


def _detect(monkeypatch, major):
    seen = []

    def fake(binary):
        seen.append(binary)
        return major

    monkeypatch.setattr(mesh_compress, "detect_node_major", fake)
    return seen


def test_no_node_is_refused_with_the_whole_message(monkeypatch):
    seen = _detect(monkeypatch, None)
    with pytest.raises(mesh_compress.ToolchainUnavailable) as e:
        mesh_compress.require_node("/no/node")
    assert str(e.value) == (
        "no usable Node at '/no/node'. Mesh compression needs Node >= 20; set BIO3D_NODE_BIN to "
        "one, or re-run the export with --no-compress to ship uncompressed meshes."
    )
    assert seen == ["/no/node"]
    _detect(monkeypatch, 22)
    assert mesh_compress.require_node("/no/node") == 22


def test_node_19_is_too_old_with_the_whole_message(monkeypatch):
    seen = _detect(monkeypatch, 19)
    with pytest.raises(mesh_compress.ToolchainUnavailable) as e:
        mesh_compress.require_node("/usr/bin/node")
    assert str(e.value) == (
        "Node 19 at '/usr/bin/node' is too old: the gltf-transform CLI needs >= 20 (it uses "
        "import attributes, and older Node fails with a bare SyntaxError). Set BIO3D_NODE_BIN to "
        "a newer Node, or export with --no-compress."
    )
    assert seen == ["/usr/bin/node"]


def test_node_20_is_accepted_and_returned(monkeypatch):
    seen = _detect(monkeypatch, 20)
    assert mesh_compress.require_node("/usr/local/bin/node") == 20
    assert seen == ["/usr/local/bin/node"]
