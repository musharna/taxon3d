"""`mesh_lod.write_best_lod`, pinned to exact values (nightly mutation survivors, #195).

test_lod_tier_choice.py replaces `generate_lod` with stand-ins that ignore their arguments and
always has a texture tier to fall back on, so nothing read what `write_best_lod` passes to
`generate_lod`, or whether a geometry refusal is re-raised when the texture tier has nothing
either. No Node, no subprocess: `generate_lod` is replaced in-process.
"""

from __future__ import annotations

import pytest

from app import mesh_lod
from tests.test_texture_downscale import build_glb


def test_generate_lod_gets_the_source_destination_node_and_cli(tmp_path, monkeypatch):
    src, dst = tmp_path / "m.glb", tmp_path / "m.lod.glb"
    src.write_bytes(build_glb([]))
    calls = []

    def fake_generate(s, d, **kw):
        calls.append((s, d, kw))
        d.write_bytes(b"geometry")
        return mesh_lod.LodResult(10, 1, 10, 3, kept=True)

    monkeypatch.setattr(mesh_lod, "generate_lod", fake_generate)

    assert mesh_lod.write_best_lod(src, dst, node="node-bin", cli_entry="cli.js") == "geometry"
    assert calls == [(src, dst, {"node": "node-bin", "cli_entry": "cli.js"})]
    assert dst.read_bytes() == b"geometry"


@pytest.mark.parametrize(
    "refusal",
    [mesh_lod.LodCollapsed("kept 1 of 10,000"), mesh_lod.LodChangedTheModel("lost a material")],
    ids=["collapsed", "changed"],
)
def test_a_geometry_refusal_is_raised_when_the_texture_tier_has_nothing(
    tmp_path, monkeypatch, refusal
):
    """A source with no image gives the texture tier nothing to cut, so the geometry refusal is
    the answer and must reach the caller, with any stale companion removed first."""
    src, dst = tmp_path / "m.glb", tmp_path / "m.lod.glb"
    src.write_bytes(build_glb([]))
    dst.write_bytes(b"stale")

    def refuse(s, d, **kw):
        raise refusal

    monkeypatch.setattr(mesh_lod, "generate_lod", refuse)
    with pytest.raises(type(refusal)) as exc:
        mesh_lod.write_best_lod(src, dst, node="n", cli_entry="c")
    assert exc.value is refusal
    assert not dst.exists()

    def keep(s, d, **kw):
        d.write_bytes(b"geometry")
        return mesh_lod.LodResult(10, 1, 10, 3, kept=True)

    monkeypatch.setattr(mesh_lod, "generate_lod", keep)
    assert mesh_lod.write_best_lod(src, dst, node="n", cli_entry="c") == "geometry"
    assert dst.read_bytes() == b"geometry"
