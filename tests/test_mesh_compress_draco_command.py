"""Exact value for `mesh_compress.draco_command`.

Its test checked membership and order of a few elements, so an extra argument, a `Path` passed
through unconverted and the subcommand's spelling could change unseen. This compares the whole
argv, every element a `str`.
"""

from __future__ import annotations

from pathlib import Path

from app import mesh_compress


def test_the_whole_command(tmp_path):
    src, dst = tmp_path / "a.glb", tmp_path / "b.glb"
    cmd = mesh_compress.draco_command("nodebin", Path("/cli/entry.js"), src, dst)
    assert cmd == ["nodebin", "/cli/entry.js", "draco", str(src), str(dst)]
    assert all(type(part) is str for part in cmd)
