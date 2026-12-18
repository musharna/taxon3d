"""`generate_lod` must never leave a `dst` it has not vouched for, and an unreadable LOD is a
refusal, not a crash.

The docstring's promise is "`dst` is removed when the result is not kept, so a caller cannot
accidentally ship it". On the 2026-12-15 correctness review that held only for the two
integrity refusals. Every other way out left `dst` on disk:

* the draco stage exiting non-zero after writing (a partial or garbage file),
* the toolchain timing out mid-write,
* draco writing bytes that are not a GLB at all — `check_lod` then raised `NotAGlb`, a
  ValueError, which `write_best_lod` did not treat as a refusal and the export's per-mesh
  `except (LodCollapsed, LodChangedTheModel)` (`scripts/export_public.py`) did not catch, so one
  bad toolchain output aborted the whole export AND left the junk `x.lod.glb` in the reused
  output directory.

And `run`'s `out.is_file()` check, which exists to catch a stage that exited 0 without writing,
could not see that case when `dst` already held an LOD from an earlier export into the same
directory: the stale file was read, gated and returned as this run's result.

`subprocess.run` is replaced by an in-process stand-in throughout: no Node, no subprocess.
"""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import pytest

from app import mesh_lod
from app.mesh_compress import NotAGlb


def _glb(tris: int, *, materials: int = 1, pad: int = 0) -> bytes:
    doc = {
        "asset": {"version": "2.0"},
        "accessors": [{"count": tris * 3}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 0}]}],
        "materials": [{} for _ in range(materials)],
    }
    raw = json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    body = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    if pad:
        body += struct.pack("<II", pad, 0x004E4942) + b"\0" * pad
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def _glb_from_json(raw: bytes) -> bytes:
    """A GLB container whose JSON chunk is exactly `raw` (padded), valid or not."""
    raw += b" " * (-len(raw) % 4)
    body = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


SRC = _glb(10_000, pad=8_000)
LOD = _glb(2_500, pad=800)
#: What an earlier export left at `dst`: a perfectly good-looking LOD, but not this run's.
STALE = _glb(3_000, pad=900)


class _Toolchain:
    """Stands in for `subprocess.run`. `final` is what draco writes (None: writes nothing);
    `draco_exit` its return code; `draco_raises` an exception raised after writing."""

    def __init__(self, *, final: bytes | None = LOD, draco_exit: int = 0, draco_raises=None):
        self.final, self.draco_exit, self.draco_raises = final, draco_exit, draco_raises
        self.verbs: list[str] = []

    def __call__(self, cmd, **kwargs):
        verb, src, out = cmd[2], Path(cmd[3]), Path(cmd[4])
        self.verbs.append(verb)
        if verb != "draco":
            out.write_bytes(src.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if self.final is not None:
            out.write_bytes(self.final)
        if self.draco_raises is not None:
            raise self.draco_raises
        return subprocess.CompletedProcess(cmd, self.draco_exit, stdout="", stderr="draco said no")


def _setup(tmp_path, monkeypatch, *, stale: bool = False, **toolchain):
    src = tmp_path / "m.glb"
    src.write_bytes(SRC)
    dst = tmp_path / "m.lod.glb"
    if stale:
        dst.write_bytes(STALE)
    monkeypatch.setattr(subprocess, "run", _Toolchain(**toolchain))
    return src, dst


def _positive_control(tmp_path, monkeypatch):
    """The same call, on a working toolchain, still keeps and leaves exactly its own LOD."""
    good = tmp_path / "good"
    good.mkdir()
    src, dst = _setup(good, monkeypatch)
    res = mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")
    assert res.kept is True
    assert (res.source_triangles, res.lod_triangles) == (10_000, 2_500)
    assert dst.read_bytes() == LOD


# --------------------------------------------------------------------------- dst is owned


@pytest.mark.parametrize("stale", [False, True], ids=["fresh-dir", "stale-lod-present"])
def test_a_failed_draco_stage_that_wrote_a_file_leaves_no_dst(tmp_path, monkeypatch, stale):
    src, dst = _setup(tmp_path, monkeypatch, stale=stale, final=b"half a file", draco_exit=1)

    with pytest.raises(RuntimeError, match=r"^gltf-transform draco failed for m\.glb \(exit 1\)"):
        mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")

    assert not dst.exists()
    _positive_control(tmp_path, monkeypatch)


def test_a_timeout_mid_write_leaves_no_dst(tmp_path, monkeypatch):
    timeout = subprocess.TimeoutExpired(["node"], 900)
    src, dst = _setup(tmp_path, monkeypatch, final=b"partial", draco_raises=timeout)

    with pytest.raises(subprocess.TimeoutExpired):
        mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")

    assert not dst.exists()
    _positive_control(tmp_path, monkeypatch)


def test_a_stale_lod_is_not_mistaken_for_this_runs_draco_output(tmp_path, monkeypatch):
    """Draco exits 0 and writes nothing. `run` exists to call that a failure; with an earlier
    export's LOD already at `dst` it used to read that file instead and return kept=True with
    the stale file's 3,000 triangles."""
    src, dst = _setup(tmp_path, monkeypatch, stale=True, final=None)

    with pytest.raises(RuntimeError, match=r"^gltf-transform draco failed for m\.glb \(exit 0\)"):
        mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")

    assert not dst.exists()
    _positive_control(tmp_path, monkeypatch)


def test_a_stale_lod_is_replaced_by_this_runs_output(tmp_path, monkeypatch):
    src, dst = _setup(tmp_path, monkeypatch, stale=True)
    res = mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")
    assert res.lod_triangles == 2_500
    assert dst.read_bytes() == LOD


# --------------------------------------------------------------------------- unreadable LOD


@pytest.mark.parametrize(
    "junk",
    [
        b"not a glb at all, just junk bytes",
        _glb_from_json(b"{not json"),
        _glb_from_json(b"\xff\xfe"),  # not UTF-8
        _glb_from_json(b"[1, 2, 3]"),  # JSON, but not an object
        _glb_from_json(json.dumps({"meshes": {"0": {}}}).encode()),  # wrong shape
        _glb_from_json(
            json.dumps(
                {
                    "accessors": [{"count": -3}],
                    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 0}]}],
                    "materials": [{}],
                }
            ).encode()
        ),  # signature matches the source, but the triangle count cannot be read
    ],
    ids=["not-glb", "bad-json", "not-utf8", "json-array", "meshes-object", "negative-count"],
)
def test_an_unreadable_lod_is_refused_as_a_changed_model(junk, tmp_path, monkeypatch):
    with pytest.raises(mesh_lod.LodChangedTheModel, match="not a readable GLB") as exc:
        mesh_lod.check_lod(SRC, junk)
    assert isinstance(exc.value.__cause__, ValueError)

    src, dst = _setup(tmp_path, monkeypatch, final=junk)
    with pytest.raises(mesh_lod.LodChangedTheModel):
        mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")
    assert not dst.exists()

    assert mesh_lod.check_lod(SRC, LOD) is None
    _positive_control(tmp_path, monkeypatch)


def test_an_unreadable_source_is_still_a_value_error_not_a_refused_lod():
    """The SOURCE being unreadable is not the LOD's fault, and saying the LOD 'altered the
    model' would point at the wrong file."""
    with pytest.raises(NotAGlb):
        mesh_lod.check_lod(b"junk", LOD)
    with pytest.raises(NotAGlb):
        mesh_lod.check_lod(b"junk", b"junk")


# --------------------------------------------------------------------------- the batch path


def _export_like(meshes: list[tuple[Path, Path]]) -> dict:
    """The per-mesh refusal handling of `scripts/export_public.py` (`except (LodCollapsed,
    LodChangedTheModel)`: count it, ship the full mesh, go on)."""
    stats = {"generated": 0, "refused": 0, "not_worth_it": 0}
    for src, dst in meshes:
        try:
            tier = mesh_lod.write_best_lod(src, dst, node="n", cli_entry="c")
        except (mesh_lod.LodCollapsed, mesh_lod.LodChangedTheModel):
            stats["refused"] += 1
        else:
            stats["generated" if tier else "not_worth_it"] += 1
    return stats


def test_one_unreadable_lod_does_not_abort_the_export_or_leave_its_junk(tmp_path, monkeypatch):
    meshes = []
    for name in ("a", "b", "c"):
        src = tmp_path / f"{name}.glb"
        src.write_bytes(SRC)
        meshes.append((src, tmp_path / f"{name}.lod.glb"))
    meshes[1][1].write_bytes(STALE)  # b also has an earlier export's LOD beside it

    good, bad = _Toolchain(), _Toolchain(final=b"junk from a broken draco")
    # Route by source: only weld reads b.glb itself; simplify and draco read temp files, so
    # they go to whichever toolchain the last weld chose.
    last = {"tc": good}

    def routed(cmd, **kwargs):
        if cmd[2] == "weld":
            last["tc"] = bad if Path(cmd[3]).name == "b.glb" else good
        return last["tc"](cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", routed)

    assert _export_like(meshes) == {"generated": 2, "refused": 1, "not_worth_it": 0}
    assert meshes[0][1].read_bytes() == LOD
    assert not meshes[1][1].exists()
    assert meshes[2][1].read_bytes() == LOD


def test_an_lod_written_over_its_own_source_is_refused_before_anything_is_touched(
    tmp_path, monkeypatch
):
    """`lod_path` returns a non-GLB path unchanged, so `generate_lod(x, lod_path(x))` names the
    source twice. Clearing `dst` first must not then delete the source mesh."""
    src, _dst = _setup(tmp_path, monkeypatch)
    tc = subprocess.run

    with pytest.raises(ValueError, match="LOD destination is the source itself"):
        mesh_lod.generate_lod(src, tmp_path / "." / "m.glb", node="n", cli_entry="c")

    assert src.read_bytes() == SRC
    assert tc.verbs == []
    _positive_control(tmp_path, monkeypatch)
