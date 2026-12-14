"""`mesh_lod.generate_lod`, pinned to exact values (nightly mutation survivors, #195).

Its only test runs the real Node toolchain and skips without it, so the nightly reported all 118
of its mutants as "no tests". Here `subprocess.run` is replaced by an in-process stand-in that
records every call and writes each stage's output file, so the whole pipeline runs with no
Node, no subprocess and no network: the three command lines, the run options, the temporary
directory, the returned result, the removal of a refused LOD, and the failure message of each
stage are all read exactly.
"""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import pytest

from app import mesh_lod

RUN_KWARGS = {"capture_output": True, "text": True, "timeout": 900, "check": False}


def _glb(tris: int, *, materials: int = 1, pad: int = 0) -> bytes:
    """A GLB of one indexed triangle primitive, with a BIN chunk of `pad` bytes for size."""
    doc = {
        "asset": {"version": "2.0"},
        "accessors": [{"count": tris * 3}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 0}]}],
        "materials": [{} for _ in range(materials)],
    }
    raw = json.dumps(doc).encode()
    raw += b" " * ((4 - len(raw) % 4) % 4)
    body = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    if pad:
        body += struct.pack("<II", pad, 0x004E4942) + b"\0" * pad
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


SRC = _glb(10_000, pad=8_000)
SIMPLIFIED = _glb(2_500, pad=40_000)  # simplify decodes Draco: its output is the largest
LOD = _glb(2_500, pad=800)


class _Toolchain:
    """Stands in for `subprocess.run`. Records each call, reads the stage's input (which must be
    the file the previous stage wrote) and writes its output, unless told to fail."""

    def __init__(self, *, final: bytes = LOD, fail: dict | None = None):
        self.final = final
        self.fail = fail or {}  # verb -> (returncode, writes_output, stdout, stderr)
        self.calls: list[tuple[list[str], dict]] = []
        self.inputs: list[bytes] = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        verb, src, out = cmd[2], Path(cmd[3]), Path(cmd[4])
        self.inputs.append(src.read_bytes())
        returncode, writes, stdout, stderr = self.fail.get(verb, (0, True, "", ""))
        if writes:
            out.write_bytes(
                {"weld": src.read_bytes(), "simplify": SIMPLIFIED, "draco": self.final}[verb]
            )
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)


def _setup(tmp_path, monkeypatch, **toolchain) -> tuple[Path, Path, _Toolchain]:
    src = tmp_path / "m.glb"
    src.write_bytes(SRC)
    dst = tmp_path / "m.lod.glb"
    tc = _Toolchain(**toolchain)
    monkeypatch.setattr(subprocess, "run", tc)
    return src, dst, tc


def test_weld_then_simplify_then_draco_with_exact_argv_options_and_result(tmp_path, monkeypatch):
    src, dst, tc = _setup(tmp_path, monkeypatch)

    res = mesh_lod.generate_lod(src, dst, node="node-bin", cli_entry=Path("cli.js"))

    assert res == mesh_lod.LodResult(
        source_bytes=len(SRC),
        lod_bytes=len(LOD),
        source_triangles=10_000,
        lod_triangles=2_500,
        kept=True,
    )
    assert dst.read_bytes() == LOD
    (weld, weld_kw), (simplify, simplify_kw), (draco, draco_kw) = tc.calls
    tmp = Path(weld[4]).parent
    assert tmp.name.startswith("bio3d-lod-")
    welded, reduced = str(tmp / "welded.glb"), str(tmp / "reduced.glb")
    assert weld == ["node-bin", "cli.js", "weld", str(src), welded]
    assert simplify == ["node-bin", "cli.js", "simplify", welded, reduced] + [
        "--ratio",
        "0.25",
        "--error",
        "0.001",
        "--lock-border",
        "false",
    ]
    assert draco == ["node-bin", "cli.js", "draco", reduced, str(dst)]
    assert weld_kw == simplify_kw == draco_kw == RUN_KWARGS
    assert tc.inputs == [SRC, SRC, SIMPLIFIED]
    assert not tmp.exists(), "the ~124 MB intermediates must not outlive the call"


def test_ratio_error_and_timeout_reach_the_commands_and_paths_may_be_text(tmp_path, monkeypatch):
    src, dst, tc = _setup(tmp_path, monkeypatch)

    res = mesh_lod.generate_lod(
        str(src), str(dst), node="n", cli_entry="c", ratio=0.5, error=0.01, timeout=60
    )

    assert res.kept is True
    assert tc.calls[1][0][5:] == ["--ratio", "0.5", "--error", "0.01", "--lock-border", "false"]
    assert [kw for _cmd, kw in tc.calls] == [{**RUN_KWARGS, "timeout": 60}] * 3


def test_an_lod_too_close_to_its_source_is_reported_and_removed(tmp_path, monkeypatch):
    close = _glb(2_500, pad=6_000)  # 4x fewer triangles, but under 1.5x fewer bytes
    src, dst, _tc = _setup(tmp_path, monkeypatch, final=close)

    res = mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")

    assert res == mesh_lod.LodResult(
        source_bytes=len(SRC),
        lod_bytes=len(close),
        source_triangles=10_000,
        lod_triangles=2_500,
        kept=False,
    )
    assert not dst.exists()


@pytest.mark.parametrize(
    ("final", "error"),
    [
        (_glb(2_500, materials=0, pad=800), mesh_lod.LodChangedTheModel),
        (_glb(150, pad=800), mesh_lod.LodCollapsed),  # floor is 200 of 10,000
    ],
    ids=["changed", "collapsed"],
)
def test_an_lod_that_fails_the_integrity_gate_raises_and_is_removed(
    tmp_path, monkeypatch, final, error
):
    src, dst, _tc = _setup(tmp_path, monkeypatch, final=final)
    with pytest.raises(error):
        mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")
    assert not dst.exists()

    good = tmp_path / "good"
    good.mkdir()
    good_src, good_dst, _tc = _setup(good, monkeypatch)
    assert mesh_lod.generate_lod(good_src, good_dst, node="n", cli_entry="c").kept is True
    assert good_dst.read_bytes() == LOD


@pytest.mark.parametrize("verb", ["weld", "simplify", "draco"])
def test_a_failed_stage_names_itself_and_runs_nothing_after_it(tmp_path, monkeypatch, verb):
    src, dst, tc = _setup(
        tmp_path, monkeypatch, fail={verb: (1, True, "ignored stdout", "  boom\n")}
    )

    with pytest.raises(RuntimeError) as exc:
        mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")

    assert str(exc.value) == f"gltf-transform {verb} failed for m.glb (exit 1): boom"
    assert [cmd[2] for cmd, _kw in tc.calls] == ["weld", "simplify", "draco"][
        : ["weld", "simplify", "draco"].index(verb) + 1
    ]

    monkeypatch.setattr(subprocess, "run", _Toolchain())
    assert mesh_lod.generate_lod(src, dst, node="n", cli_entry="c").kept is True


@pytest.mark.parametrize(
    ("fail", "detail"),
    [
        ((0, False, "  only stdout \n", ""), "(exit 0): only stdout"),  # no output file
        ((2, False, "", ""), "(exit 2): "),  # nothing said at all
        ((1, True, "", "e" * 500), "(exit 1): " + "e" * 400),  # long stderr is cut
    ],
    ids=["no-output", "silent", "long-stderr"],
)
def test_the_failure_detail_is_stderr_else_stdout_cut_to_400(tmp_path, monkeypatch, fail, detail):
    src, dst, _tc = _setup(tmp_path, monkeypatch, fail={"simplify": fail})

    with pytest.raises(RuntimeError) as exc:
        mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")

    assert str(exc.value) == f"gltf-transform simplify failed for m.glb {detail}"

    monkeypatch.setattr(subprocess, "run", _Toolchain())
    assert mesh_lod.generate_lod(src, dst, node="n", cli_entry="c").kept is True
