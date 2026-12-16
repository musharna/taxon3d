"""Resource-leak audit: files, sockets, sessions and temp files on success AND error paths.

Every external effect is stubbed in-process: `subprocess.run` (Node/gltf-transform, Blender),
every HTTP client (an `httpx.MockTransport`, so no socket is opened and no paid API is called),
and the database session factory where a test needs to observe `close()`. Each test carries a
positive control that the valid path still works, so a test cannot pass by the stub doing
nothing.

The tests marked `xfail(strict=True)` reproduce leaks present in the code as of this audit:

* `app/image3d.py` — `generate_tripo` / `generate_fal` / `generate_replicate` / `generate_nvs`
  build a provider transport whose `httpx.Client` is never closed, on success or failure.
* `app/mesh_compress.py` — `compress_glb` leaves a partial or unreadable `dst` behind when the
  tool fails, times out, or writes something that is not a GLB.
* `app/mesh_lod.py` — `generate_lod` / `write_best_lod` leave the same kind of `dst` behind.
* `app/mesh_subject.py` — `_rewrite_without` leaves its `<name>.glb.tmp` beside the asset when
  the export or the verifying reload raises.

When one of those is fixed its xfail turns into an XPASS, which strict mode reports as a
failure: drop the marker then.
"""

from __future__ import annotations

import gc
import json
import subprocess
import warnings
from pathlib import Path

import httpx
import pytest

from app import agentic, commission, database, image3d, mesh_compress, mesh_lod, mesh_subject
from app.client import Taxon3DClient
from tests.test_mesh_compress import _MINIMAL, build_glb
from tests.test_mesh_lod_generate_exact import LOD, SRC, _Toolchain

GLB_BYTES = b"glTF-fake-model-bytes"
# Captured before any test patches it: app.client and app.image3d share the one httpx module, so
# patching `<module>.httpx.Client` replaces it for everybody, this file included.
_REAL_CLIENT = httpx.Client


# --------------------------------------------------------------------------- helpers


class _ClientRecorder:
    """Replaces `httpx.Client` in a module: every client built is a real `httpx.Client` on a
    `MockTransport`, so `is_closed` is the library's own flag and no socket is ever opened."""

    def __init__(self, handler):
        self.handler = handler
        self.clients: list[httpx.Client] = []
        self.requests: list[tuple[str, str]] = []

    def _record(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.method, str(request.url)))
        return self.handler(request)

    def __call__(self, *args, **kwargs):
        kwargs.pop("transport", None)
        client = _REAL_CLIENT(*args, transport=httpx.MockTransport(self._record), **kwargs)
        self.clients.append(client)
        return client


def _json(data, status=200):
    return httpx.Response(status, json=data)


def _tripo_handler(final_status: str):
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url.endswith("/upload"):
            return _json({"code": 0, "data": {"file_token": "ft-1"}})
        if url.endswith("/task") and req.method == "POST":
            return _json({"code": 0, "data": {"task_id": "t-1"}})
        if url.endswith("/task/t-1"):
            out = {"model": "https://dl.example/m.glb"} if final_status == "success" else {}
            return _json({"code": 0, "data": {"status": final_status, "output": out}})
        if url == "https://dl.example/m.glb":
            return httpx.Response(200, content=GLB_BYTES)
        return httpx.Response(404)

    return handler


def _fal_handler(final_status: str):
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == "https://queue.fal.run/fal-ai/trellis":
            return _json(
                {
                    "request_id": "r-1",
                    "status_url": "https://queue.fal.run/status/r-1",
                    "response_url": "https://queue.fal.run/result/r-1",
                }
            )
        if url == "https://queue.fal.run/status/r-1":
            return _json({"status": final_status})
        if url == "https://queue.fal.run/result/r-1":
            return _json({"model_mesh": {"url": "https://dl.example/m.glb"}})
        if url == "https://dl.example/m.glb":
            return httpx.Response(200, content=GLB_BYTES)
        return httpx.Response(404)

    return handler


def _replicate_handler(final_status: str, output):
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == "https://api.replicate.com/v1/models/owner/model":
            schema = {"components": {"schemas": {"Input": {"properties": {"image": {}}}}}}
            return _json({"latest_version": {"id": "v-1", "openapi_schema": schema}})
        if url == "https://api.replicate.com/v1/predictions" and req.method == "POST":
            return _json({"urls": {"get": "https://api.replicate.com/v1/predictions/p-1"}})
        if url == "https://api.replicate.com/v1/predictions/p-1":
            return _json({"status": final_status, "output": output})
        if url == "https://dl.example/m.glb":
            return httpx.Response(200, content=GLB_BYTES)
        if url.startswith("https://dl.example/view"):
            return httpx.Response(200, content=b"view-" + url[-1].encode())
        return httpx.Response(404)

    return handler


def _call_provider(name: str, ok: bool):
    """Call a provider exactly as `image3d.PROVIDERS` / the batch scripts do: no `transport`."""
    if name == "tripo":
        return image3d.generate_tripo(b"img", api_key="k", poll_interval_s=0)
    if name == "fal":
        return image3d.generate_fal(b"img", api_key="k", model="fal-ai/trellis", poll_interval_s=0)
    if name == "replicate":
        return image3d.generate_replicate(
            b"img", api_key="k", model="owner/model", poll_interval_s=0
        )
    return image3d.generate_nvs(b"img", api_key="k", model="owner/model", n_views=2)


def _handler_for(name: str, ok: bool):
    if name == "tripo":
        return _tripo_handler("success" if ok else "failed")
    if name == "fal":
        return _fal_handler("COMPLETED" if ok else "FAILED")
    if name == "replicate":
        return _replicate_handler("succeeded" if ok else "failed", "https://dl.example/m.glb")
    views = ["https://dl.example/view1", "https://dl.example/view2"]
    return _replicate_handler("succeeded" if ok else "failed", views)


_EXPECTED_OK = {
    "tripo": GLB_BYTES,
    "fal": GLB_BYTES,
    "replicate": GLB_BYTES,
    "nvs": [b"view-1", b"view-2"],
}
_EXPECTED_ERR = {
    "tripo": "tripo task t-1 ended: failed",
    "fal": "fal fal-ai/trellis: FAILED",
    "replicate": "replicate owner/model: failed",
    "nvs": "NVS owner/model: failed",
}
_PROVIDERS = ["tripo", "fal", "replicate", "nvs"]
_IMAGE3D_LEAK = (
    "image3d: generate_* builds a transport whose httpx.Client (connection pool) is never "
    "closed, on success and on failure"
)


# --------------------------------------------------------------------------- image3d: HTTP


def test_recorder_sees_a_closed_client_as_closed():
    """Positive control for the detector the image3d tests use: a client that IS closed reads
    closed, one that is not reads open — so `is_closed` discriminates."""
    rec = _ClientRecorder(lambda req: httpx.Response(204))
    a, b = rec(timeout=1), rec(timeout=1)
    assert a.get("https://x.example/").status_code == 204
    a.close()
    assert [c.is_closed for c in rec.clients] == [True, False]
    b.close()


@pytest.mark.parametrize("name", _PROVIDERS)
def test_a_caller_supplied_client_serves_the_whole_flow_without_a_new_one(monkeypatch, name):
    """Positive control: with the client injected, the stubbed flow returns the exact payload and
    the module builds no client of its own. This is the path that does NOT leak, because the
    caller owns (and can close) the client it passed."""
    rec = _ClientRecorder(_handler_for(name, ok=True))
    monkeypatch.setattr(image3d.httpx, "Client", rec)
    own = _REAL_CLIENT(transport=httpx.MockTransport(_handler_for(name, ok=True)))
    transport = {
        "tripo": image3d.TripoTransport,
        "fal": image3d.FalTransport,
        "replicate": image3d.ReplicateTransport,
        "nvs": image3d.NvsReplicateTransport,
    }[name](client=own)
    kw = {"api_key": "k", "transport": transport}
    if name == "tripo":
        got = image3d.generate_tripo(b"img", poll_interval_s=0, **kw)
    elif name == "fal":
        got = image3d.generate_fal(b"img", model="fal-ai/trellis", poll_interval_s=0, **kw)
    elif name == "replicate":
        got = image3d.generate_replicate(b"img", model="owner/model", poll_interval_s=0, **kw)
    else:
        got = image3d.generate_nvs(b"img", model="owner/model", n_views=2, **kw)
    assert got == _EXPECTED_OK[name]
    assert rec.clients == []
    own.close()


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_IMAGE3D_LEAK)
@pytest.mark.parametrize("name", _PROVIDERS)
def test_a_provider_call_closes_the_client_it_built_on_success(monkeypatch, name):
    rec = _ClientRecorder(_handler_for(name, ok=True))
    monkeypatch.setattr(image3d.httpx, "Client", rec)

    got = _call_provider(name, ok=True)

    # Positive control: the flow really ran through the recorded client.
    assert got == _EXPECTED_OK[name]
    assert len(rec.clients) == 1
    assert rec.requests[-1][0] == "GET"
    # The leak: the one client the call built is still open after it returned.
    assert [c.is_closed for c in rec.clients] == [True]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_IMAGE3D_LEAK)
@pytest.mark.parametrize("name", _PROVIDERS)
def test_a_provider_call_closes_the_client_it_built_on_failure(monkeypatch, name):
    rec = _ClientRecorder(_handler_for(name, ok=False))
    monkeypatch.setattr(image3d.httpx, "Client", rec)

    with pytest.raises(image3d.Image3DError) as exc:
        _call_provider(name, ok=False)

    assert str(exc.value) == _EXPECTED_ERR[name]
    assert len(rec.clients) == 1
    assert [c.is_closed for c in rec.clients] == [True]


# --------------------------------------------------------------------------- client.py


def test_taxon3d_client_register_output_closes_the_upload_file_on_success_and_error(
    monkeypatch, tmp_path
):
    """`register_output` opens the GLB itself; the handle must be closed whether the POST
    succeeds or the connection fails. Checked through the file objects `Path.open` handed out,
    and with ResourceWarning promoted to an error across a GC pass."""
    glb = tmp_path / "m.glb"
    glb.write_bytes(GLB_BYTES)
    opened: list = []
    real_open = Path.open

    def spy_open(self, *a, **kw):
        fh = real_open(self, *a, **kw)
        if self == glb:
            opened.append(fh)
        return fh

    monkeypatch.setattr(Path, "open", spy_open)

    def handler(req: httpx.Request) -> httpx.Response:
        if b"fail-me" in req.content:
            raise httpx.ConnectError("refused", request=req)
        return _json({"id": 7, "created": True, "meta": {}})

    rec = _ClientRecorder(handler)
    monkeypatch.setattr("app.client.httpx.Client", rec)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        c = Taxon3DClient("http://arena.test/", admin_token="tok")
        # Positive control: the valid path returns the server's JSON and closes the handle.
        assert c.register_output(1, "gen", glb) == {"id": 7, "created": True, "meta": {}}
        assert rec.requests == [("POST", "http://arena.test/api/outputs")]
        with pytest.raises(httpx.ConnectError):
            c.register_output(1, "fail-me", glb)
        gc.collect()
        assert len(opened) == 2
        assert [fh.closed for fh in opened] == [True, True]
        c.close()
    assert [cl.is_closed for cl in rec.clients] == [True]


# --------------------------------------------------------------------------- database sessions


class _SpySession:
    def __init__(self, raise_on_execute: bool = False):
        self.closed = 0
        self.raise_on_execute = raise_on_execute

    def execute(self, *a, **kw):
        if self.raise_on_execute:
            raise RuntimeError("db exploded")
        raise AssertionError("unexpected execute")

    def close(self):
        self.closed += 1


def test_get_db_closes_its_session_when_the_handler_raises_and_when_it_returns(monkeypatch):
    made: list[_SpySession] = []

    def factory():
        made.append(_SpySession())
        return made[-1]

    monkeypatch.setattr(database, "SessionLocal", factory)

    ok = database.get_db()
    s1 = next(ok)
    with pytest.raises(StopIteration):
        next(ok)  # positive control: normal request end
    assert s1.closed == 1

    bad = database.get_db()
    s2 = next(bad)
    with pytest.raises(ValueError, match="^handler failed$"):
        bad.throw(ValueError("handler failed"))
    assert s2.closed == 1
    assert [s.closed for s in made] == [1, 1]


def test_seed_all_closes_the_session_it_opened_on_error_but_not_a_callers(monkeypatch):
    from app import seed

    own = _SpySession(raise_on_execute=True)
    monkeypatch.setattr(seed, "SessionLocal", lambda: own)
    monkeypatch.setattr(seed, "init_db", lambda: None)
    with pytest.raises(RuntimeError, match="^db exploded$"):
        seed.seed_all()
    assert own.closed == 1

    # Positive control: a caller-owned session is left open for the caller to manage.
    theirs = _SpySession(raise_on_execute=True)
    with pytest.raises(RuntimeError, match="^db exploded$"):
        seed.seed_all(db=theirs)
    assert theirs.closed == 0


# --------------------------------------------------------------------------- Blender sandboxes


def _cwd_recorder(monkeypatch, module, *, raise_exc=None, returncode=0, write=None):
    seen: list[Path] = []

    def fake_run(cmd, **kw):
        cwd = Path(kw["cwd"])
        seen.append(cwd)
        assert cwd.is_dir()  # the temp dir exists while the child runs
        if write is not None:
            write(cwd, kw)
        if raise_exc is not None:
            raise raise_exc
        return subprocess.CompletedProcess(cmd, returncode, stdout="", stderr="boom")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    return seen


def test_run_bpy_removes_its_temp_dir_on_timeout(monkeypatch, tmp_path):
    seen = _cwd_recorder(
        monkeypatch, commission, raise_exc=subprocess.TimeoutExpired(["blender"], 5)
    )
    res = commission.run_bpy("print(1)", out_glb=tmp_path / "o.glb", timeout_s=5)
    assert res == {
        "status": "timeout",
        "stderr": "wall-clock timeout",
        "duration_ms": 5000,
        "glb_path": None,
        "mesh_stats": {},
    }
    assert len(seen) == 1 and not seen[0].exists()


def test_run_bpy_removes_its_temp_dir_when_blender_cannot_start(monkeypatch, tmp_path):
    seen = _cwd_recorder(monkeypatch, commission, raise_exc=FileNotFoundError("no blender"))
    with pytest.raises(commission.HarnessError):
        commission.run_bpy("print(1)", out_glb=tmp_path / "o.glb")
    assert len(seen) == 1 and not seen[0].exists()


def test_run_bpy_removes_its_temp_dir_on_a_script_error(monkeypatch, tmp_path):
    """Positive control for the two above: the ordinary (non-raising) path cleans up too."""
    seen = _cwd_recorder(monkeypatch, commission, returncode=commission.EXIT_MODEL_ERROR)
    res = commission.run_bpy("raise SystemError", out_glb=tmp_path / "o.glb")
    assert res["status"] == "script_error"
    assert res["glb_path"] is None
    assert len(seen) == 1 and not seen[0].exists()


def test_render_glb_png_removes_its_temp_dir_on_failure_and_success(monkeypatch, tmp_path):
    seen = _cwd_recorder(monkeypatch, agentic, returncode=1)
    with pytest.raises(RuntimeError, match="^render failed: rc=1 boom$"):
        agentic.render_glb_png(tmp_path / "in.glb")
    assert len(seen) == 1 and not seen[0].exists()

    # Positive control: a render that writes its PNG returns exactly those bytes.
    def write_png(cwd, kw):
        Path(kw["env"]["OUT_PNG"]).write_bytes(b"\x89PNG-ok")

    seen = _cwd_recorder(monkeypatch, agentic, returncode=0, write=write_png)
    assert agentic.render_glb_png(tmp_path / "in.glb") == b"\x89PNG-ok"
    assert len(seen) == 1 and not seen[0].exists()


# --------------------------------------------------------------------------- mesh_compress

_COMPRESS_LEAK = (
    "mesh_compress.compress_glb leaves a partial/unreadable dst on disk when the tool fails, "
    "times out or writes a non-GLB"
)


def _compress_src(tmp_path):
    src = tmp_path / "in.glb"
    src.write_bytes(build_glb(_MINIMAL, b"\x00" * 4096))
    return src


def _compress_tool(monkeypatch, *, produce: bytes | None, returncode=0, raise_exc=None):
    def fake_run(cmd, **kw):
        if produce is not None:
            Path(cmd[-1]).write_bytes(produce)
        if raise_exc is not None:
            raise raise_exc
        return subprocess.CompletedProcess(cmd, returncode, "", "draco: boom")

    monkeypatch.setattr(mesh_compress.subprocess, "run", fake_run)


def test_compress_glb_removes_dst_on_the_refusals_it_handles(monkeypatch, tmp_path):
    """Positive control for the xfails below: the two refusals compress_glb does handle leave
    no dst, and a kept result leaves exactly the compressed bytes."""
    src = _compress_src(tmp_path)
    dst = tmp_path / "in.tmpdraco.glb"

    altered = build_glb({**_MINIMAL, "materials": []}, b"\x00" * 16)
    _compress_tool(monkeypatch, produce=altered)
    with pytest.raises(mesh_compress.CompressionChangedTheModel):
        mesh_compress.compress_glb(src, dst, node="n", cli_entry="c")
    assert not dst.exists()

    bigger = build_glb(_MINIMAL, b"\x00" * 8192)
    _compress_tool(monkeypatch, produce=bigger)
    assert mesh_compress.compress_glb(src, dst, node="n", cli_entry="c").kept is False
    assert not dst.exists()

    small = build_glb(_MINIMAL, b"\x00" * 16)
    _compress_tool(monkeypatch, produce=small)
    assert mesh_compress.compress_glb(src, dst, node="n", cli_entry="c").kept is True
    assert dst.read_bytes() == small


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_COMPRESS_LEAK)
@pytest.mark.parametrize(
    ("produce", "returncode", "raise_exc", "error"),
    [
        (b"glTF\x02\x00\x00\x00partial", 1, None, RuntimeError),
        (b"glTF\x02\x00\x00\x00partial", 0, subprocess.TimeoutExpired(["node"], 900), None),
        (json.dumps({"asset": {"version": "2.0"}}).encode(), 0, None, mesh_compress.NotAGlb),
    ],
    ids=["nonzero-exit-partial", "timeout-partial", "json-gltf-under-glb-name"],
)
def test_compress_glb_leaves_no_dst_when_it_raises(
    monkeypatch, tmp_path, produce, returncode, raise_exc, error
):
    src = _compress_src(tmp_path)
    dst = tmp_path / "in.tmpdraco.glb"
    _compress_tool(monkeypatch, produce=produce, returncode=returncode, raise_exc=raise_exc)

    with pytest.raises(error or subprocess.TimeoutExpired):
        mesh_compress.compress_glb(src, dst, node="n", cli_entry="c")

    assert src.read_bytes() == build_glb(_MINIMAL, b"\x00" * 4096)  # the source is untouched
    assert not dst.exists(), f"left behind: {dst.read_bytes()[:40]!r}"


# --------------------------------------------------------------------------- mesh_lod

_LOD_LEAK = (
    "mesh_lod.generate_lod leaves the draco dst on disk when that stage fails or writes a "
    "non-GLB; write_best_lod then raises with the stale companion still in place"
)


def _lod_setup(tmp_path, monkeypatch, **toolchain):
    src = tmp_path / "m.glb"
    src.write_bytes(SRC)
    dst = tmp_path / "m.lod.glb"
    tc = _Toolchain(**toolchain)
    monkeypatch.setattr(subprocess, "run", tc)
    return src, dst, tc


@pytest.mark.parametrize("verb", ["weld", "simplify", "draco"])
def test_generate_lod_removes_its_intermediates_dir_when_a_stage_fails(tmp_path, monkeypatch, verb):
    src, dst, tc = _lod_setup(tmp_path, monkeypatch, fail={verb: (1, True, "", "boom")})
    with pytest.raises(RuntimeError, match=f"^gltf-transform {verb} failed for m.glb"):
        mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")
    tmp = Path(tc.calls[0][0][4]).parent
    assert tmp.name.startswith("bio3d-lod-")
    assert not tmp.exists()

    # Positive control: the same source succeeds and also leaves no intermediates.
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    src2, dst2, tc2 = _lod_setup(ok_dir, monkeypatch)
    assert mesh_lod.generate_lod(src2, dst2, node="n", cli_entry="c").kept is True
    assert dst2.read_bytes() == LOD
    assert not Path(tc2.calls[0][0][4]).parent.exists()


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_LOD_LEAK)
@pytest.mark.parametrize(
    ("final", "fail", "error"),
    [
        (b"glTF\x02\x00\x00\x00partial", {"draco": (1, True, "", "boom")}, RuntimeError),
        (json.dumps({"asset": {"version": "2.0"}}).encode(), {}, mesh_compress.NotAGlb),
    ],
    ids=["draco-nonzero-exit-partial", "draco-wrote-json-gltf"],
)
def test_generate_lod_leaves_no_dst_when_it_raises(tmp_path, monkeypatch, final, fail, error):
    src, dst, _tc = _lod_setup(tmp_path, monkeypatch, final=final, fail=fail)
    with pytest.raises(error):
        mesh_lod.generate_lod(src, dst, node="n", cli_entry="c")
    assert src.read_bytes() == SRC
    assert not dst.exists(), f"left behind: {dst.read_bytes()[:40]!r}"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_LOD_LEAK)
def test_write_best_lod_removes_the_companion_when_the_geometry_tier_raises(tmp_path, monkeypatch):
    """write_best_lod promises `dst` is removed when no tier earns its place. A draco stage that
    writes JSON glTF under the .glb name raises NotAGlb out of it with the file still there —
    the "valid-but-wrong file" scripts/export_public.py warns about, beside the served mesh."""
    src, dst, _tc = _lod_setup(
        tmp_path, monkeypatch, final=json.dumps({"asset": {"version": "2.0"}}).encode()
    )
    with pytest.raises(mesh_compress.NotAGlb):
        mesh_lod.write_best_lod(src, dst, node="n", cli_entry="c")
    assert not dst.exists()


def test_write_best_lod_positive_control_keeps_a_good_geometry_lod(tmp_path, monkeypatch):
    src, dst, _tc = _lod_setup(tmp_path, monkeypatch)
    assert mesh_lod.write_best_lod(src, dst, node="n", cli_entry="c") == "geometry"
    assert dst.read_bytes() == LOD
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.glb", "m.lod.glb"]


# --------------------------------------------------------------------------- mesh_subject

_SUBJECT_LEAK = (
    "mesh_subject._rewrite_without leaves <name>.glb.tmp beside the asset when export or the "
    "verifying reload raises"
)


def _two_box_glb(path: Path) -> bytes:
    import trimesh

    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box(extents=(1, 1, 1)), geom_name="body")
    scene.add_geometry(
        trimesh.creation.box(extents=(1, 1, 1)).apply_translation((3, 0, 0)), geom_name="plinth"
    )
    data = scene.export(file_type="glb")
    path.write_bytes(data)
    return data


def test_rewrite_strips_atomically_and_leaves_no_tmp_on_success(tmp_path):
    """Positive control: a real strip rewrites the file in place and leaves only the asset."""
    import trimesh

    path = tmp_path / "a.glb"
    _two_box_glb(path)
    res = mesh_subject.strip_named_geometry_from_glb(path, ["plinth"], apply=True)
    assert res == {"file": "a.glb", "action": "stripped", "stripped": ["plinth"], "kept": 1}
    assert sorted(trimesh.load(str(path), force="scene").geometry) == ["body"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.glb"]


def test_rewrite_removes_tmp_when_the_verify_sees_the_wrong_geometry(tmp_path, monkeypatch):
    """Positive control: the one failure _rewrite_without handles does clean up its tmp."""
    import trimesh

    path = tmp_path / "a.glb"
    original = _two_box_glb(path)
    real_load = trimesh.load

    def load(p, *a, **kw):
        scene = real_load(p, *a, **kw)
        if str(p).endswith(".glb.tmp"):
            scene.add_geometry(trimesh.creation.box(), geom_name="intruder")
        return scene

    monkeypatch.setattr(mesh_subject.trimesh, "load", load)
    with pytest.raises(RuntimeError, match="kept geometry set changed"):
        mesh_subject.strip_named_geometry_from_glb(path, ["plinth"], apply=True)
    assert path.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.glb"]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_SUBJECT_LEAK)
@pytest.mark.parametrize("where", ["export", "reload"])
def test_rewrite_leaves_no_tmp_when_export_or_reload_raises(tmp_path, monkeypatch, where):
    import errno

    import trimesh

    path = tmp_path / "a.glb"
    original = _two_box_glb(path)

    if where == "export":
        # Disk fills part-way through the write: some bytes land, then the OS refuses.
        def export(self, file_obj=None, file_type=None, **kw):
            Path(file_obj).write_bytes(b"glTF\x02\x00\x00\x00trunc")
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(trimesh.Scene, "export", export)
        expected = OSError
    else:
        real_load = trimesh.load

        def load(p, *a, **kw):
            if str(p).endswith(".glb.tmp"):
                raise ValueError("unreadable GLB")
            return real_load(p, *a, **kw)

        monkeypatch.setattr(mesh_subject.trimesh, "load", load)
        expected = ValueError

    with pytest.raises(expected):
        mesh_subject.strip_named_geometry_from_glb(path, ["plinth"], apply=True)
    assert path.read_bytes() == original  # the atomic swap held: the asset is untouched
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.glb"]
