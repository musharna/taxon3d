"""Optional dependencies and missing tools: what a caller sees when a package, binary or file
is absent.

Every check here makes the dependency absent on purpose (`sys.modules[name] = None` makes
`import name` raise ImportError; a path under tmp_path that was never created stands in for a
missing binary), and sits beside a positive control showing the same call working once the
dependency is there. Subprocess, Blender, Node, boto3, redis and the Anthropic SDK are all
replaced with in-process fakes; nothing here touches the network or a paid API.

The strict xfails are bugs this audit found, left unfixed because this pass may not edit source.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from app import agentic, commission, config, integrity, llm, mesh_compress, og, storage
from app import mesh_convert, volume_convert
from app.database import SessionLocal
from app.main import app
from app.models import Task
from app.routes import vote as vote_routes
from tests.factories import make_outputs


def _absent(monkeypatch, *names: str) -> None:
    """Make `import <name>` raise ImportError for each name, for this test only."""
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)


def _box_glb() -> bytes:
    return trimesh.creation.box().export(file_type="glb")


# --------------------------------------------------------------------------- fake boto3


class _FakeClientError(Exception):
    """Shaped like botocore.exceptions.ClientError: the code lives in .response."""

    def __init__(self, code: str, op: str):
        super().__init__(f"An error occurred ({code}) when calling the {op} operation")
        self.response = {"Error": {"Code": code}}


class _FakeS3:
    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket, Key, Body, ContentType):  # noqa: N803 — boto3's names
        self.objects[(Bucket, Key)] = Body

    def get_object(self, *, Bucket, Key):  # noqa: N803
        if (Bucket, Key) not in self.objects:
            raise _FakeClientError("NoSuchKey", "GetObject")
        body = self.objects[(Bucket, Key)]
        return {"Body": types.SimpleNamespace(read=lambda: body)}

    def head_object(self, *, Bucket, Key):  # noqa: N803
        if (Bucket, Key) not in self.objects:
            raise _FakeClientError("404", "HeadObject")
        return {"ContentLength": len(self.objects[(Bucket, Key)])}


@pytest.fixture
def fake_boto3(monkeypatch):
    """Install a boto3/botocore stand-in; returns the one S3 client every backend gets."""
    s3 = _FakeS3()
    calls: list[str] = []

    def client(name):
        calls.append(name)
        return s3

    boto3 = types.ModuleType("boto3")
    boto3.client = client
    botocore = types.ModuleType("botocore")
    exceptions = types.ModuleType("botocore.exceptions")
    exceptions.ClientError = _FakeClientError
    botocore.exceptions = exceptions
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setitem(sys.modules, "botocore", botocore)
    monkeypatch.setitem(sys.modules, "botocore.exceptions", exceptions)
    s3.client_calls = calls
    return s3


# --------------------------------------------------------------------------- storage: boto3


def test_local_storage_never_imports_boto3(monkeypatch, tmp_path):
    _absent(monkeypatch, "boto3", "botocore", "botocore.exceptions")
    monkeypatch.setattr(config, "STORAGE_BACKEND", "local")
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    storage.get_storage.cache_clear()
    st = storage.get_storage()
    assert type(st) is storage.LocalStorageBackend
    assert st.root == tmp_path
    st.save("a/b.glb", b"glTF-bytes")
    assert st.read("a/b.glb") == b"glTF-bytes"
    assert st.exists("a/b.glb") is True
    assert st.exists("a/missing.glb") is False


def test_s3_storage_without_boto3_names_the_missing_package(monkeypatch):
    """The S3 backend selected while boto3 is absent fails as an ImportError naming boto3,
    not as something that reads like a storage or bucket fault."""
    _absent(monkeypatch, "boto3")
    monkeypatch.setattr(config, "STORAGE_BACKEND", "s3")
    monkeypatch.setattr(config, "S3_BUCKET", "bucket-x")
    storage.get_storage.cache_clear()
    with pytest.raises(ImportError) as exc:
        storage.get_storage()
    assert exc.value.name == "boto3"
    # The failure is not cached: once boto3 is importable the same call works.
    fake = types.ModuleType("boto3")
    fake.client = lambda name: _FakeS3()
    monkeypatch.setitem(sys.modules, "boto3", fake)
    st = storage.get_storage()
    assert type(st) is storage.S3StorageBackend
    assert st.bucket == "bucket-x"


def test_s3_storage_with_boto3_but_no_bucket_names_the_setting(monkeypatch, fake_boto3):
    with pytest.raises(ValueError) as exc:
        storage.S3StorageBackend("")
    assert str(exc.value) == "S3 storage requires BIO3D_S3_BUCKET"
    st = storage.S3StorageBackend("b", prefix="/p/", public_base_url="https://cdn.example/")
    assert (st.bucket, st.prefix, st.public_base_url) == ("b", "p", "https://cdn.example")
    assert fake_boto3.client_calls == ["s3"]


def test_s3_exists_and_size_read_a_missing_key_as_absent(fake_boto3):
    st = storage.S3StorageBackend("b", prefix="p")
    st.save("x.glb", b"12345")
    assert fake_boto3.objects == {("b", "p/x.glb"): b"12345"}
    assert st.exists("x.glb") is True
    assert st.size("x.glb") == 5
    assert st.exists("gone.glb") is False
    assert st.size("gone.glb") is None


# --------------------------------------------------------------------------- /media on S3


@pytest.fixture
def s3_output(monkeypatch, fake_boto3):
    """One committed output and the vote router's storage swapped for an S3 backend."""
    with SessionLocal() as db:
        (o,) = make_outputs(db)
        oid, rel = o.id, o.asset_path
    st = storage.S3StorageBackend("b")
    monkeypatch.setattr(vote_routes, "storage", st)
    return oid, rel, st


def test_s3_media_serves_a_present_blob(s3_output):
    oid, rel, st = s3_output
    st.save(rel, b"glTF\x02\x00\x00\x00payload")
    r = TestClient(app).get(f"/media/o/{oid}.glb")
    assert r.status_code == 200
    assert r.content == b"glTF\x02\x00\x00\x00payload"
    assert r.headers["content-type"] == "model/gltf-binary"


def test_s3_media_lod_route_answers_404_for_a_missing_lod(s3_output):
    """The sibling route already handles an absent object: it asks exists() first."""
    oid, rel, st = s3_output
    st.save(rel, b"glTF-full")
    r = TestClient(app, raise_server_exceptions=False).get(f"/media/o/{oid}.lod.glb")
    assert r.status_code == 404
    assert r.json() == {"detail": "No LOD for this output"}


@pytest.mark.xfail(
    strict=True,
    reason="media_asset on S3 reads the blob without an exists() check, so a missing object "
    "is a 500 (botocore NoSuchKey) where local storage answers 404 'Asset missing'",
)
def test_s3_media_answers_404_for_a_missing_blob(s3_output):
    oid, _rel, _st = s3_output  # the row exists; its blob was never uploaded
    r = TestClient(app, raise_server_exceptions=False).get(f"/media/o/{oid}.glb")
    assert r.status_code == 404
    assert r.json() == {"detail": "Asset missing"}


def test_local_media_answers_404_for_a_missing_blob(monkeypatch, tmp_path):
    """Positive control for the xfail above: the local branch already says 404."""
    with SessionLocal() as db:
        (o,) = make_outputs(db)
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    monkeypatch.setattr(vote_routes, "storage", storage.LocalStorageBackend(tmp_path))
    client = TestClient(app, raise_server_exceptions=False)
    r = client.get(f"/media/o/{o.id}.glb")
    assert r.status_code == 404
    assert r.json() == {"detail": "Asset missing"}
    (tmp_path / o.asset_path).parent.mkdir(parents=True)
    (tmp_path / o.asset_path).write_bytes(b"glTF-local")
    r = client.get(f"/media/o/{o.id}.glb")
    assert r.status_code == 200
    assert r.content == b"glTF-local"


# --------------------------------------------------------------------------- rate limit: redis


@pytest.fixture
def fresh_limiter():
    integrity._limiter.cache_clear()
    yield
    integrity._limiter.cache_clear()


def test_in_memory_limiter_never_imports_redis(monkeypatch, fresh_limiter):
    _absent(monkeypatch, "redis")
    monkeypatch.setattr(config, "REDIS_URL", "")
    monkeypatch.setattr(config, "VOTE_RATE_LIMIT", 2)
    assert type(integrity._limiter()) is integrity.InMemoryRateLimiter
    assert [integrity.check_rate_limit("sid-a") for _ in range(3)] == [True, True, False]


def test_redis_url_without_redis_raises_rather_than_falling_back(monkeypatch, fresh_limiter):
    """A configured BIO3D_REDIS_URL with redis absent must not quietly become a per-process
    limiter (that would multiply the vote budget by the worker count). It raises, naming the
    package, and keeps raising: the failure is not cached as a working limiter."""
    _absent(monkeypatch, "redis")
    monkeypatch.setattr(config, "REDIS_URL", "redis://cache:6379/0")
    for _ in range(2):
        with pytest.raises(ImportError) as exc:
            integrity.check_rate_limit("sid-b")
        assert exc.value.name == "redis"

    # Positive control: the same config with redis importable counts in redis.
    seen: list[tuple] = []

    class _Redis:
        @classmethod
        def from_url(cls, url):
            seen.append(("from_url", url))
            return cls()

        def __init__(self):
            self.n = 0

        def incr(self, key):
            self.n += 1
            seen.append(("incr", key))
            return self.n

        def expire(self, key, window):
            seen.append(("expire", key, window))

    fake = types.ModuleType("redis")
    fake.Redis = _Redis
    monkeypatch.setitem(sys.modules, "redis", fake)
    monkeypatch.setattr(config, "VOTE_RATE_LIMIT", 1)
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", 60)
    monkeypatch.setattr(integrity.time, "time", lambda: 6000.0)
    assert integrity.check_rate_limit("sid-b") is True
    assert integrity.check_rate_limit("sid-b") is False
    assert seen == [
        ("from_url", "redis://cache:6379/0"),
        ("incr", "bio3d:rl:sid-b:100"),
        ("expire", "bio3d:rl:sid-b:100", 60),
        ("incr", "bio3d:rl:sid-b:100"),
    ]


# --------------------------------------------------------------------------- anthropic SDK


def test_missing_key_is_reported_before_the_sdk_is_imported(monkeypatch):
    _absent(monkeypatch, "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    with pytest.raises(RuntimeError) as exc:
        llm.anthropic_client()
    assert str(exc.value).startswith("ANTHROPIC_API_KEY is not set.")


def test_key_set_but_sdk_absent_names_the_package(monkeypatch):
    _absent(monkeypatch, "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    with pytest.raises(ImportError) as exc:
        llm.anthropic_client()
    assert exc.value.name == "anthropic"

    built: list[dict] = []
    fake = types.ModuleType("anthropic")
    fake.Anthropic = lambda **kw: built.append(kw) or "client"
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  sk-test-not-real \n")
    assert llm.anthropic_client() == "client"
    assert built == [{"api_key": "sk-test-not-real", "timeout": 90.0, "max_retries": 3}]


# --------------------------------------------------------------------------- volume conversion


def _nifti(path: Path, arr: np.ndarray) -> str:
    import nibabel as nib

    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(path))
    return str(path)


def test_volume_without_nibabel_is_an_import_error_not_a_convert_error(monkeypatch, tmp_path):
    """ingest_volumetric counts a VolumeConvertError as a *skipped* volume, so a missing package
    must not be dressed up as one: every volume would be "skipped" and the run would look fine."""
    src = _nifti(tmp_path / "v.nii", np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(volume_convert.VolumeConvertError) as bad:
        volume_convert._load_volume(src)  # positive control: nibabel present, 2-D refused
    assert str(bad.value) == f"{src}: expected a 3-D NIfTI volume, got shape (2, 2)"

    _absent(monkeypatch, "nibabel")
    with pytest.raises(ImportError) as exc:
        volume_convert._load_volume(src)
    assert not isinstance(exc.value, volume_convert.VolumeConvertError)
    assert exc.value.name == "nibabel"


@pytest.mark.parametrize("as_dir", [False, True], ids=["stack", "slice-dir"])
def test_tiff_without_tifffile_is_an_import_error(monkeypatch, tmp_path, as_dir):
    import tifffile

    if as_dir:
        src = tmp_path / "slices"
        src.mkdir()
        for i in range(2):
            tifffile.imwrite(str(src / f"s{i}.tif"), np.full((3, 4), i, dtype=np.uint8))
        want_shape = (2, 3, 4)
    else:
        src = tmp_path / "v.tif"
        tifffile.imwrite(str(src), np.ones((2, 3, 4), dtype=np.uint8))
        want_shape = (2, 3, 4)
    vol, spacing = volume_convert._load_volume(str(src))  # positive control
    assert (vol.shape, vol.dtype, spacing) == (want_shape, np.float32, (1.0, 1.0, 1.0))

    _absent(monkeypatch, "tifffile")
    with pytest.raises(ImportError) as exc:
        volume_convert._load_volume(str(src))
    assert exc.value.name == "tifffile"


def test_volume_to_glb_without_skimage_fails_before_reading(monkeypatch, tmp_path):
    _absent(monkeypatch, "skimage")
    missing = str(tmp_path / "never-created.nii")
    with pytest.raises(ImportError) as exc:
        volume_convert.volume_to_glb(missing)
    assert exc.value.name == "skimage"


def _task_title() -> str:
    with SessionLocal() as db:
        (o,) = make_outputs(db)
        return db.get(Task, o.task_id).title


def test_ingest_volumetric_counts_a_missing_package_as_an_error_not_a_skip():
    from scripts.source_volumetric import ingest_volumetric
    from app.sourcing import VOLUMETRIC_DATASETS

    title = _task_title()
    dataset = sorted(VOLUMETRIC_DATASETS)[0]

    def no_nibabel(path):
        raise ModuleNotFoundError("No module named 'nibabel'", name="nibabel")

    def flat(path):
        raise volume_convert.VolumeConvertError(f"{path}: flat/empty volume, no surface")

    with SessionLocal() as db:
        got = ingest_volumetric(
            db, ["/v/a.nii"], dataset=dataset, to_glb=no_nibabel, task_title=title
        )
        assert got == {"hosted": 0, "skipped": 0, "errors": 1, "by_depiction": {}}
        got = ingest_volumetric(db, ["/v/a.nii"], dataset=dataset, to_glb=flat, task_title=title)
        assert got == {"hosted": 0, "skipped": 1, "errors": 0, "by_depiction": {}}


# --------------------------------------------------------------------------- mesh decimation


def test_decimation_without_fast_simplification_is_an_import_error(monkeypatch, tmp_path):
    """ingest_scans files a MeshConvertError under `skipped_pointcloud`; a missing decimation
    backend must surface as itself, and a mesh already under budget must not need it."""
    src = tmp_path / "sphere.ply"
    trimesh.creation.icosphere(subdivisions=2).export(str(src))  # 320 faces
    _absent(monkeypatch, "fast_simplification")

    glb = mesh_convert.to_glb(str(src), max_faces=320)  # positive control: no decimation needed
    assert glb[:4] == b"glTF"
    assert (
        len(trimesh.load(trimesh.util.wrap_as_stream(glb), file_type="glb", force="mesh").faces)
        == 320
    )

    with pytest.raises(ImportError) as exc:
        mesh_convert.to_glb(str(src), max_faces=100)
    assert not isinstance(exc.value, mesh_convert.MeshConvertError)
    assert "fast_simplification" in str(exc.value)


def test_ingest_scans_counts_a_missing_package_as_an_error_not_a_pointcloud():
    from scripts.source_scans import ingest_scans
    from app.sourcing import SCAN_DATASETS

    title = _task_title()
    dataset = sorted(SCAN_DATASETS)[0]

    def no_backend(path):
        raise ModuleNotFoundError("No module named 'fast_simplification'")

    def cloud(path):
        raise mesh_convert.MeshConvertError(f"{path}: point-cloud / no faces, not renderable")

    with SessionLocal() as db:
        got = ingest_scans(db, ["/m/a.ply"], dataset=dataset, to_glb=no_backend, task_title=title)
        assert got == {"hosted": 0, "skipped_pointcloud": 0, "errors": 1, "by_depiction": {}}
        got = ingest_scans(db, ["/m/a.ply"], dataset=dataset, to_glb=cloud, task_title=title)
        assert got == {"hosted": 0, "skipped_pointcloud": 1, "errors": 0, "by_depiction": {}}


# --------------------------------------------------------------------------- Node toolchain


class _Run:
    """Recording stand-in for subprocess.run."""

    def __init__(self, *, stdout="", stderr="boom", returncode=0, raises=None, writes=None):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode
        self.raises, self.writes = raises, writes
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        if self.raises is not None:
            raise self.raises
        if self.writes is not None:
            self.writes(cmd, kw)
        return subprocess.CompletedProcess(cmd, self.returncode, self.stdout, self.stderr)


def test_require_node_names_a_missing_node_and_the_setting(monkeypatch):
    run = _Run(raises=FileNotFoundError(2, "No such file or directory", "/opt/node"))
    monkeypatch.setattr(mesh_compress.subprocess, "run", run)
    with pytest.raises(mesh_compress.ToolchainUnavailable) as exc:
        mesh_compress.require_node("/opt/node")
    assert str(exc.value).startswith("no usable Node at '/opt/node'.")
    assert "BIO3D_NODE_BIN" in str(exc.value)
    assert run.calls == [["/opt/node", "--version"]]

    monkeypatch.setattr(mesh_compress.subprocess, "run", _Run(stdout="v18.19.0\n"))
    with pytest.raises(mesh_compress.ToolchainUnavailable) as old:
        mesh_compress.require_node("/opt/node")
    assert str(old.value).startswith("Node 18 at '/opt/node' is too old")

    monkeypatch.setattr(mesh_compress.subprocess, "run", _Run(stdout="v22.3.0\n"))
    assert mesh_compress.require_node("/opt/node") == 22


def test_toolchain_ready_without_the_cli_never_runs_node(monkeypatch, tmp_path):
    run = _Run(stdout="v22.0.0")
    monkeypatch.setattr(mesh_compress.subprocess, "run", run)
    monkeypatch.setenv("BIO3D_NODE_BIN", "/opt/node22")
    monkeypatch.delenv("BIO3D_GLTF_TRANSFORM_CLI", raising=False)
    assert mesh_compress.toolchain_ready() is False
    monkeypatch.setenv("BIO3D_GLTF_TRANSFORM_CLI", str(tmp_path / "missing-cli.js"))
    assert mesh_compress.toolchain_ready() is False
    assert run.calls == []

    cli = tmp_path / "cli.js"
    cli.write_text("// gltf-transform")
    monkeypatch.setenv("BIO3D_GLTF_TRANSFORM_CLI", str(cli))
    assert mesh_compress.toolchain_ready() is True
    assert run.calls == [["/opt/node22", "--version"]]
    monkeypatch.setattr(mesh_compress.subprocess, "run", _Run(raises=OSError("gone")))
    assert mesh_compress.toolchain_ready() is False


# --------------------------------------------------------------------------- Blender


def test_render_glb_png_returns_the_rendered_png_and_names_a_failed_render(monkeypatch):
    def write_png(cmd, kw):
        Path(kw["env"]["OUT_PNG"]).write_bytes(b"\x89PNG-fake")

    run = _Run(writes=write_png)
    monkeypatch.setattr(agentic.subprocess, "run", run)
    assert agentic.render_glb_png("/x/in.glb", blender_bin="/opt/blender") == b"\x89PNG-fake"
    assert run.calls[0][:3] == ["/opt/blender", "--background", "--python"]

    monkeypatch.setattr(agentic.subprocess, "run", _Run(returncode=1))
    with pytest.raises(RuntimeError) as exc:
        agentic.render_glb_png("/x/in.glb", blender_bin="/opt/blender")
    assert str(exc.value) == "render failed: rc=1 boom"


@pytest.mark.xfail(
    strict=True,
    reason="render_glb_png promises RuntimeError on any failure, but a missing Blender binary "
    "escapes as FileNotFoundError and a hung one as subprocess.TimeoutExpired",
)
@pytest.mark.parametrize("failure", ["missing", "timeout"])
def test_render_glb_png_raises_runtime_error_when_blender_cannot_run(
    monkeypatch, tmp_path, failure
):
    if failure == "timeout":
        hang = _Run(raises=subprocess.TimeoutExpired(["/opt/blender"], 120))
        monkeypatch.setattr(agentic.subprocess, "run", hang)
        blender = "/opt/blender"
    else:
        blender = str(tmp_path / "no-blender-here")  # really absent: nothing is spawned
    with pytest.raises(RuntimeError):
        agentic.render_glb_png(str(tmp_path / "in.glb"), blender_bin=blender)


def _not_executable(tmp_path: Path) -> str:
    p = tmp_path / "blender"
    p.write_text("#!/bin/sh\nexit 0\n")
    p.chmod(0o644)
    return str(p)


def test_run_bpy_reports_an_unexecutable_blender_as_a_harness_error(tmp_path):
    """Positive control for the preflight xfail below: run_bpy maps every OSError to
    HarnessError, so the same file is reported as OUR sandbox, not the model."""
    blender = _not_executable(tmp_path)
    with pytest.raises(commission.HarnessError) as exc:
        commission.run_bpy("print(1)", out_glb=tmp_path / "o.glb", blender_bin=blender)
    assert str(exc.value).startswith(f"cannot execute [{blender!r}]")

    missing = str(tmp_path / "absent")
    with pytest.raises(commission.HarnessError) as pre:
        commission.preflight_sandbox(blender_bin=missing)
    assert str(pre.value).startswith(
        f"sandbox preflight: cannot execute [{missing!r}, '--version']"
    )


@pytest.mark.xfail(
    strict=True,
    reason="preflight_sandbox catches only FileNotFoundError, so a Blender path that exists but "
    "is not executable escapes as a bare PermissionError instead of HarnessError",
)
def test_preflight_reports_an_unexecutable_blender_as_a_harness_error(tmp_path):
    blender = _not_executable(tmp_path)
    with pytest.raises(commission.HarnessError):
        commission.preflight_sandbox(blender_bin=blender)


def test_helios_textured_glb_names_the_missing_blender_then_texture(monkeypatch, tmp_path):
    from scripts import helios_glb

    run = _Run(stdout=b"", stderr=b"blender: no such addon")  # bytes: no text=True there
    monkeypatch.setattr(helios_glb.subprocess, "run", run)
    tex = tmp_path / "leaf.png"
    blender = tmp_path / "blender"
    with pytest.raises(helios_glb.BlenderUnavailable) as exc:
        helios_glb.to_textured_glb("p.obj", blender_bin=str(blender), leaf_tex=str(tex))
    assert str(exc.value) == f"Blender binary not found: {blender} (set BLENDER_BIN)"

    blender.write_text("")
    with pytest.raises(helios_glb.BlenderUnavailable) as exc:
        helios_glb.to_textured_glb("p.obj", blender_bin=str(blender), leaf_tex=str(tex))
    assert str(exc.value) == f"leaf texture not found: {tex} (set HELIOS_LEAF_TEXTURE)"
    assert run.calls == []

    tex.write_bytes(b"png")  # both present: Blender is invoked; it writing nothing is named
    with pytest.raises(RuntimeError) as exc:
        helios_glb.to_textured_glb("p.obj", blender_bin=str(blender), leaf_tex=str(tex))
    assert str(exc.value) == "Blender produced no GLB (exit 0): blender: no such addon"
    assert len(run.calls) == 1 and run.calls[0][:3] == [str(blender), "-b", "-P"]


# --------------------------------------------------------------------------- ghostcite


def test_ghostcite_missing_raises_instead_of_marking_every_citation_unverified(monkeypatch):
    from scripts import build_trait_rubrics as btr

    monkeypatch.setattr(
        btr._subprocess, "run", _Run(raises=FileNotFoundError(2, "No such file", "ghostcite"))
    )
    with pytest.raises(RuntimeError) as exc:
        btr._ghostcite_verify("10.1000/xyz")
    assert str(exc.value).startswith("ghostcite is not installed")

    clean = '{"summary": {"with_doi": 1}, "findings": []}'
    run = _Run(stdout=clean)
    monkeypatch.setattr(btr._subprocess, "run", run)
    assert btr._ghostcite_verify("10.1000/xyz") == {"verified": True, "retracted": False}
    assert run.calls == [["ghostcite", "--format", "doi", "--json", "-"]]


# --------------------------------------------------------------------------- OG card fonts


@pytest.fixture
def no_font_cache(monkeypatch):
    monkeypatch.setattr(og, "_FONTS", {})


def test_og_font_loads_dejavu_at_the_requested_size(monkeypatch, no_font_cache):
    opened: list[tuple[str, int]] = []
    monkeypatch.setattr(
        og.glob, "glob", lambda pat, recursive=False: ["/f/" + pat.rsplit("/", 1)[-1]]
    )
    monkeypatch.setattr(og.ImageFont, "truetype", lambda p, s: opened.append((p, s)) or (p, s))
    assert og.font(True, 30) == ("/f/DejaVuSans-Bold.ttf", 30)
    assert og.font(False, 64) == ("/f/DejaVuSans.ttf", 64)
    assert og.font(True, 30) == ("/f/DejaVuSans-Bold.ttf", 30)  # cached
    assert opened == [("/f/DejaVuSans-Bold.ttf", 30), ("/f/DejaVuSans.ttf", 64)]


@pytest.mark.xfail(
    strict=True,
    reason="with no DejaVu font found, og.font falls back to ImageFont.load_default() with no "
    "size, so every card heading renders at Pillow's 10px default whatever size was asked",
)
def test_og_font_fallback_keeps_the_requested_size(monkeypatch, no_font_cache):
    monkeypatch.setattr(og.glob, "glob", lambda pat, recursive=False: [])
    assert og.font(True, 30).size == 30
    assert og.font(False, 64).size == 64
