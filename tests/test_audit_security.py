"""Security audit, 2026-12-15: subprocess and env construction, secrets in messages and logs,
URL handling, deserialisation, and what the asset routes serve.

Test-only: no source module changes. Every real bug found is a strict xfail that reproduces it;
each test also carries a positive control, so a "fix" that refuses everything cannot pass.
Blender, Node, the OpenRouter API, the recon scorer and every URL fetch are mocked.
"""

from __future__ import annotations

import base64
import datetime as dt
import io
import json
import os
import struct
import subprocess
import sys
import uuid
from pathlib import Path

import httpx
import numpy as np
import pytest

from app import agentic, commission, config, ingest, mesh_compress, recon_client, recon_service
from app import points_convert
from app.assets_gen import build_asset
from app.dbguard import redact_url
from app.models import Metric
from tests import _service_db as sdb

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

SECRET = "hunter2-Zq7"


# --- helpers ---------------------------------------------------------------------------------


def _glb_bytes(tmp_path: Path) -> bytes:
    p = tmp_path / "src.glb"
    build_asset("flower", 1, p)
    return p.read_bytes()


def _png_1x1() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1, 1), (10, 200, 30)).save(buf, format="PNG")
    return buf.getvalue()


def _textured_glb(images: list[dict] | None) -> bytes:
    """A one-triangle GLB with UVs; `images` (if any) become the base-colour texture."""
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32).tobytes()
    uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32).tobytes()
    idx = np.array([0, 1, 2], dtype=np.uint16).tobytes() + b"\0\0"
    buf = verts + uv + idx
    doc: dict = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "scene": 0,
        "nodes": [{"mesh": 0}],
        "meshes": [
            {
                "primitives": [
                    {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}
                ]
            }
        ],
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 24},
            {"buffer": 0, "byteOffset": 60, "byteLength": 6},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [1, 1, 0],
            },
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "materials": [{}],
    }
    if images:
        doc["images"] = images
        doc["textures"] = [{"source": 0}]
        doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    j = json.dumps(doc).encode()
    j += b" " * (-len(j) % 4)
    b = buf + b"\0" * (-len(buf) % 4)
    body = struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(b), b"BIN\0") + b
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _gltf_with_buffer_uri(uri: str, payload: bytes) -> bytes:
    """A one-triangle .gltf whose only buffer is loaded from `uri`."""
    return json.dumps(
        {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "scene": 0,
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "buffers": [{"uri": uri, "byteLength": len(payload)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 6},
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "min": [0, 0, 0],
                    "max": [1, 1, 0],
                },
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
            ],
        }
    ).encode()


def _triangle_buffer() -> bytes:
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32).tobytes()
    return verts + np.array([0, 1, 2], dtype=np.uint16).tobytes() + b"\0\0"


class _Recorder:
    """Stand-in for subprocess.run: records argv + kwargs and runs `effect` on each call."""

    def __init__(self, returncode: int = 0, stderr: str = "", effect=None):
        self.calls: list[tuple[list[str], dict]] = []
        self.returncode, self.stderr, self.effect = returncode, stderr, effect

    def __call__(self, cmd, **kw):
        self.calls.append((list(cmd), dict(kw)))
        if self.effect is not None:
            self.effect(cmd, kw)
        return subprocess.CompletedProcess(cmd, self.returncode, stdout="", stderr=self.stderr)


# --- untrusted bpy subprocess: argv, cwd and environment -------------------------------------


def test_sandbox_env_strips_named_secrets_and_keeps_runtime_vars():
    base = {
        "PATH": "/usr/bin",
        "HOME": "/home/op",
        "LANG": "C.UTF-8",
        "OPENROUTER_API_KEY": "sk-or-1",
        "AWS_SECRET_ACCESS_KEY": "aws-2",
        "BIO3D_ADMIN_TOKEN": "adm-3",
        "BIO3D_CAPTCHA_SECRET": "cap-4",
        "PGPASSWORD": "pg-5",
        "hf_token": "lower-6",
        "BIO3D_DATABASE_URL": "postgresql://u:pw@db/arena",
    }
    env = commission._sandbox_env("/out/x.glb", base_env=base)
    assert env == {
        "PATH": "/usr/bin",
        "HOME": "/home/op",
        "LANG": "C.UTF-8",
        "OUT_GLB": "/out/x.glb",
    }


def test_run_bpy_passes_argv_as_a_list_in_a_private_cwd_without_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-" + SECRET)
    monkeypatch.setenv("BIO3D_DATABASE_URL", f"sqlite:////tmp/{SECRET}.db")
    seen: dict = {}

    def effect(cmd, kw):
        seen["gen"] = Path(kw["env"]["GEN_SCRIPT"]).read_text()
        seen["cwd_listing"] = sorted(p.name for p in Path(kw["cwd"]).iterdir())

    rec = _Recorder(returncode=commission.EXIT_MODEL_ERROR, stderr="boom", effect=effect)
    monkeypatch.setattr(commission.subprocess, "run", rec)
    script = "import os; os.system('rm -rf ~'); # ; $(whoami) `id`"
    out_glb = tmp_path / "o u t;$(id).glb"

    res = commission.run_bpy(script, out_glb=out_glb, blender_bin="/opt/blender")

    assert res["status"] == "script_error"
    assert res["stderr"] == "boom"
    assert len(rec.calls) == 1
    cmd, kw = rec.calls[0]
    cwd = kw["cwd"]
    assert cmd == ["/opt/blender", "--background", "--python", str(Path(cwd) / "runner.py")]
    assert "shell" not in kw
    assert kw["env"]["GEN_SCRIPT"] == str(Path(cwd) / "gen.py")
    assert kw["env"]["OUT_GLB"] == str(out_glb)
    assert seen == {"gen": script, "cwd_listing": ["gen.py", "runner.py"]}
    leaked = {k: v for k, v in kw["env"].items() if SECRET in v}
    assert leaked == {}
    assert kw["env"]["PATH"] == os.environ["PATH"]  # positive: Blender still finds its runtime
    assert not Path(cwd).exists()  # the script's temp dir is gone afterwards


def test_run_bpy_does_not_hand_credential_urls_to_the_model_script(monkeypatch, tmp_path):
    monkeypatch.setenv("BIO3D_REDIS_URL", f"redis://:{SECRET}@cache.internal:6379/0")
    monkeypatch.setenv(
        "BIO3D_PUBLIC_DATABASE_URL", f"postgresql://arena:{SECRET}@db.internal/arena"
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-" + SECRET)
    rec = _Recorder(returncode=commission.EXIT_MODEL_ERROR)
    monkeypatch.setattr(commission.subprocess, "run", rec)

    commission.run_bpy("pass", out_glb=tmp_path / "o.glb", blender_bin="blender")

    env = rec.calls[0][1]["env"]
    # positive control: the name-matched key is already stripped, PATH is kept
    assert "OPENROUTER_API_KEY" not in env
    assert env["PATH"] == os.environ["PATH"]
    leaked = sorted(k for k, v in env.items() if SECRET in v)
    assert leaked == []


def test_agentic_render_passes_paths_by_env_not_argv_and_strips_keys(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-" + SECRET)

    def effect(cmd, kw):
        Path(kw["env"]["OUT_PNG"]).write_bytes(b"\x89PNG-fake")

    rec = _Recorder(effect=effect)
    monkeypatch.setattr(agentic.subprocess, "run", rec)
    glb = tmp_path / "a b;$(id).glb"

    png = agentic.render_glb_png(glb, blender_bin="/opt/blender", timeout_s=7)

    assert png == b"\x89PNG-fake"
    cmd, kw = rec.calls[0]
    assert cmd == ["/opt/blender", "--background", "--python", str(Path(kw["cwd"]) / "render.py")]
    assert "shell" not in kw
    assert kw["timeout"] == 7
    assert kw["env"]["IN_GLB"] == str(glb)
    assert "OPENROUTER_API_KEY" not in kw["env"]
    assert kw["env"]["PATH"] == os.environ["PATH"]


def test_mesh_compress_runs_node_with_a_list_argv(monkeypatch, tmp_path):
    src = tmp_path / "x; rm -rf $HOME.glb"
    src.write_bytes(_glb_bytes(tmp_path))
    dst = tmp_path / "out `id`.glb"

    def effect(cmd, kw):
        Path(cmd[4]).write_bytes(Path(cmd[3]).read_bytes())  # "compress" to the same size

    rec = _Recorder(effect=effect)
    monkeypatch.setattr(mesh_compress.subprocess, "run", rec)

    res = mesh_compress.compress_glb(src, dst, node="/usr/bin/node", cli_entry="/opt/cli.js")

    assert rec.calls == [
        (
            ["/usr/bin/node", "/opt/cli.js", "draco", str(src), str(dst)],
            {"capture_output": True, "text": True, "timeout": 900, "check": False},
        )
    ]
    # positive control: the result is the size policy's (ratio 1.0 < 1.05), and dst is removed
    assert (res.kept, res.source_bytes, res.output_bytes) == (
        False,
        src.stat().st_size,
        src.stat().st_size,
    )
    assert not dst.exists()


# --- API keys: header only, never in URLs, bodies or raised messages -------------------------


@pytest.mark.parametrize("which", ["openrouter_complete", "vision_complete"])
def test_openrouter_key_travels_in_the_header_only_and_not_in_errors(which):
    key = "sk-or-v1-" + SECRET
    calls: list[dict] = []
    sleeps: list[float] = []

    def post(url, *, headers, json, timeout):
        calls.append({"url": url, "headers": dict(headers), "json": json, "timeout": timeout})
        req = httpx.Request("POST", url, headers=headers, json=json)
        return httpx.Response(401, request=req, json={"error": "bad key"})

    with pytest.raises(httpx.HTTPStatusError) as ei:
        if which == "openrouter_complete":
            commission.openrouter_complete(
                post, "m/x", "prompt", api_key=key, sleep_fn=sleeps.append
            )
        else:
            agentic.vision_complete(
                post, "m/x", "prompt", b"\x89PNG", api_key=key, sleep_fn=sleeps.append
            )

    assert sleeps == [1, 2]
    assert len(calls) == 3
    for c in calls:
        assert c["url"] == "https://openrouter.ai/api/v1/chat/completions"
        assert c["headers"] == {"Authorization": f"Bearer {key}"}
        assert SECRET not in json.dumps(c["json"])
        assert c["timeout"] == 180
    # positive control: the error still says what went wrong
    assert "401" in str(ei.value)
    assert SECRET not in str(ei.value)
    assert SECRET not in repr(ei.value)


# --- the recon scorer's URL in error text, and where that text is stored ---------------------

CRED_SCORER = f"https://scorer:{SECRET}@scorer.internal:8800"


def _refuse(url, **kw):
    raise httpx.ConnectError("[Errno 111] Connection refused", request=httpx.Request("POST", url))


def _server_error(url, **kw):
    return httpx.Response(500, request=httpx.Request("POST", url))


def test_scorer_error_names_the_service_for_a_plain_url(monkeypatch):
    monkeypatch.setattr(recon_client.httpx, "post", _refuse)
    with pytest.raises(recon_client.ScorerError) as ei:
        recon_client.score_output(b"glb", "zea_mays", base_url="http://127.0.0.1:8800")
    assert str(ei.value) == (
        "recon scorer at http://127.0.0.1:8800: [Errno 111] Connection refused"
    )


@pytest.mark.parametrize("fn", ["score_output", "score_structure"])
def test_scorer_error_does_not_print_the_url_password(monkeypatch, fn):
    monkeypatch.setattr(
        recon_client.httpx, "post", _refuse if fn == "score_output" else _server_error
    )
    with pytest.raises(recon_client.ScorerError) as ei:
        if fn == "score_output":
            recon_client.score_output(b"glb", "zea_mays", base_url=CRED_SCORER)
        else:
            recon_client.score_structure({"species": "zea_mays"}, base_url=CRED_SCORER)
    msg = str(ei.value)
    assert "scorer.internal:8800" in msg  # positive: still names the host
    assert SECRET not in msg


def test_metric_detail_does_not_store_the_scorer_password(monkeypatch):
    from scripts.export_public import EXPORT_MODELS

    assert Metric in EXPORT_MODELS  # the column below is published

    class _Store:
        def read(self, rel):
            return b"glb-bytes"

    monkeypatch.setattr(recon_service, "get_storage", lambda: _Store())
    monkeypatch.setattr(recon_client.httpx, "post", _refuse)
    db = sdb.new_db()
    try:
        c = sdb.cat(db, f"sec-{uuid.uuid4().hex[:8]}")
        o = sdb.out(db, sdb.task(db, c), sdb.gen(db, f"g-{uuid.uuid4().hex[:8]}"))

        def scorer(glb, slug):
            return recon_client.score_output(glb, str(slug), base_url=CRED_SCORER)

        m = recon_service.score_and_store(db, o, scorer=scorer)
        # positive control: the failure is recorded, with the host and the cause
        assert m.status == "error"
        assert "scorer.internal:8800" in m.detail
        assert "Connection refused" in m.detail
        assert SECRET not in m.detail
    finally:
        sdb.close_db(db)


@pytest.mark.parametrize("fn", ["score_output", "score_structure"])
def test_a_credentialed_scorer_url_is_sent_as_basic_auth_not_in_the_url(monkeypatch, fn):
    import base64

    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"ok": 1})

    def post(url, **kw):
        with httpx.Client(transport=httpx.MockTransport(handler)) as c:
            return c.post(url, **kw)

    monkeypatch.setattr(recon_client.httpx, "post", post)
    if fn == "score_output":
        got = recon_client.score_output(b"glb", "zea_mays", base_url=CRED_SCORER)
    else:
        got = recon_client.score_structure({"species": "zea_mays"}, base_url=CRED_SCORER)
    # positive control: the call still reaches the host, authenticated, and returns the card
    assert got == {"ok": 1}
    assert seen[0].url.host == "scorer.internal"
    assert seen[0].url.port == 8800
    token = base64.b64encode(f"scorer:{SECRET}".encode()).decode()
    assert seen[0].headers["Authorization"] == f"Basic {token}"
    # the request URL (printed by httpx in its errors) carries no credential
    assert SECRET not in str(seen[0].url)


# --- database URL printed by verify_input_subjects --------------------------------------------

PROD_URL = f"postgresql+psycopg://arena:{SECRET}@db.internal:5432/arena"


def _run_verify(monkeypatch, argv: list[str]) -> int:
    import scripts.verify_input_subjects as vis

    monkeypatch.setattr(config, "DATABASE_URL", PROD_URL)
    monkeypatch.setattr(sys, "argv", ["verify_input_subjects.py", *argv])
    monkeypatch.setattr(vis.species_id, "available", lambda: False)
    try:
        return vis.main()
    except SystemExit as e:  # argparse refusing an argument
        return int(e.code)


def test_verify_input_subjects_refusal_redacts_the_db_password(monkeypatch, capsys):
    rc = _run_verify(monkeypatch, ["--apply"])
    err = capsys.readouterr().err
    assert rc == 2  # positive control: the non-test DB is refused
    assert "db.internal:5432/arena" in err
    assert redact_url(PROD_URL) == "postgresql+psycopg://arena:***@db.internal:5432/arena"
    assert SECRET not in err


def test_verify_input_subjects_documented_override_is_accepted(monkeypatch, capsys):
    assert _run_verify(monkeypatch, ["--apply"]) == 2  # positive control: refused without it
    assert "--i-mean-it" in capsys.readouterr().err
    # with the override the guard is passed and the run reaches the classifier check
    assert _run_verify(monkeypatch, ["--apply", "--i-mean-it"]) == 1


# --- uploaded glTF that points outside itself ------------------------------------------------


def test_gltf_upload_with_an_external_buffer_is_refused_without_reading_it(tmp_path):
    payload = _triangle_buffer()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(payload)
    ok = ingest.validate_asset(
        _gltf_with_buffer_uri(
            "data:application/octet-stream;base64," + base64.b64encode(payload).decode(), payload
        ),
        "gltf",
    )
    assert ok == {"kind": "mesh", "vertices": 3, "meshes": 1}  # positive: embedded is fine
    for uri in (str(outside), outside.as_uri(), "../../" + outside.name):
        with pytest.raises(ingest.IngestError) as ei:
            ingest.validate_asset(_gltf_with_buffer_uri(uri, payload), "gltf")
        assert str(ei.value).startswith("Could not parse gltf asset: ")


@pytest.mark.xfail(
    strict=True,
    reason="ingest.validate_asset accepts a GLB whose texture image has an external URI, so a "
    "public /api/submit upload makes moderator and voter browsers fetch an arbitrary URL",
)
@pytest.mark.parametrize(
    "uri",
    ["https://tracker.example/p.png", "file:///etc/passwd", "../../api/next"],
    ids=["https", "file", "relative"],
)
def test_glb_with_an_external_image_uri_is_refused(uri):
    # positive controls: an untextured GLB and one with an embedded (data:) image are accepted
    assert ingest.validate_asset(_textured_glb(None), "glb") == {
        "kind": "mesh",
        "vertices": 3,
        "meshes": 1,
    }
    embedded = "data:image/png;base64," + base64.b64encode(_png_1x1()).decode()
    assert ingest.validate_asset(_textured_glb([{"uri": embedded}]), "glb")["vertices"] == 3
    with pytest.raises(ingest.IngestError):
        ingest.validate_asset(_textured_glb([{"uri": uri}]), "glb")


# --- withheld outputs and the /assets static mount -------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="with the local storage backend /assets/<asset_path> is a StaticFiles mount that "
    "never checks hidden_at, so a withheld output's bytes stay public at the URL /models shows",
)
def test_hidden_output_is_not_served_from_the_assets_mount(tmp_path):
    from fastapi.testclient import TestClient

    from app.database import SessionLocal
    from app.main import app
    from app.models import Category, ModelOutput, Task
    from app.storage import get_storage

    assert not get_storage().remote  # the suite runs the local backend
    tag = uuid.uuid4().hex[:10]
    with SessionLocal() as db:
        c = Category(slug=f"sec-{tag}", name="Sec")
        db.add(c)
        db.flush()
        t = Task(category_id=c.id, title=f"sec {tag}", prompt="p")
        db.add(t)
        db.flush()
        o, created = ingest.register_output(
            db, task_id=t.id, generator_slug=f"sec-gen-{tag}", data=_glb_bytes(tmp_path), ext="glb"
        )
        db.commit()
        oid, rel = o.id, o.asset_path
    assert created

    client = TestClient(app)
    # positive control: while visible, both routes serve the bytes
    assert client.get(f"/media/o/{oid}.glb").status_code == 200
    assert client.get(f"/assets/{rel}").status_code == 200

    with SessionLocal() as db:
        db.get(ModelOutput, oid).hidden_at = dt.datetime(2026, 12, 15)
        db.commit()
    assert client.get(f"/media/o/{oid}.glb").status_code == 404  # withheld here...
    assert client.get(f"/assets/{rel}").status_code == 404  # ...and here


# --- URL schemes and deserialisation ---------------------------------------------------------


def test_citation_probe_refuses_non_http_schemes_before_opening(monkeypatch):
    import scripts.build_trait_rubrics as btr

    opened: list = []

    class _Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        opened.append((req.full_url, req.get_method(), timeout))
        return _Resp()

    monkeypatch.setattr(btr._urlrequest, "urlopen", urlopen)
    for bad in ("file:///etc/passwd", "ftp://example.org/x", "gopher://x", "/etc/passwd", ""):
        assert btr._resolve_url(bad) is False
    assert opened == []
    # positive control: an https citation is probed with a HEAD
    assert btr._resolve_url("https://doi.org/10.1000/x", timeout=3) is True
    assert opened == [("https://doi.org/10.1000/x", "HEAD", 3)]


class _Boom:
    def __reduce__(self):
        return (os.system, ("touch BOOM_MARKER",))


def test_npy_loader_refuses_pickled_arrays_without_running_them(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    evil = tmp_path / "evil.npy"
    np.save(evil, np.array([_Boom()], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="allow_pickle=False"):
        points_convert.npy_to_glb(str(evil))
    assert not (tmp_path / "BOOM_MARKER").exists()
    # positive control: a plain (N,3) cloud converts
    good = tmp_path / "good.npy"
    np.save(good, np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32))
    glb = points_convert.npy_to_glb(str(good))
    assert glb[:4] == b"glTF"
