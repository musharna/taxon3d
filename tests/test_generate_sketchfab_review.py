"""Correctness review of scripts/generate_sketchfab.py: regression tests + property tests.

Nothing here touches the network, Blender, a GPU or a paid scorer: `urllib.request.urlopen`,
`subprocess.run` and `bpy` are replaced with in-process fakes, and the one test that lets real
urllib build a request blocks the socket before any connection is made.
"""

from __future__ import annotations

import io
import json
import socket
import subprocess
import sys
import tempfile
import types
import urllib.request
import zipfile
from pathlib import Path

import pytest
import trimesh
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app import config
from app.database import SessionLocal, init_db
from app.mesh_convert import MeshConvertError
from app.models import Category, ModelOutput, Task
from scripts import generate_sketchfab as gs
from scripts.generate_sketchfab import CROPS, TOMATO_TITLE, ingest_sketchfab

BOX_GLB = trimesh.creation.box().export(file_type="glb")


def setup_module(_m):
    init_db()


def _ensure_task(db, title=TOMATO_TITLE):
    if db.query(Task).filter_by(title=title).first() is None:
        cat = db.query(Category).filter_by(slug="plants").first() or Category(
            slug="plants", name="Plants"
        )
        db.add(cat)
        db.flush()
        db.add(Task(category_id=cat.id, title=title, prompt="p"))
        db.commit()


def _asset(variant, **over):
    a = {
        "variant": variant,
        "uid": "abc123",
        "name": "Test Tomato",
        "author": variant,
        "license": "CC-BY 4.0",
        "keep": None,
    }
    a.update(over)
    return a


def _glb_for(_path):
    return BOX_GLB


_counter = iter(range(10**9))


def _unique(prefix):
    # Distinct bytes per call so register_output's (task, generator, sha256) dedup never
    # collapses two test items into one row.
    return f"{prefix}-{next(_counter)}"


def _box_bytes(seed: int) -> bytes:
    return trimesh.creation.box(extents=(1 + seed * 1e-3, 1, 1)).export(file_type="glb")


def _uploads(asset_dir: Path) -> list[Path]:
    up = asset_dir / "uploads"
    return sorted(up.iterdir()) if up.exists() else []


@pytest.fixture
def db():
    s = SessionLocal()
    _ensure_task(s)
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def isolated_assets(tmp_path, monkeypatch):
    """Point the storage backend at an empty dir so stored uploads can be counted."""
    from app import storage

    monkeypatch.setattr(config, "ASSET_DIR", tmp_path / "assets")
    if hasattr(storage, "_make_backend") and hasattr(storage._make_backend, "cache_clear"):
        storage._make_backend.cache_clear()
    yield tmp_path / "assets"
    if hasattr(storage, "_make_backend") and hasattr(storage._make_backend, "cache_clear"):
        storage._make_backend.cache_clear()


# --------------------------------------------------------------------------------------------
# ingest_sketchfab: one bad item must not break the batch
# --------------------------------------------------------------------------------------------


def test_asset_without_variant_is_scoped_to_its_item(db):
    """A record missing `variant` raised KeyError out of the loop and aborted the whole batch."""
    good = _asset(_unique("sketchfab-tGoodAfterBad"))
    bad = {k: v for k, v in _asset("ignored").items() if k != "variant"}
    report = ingest_sketchfab(db, [("bad.glb", bad), ("good.glb", good)], to_glb=_glb_for)
    assert report["errors"] == 1
    assert report["hosted"] == 1  # positive control: the good record after it still lands
    assert report["by_variant"] == {good["variant"]: 1}


def test_item_that_is_not_a_pair_is_scoped_to_its_item(db):
    """A malformed item (not a (path, asset) pair) aborted the whole batch with ValueError."""
    good = _asset(_unique("sketchfab-tGoodAfterTriple"))
    report = ingest_sketchfab(db, [("a", "b", "c"), None, ("good.glb", good)], to_glb=_glb_for)
    assert report["errors"] == 2
    assert report["hosted"] == 1


def test_asset_missing_metadata_stores_nothing(db, isolated_assets):
    """A record missing `license` used to fail AFTER register_output had written the upload,
    so the rollback dropped the row and left an orphan file in storage."""
    bad = _asset(_unique("sketchfab-tNoLicense"))
    del bad["license"]
    report = ingest_sketchfab(db, [("x.glb", bad)], to_glb=_glb_for)
    assert report["errors"] == 1
    assert report["hosted"] == 0
    assert _uploads(isolated_assets) == []


def test_valid_asset_stores_exactly_one_upload(db, isolated_assets):
    """Positive control for the orphan check above: the storage dir is the one being written."""
    good = _asset(_unique("sketchfab-tOneUpload"))
    report = ingest_sketchfab(db, [("x.glb", good)], to_glb=_glb_for)
    assert report["hosted"] == 1
    assert len(_uploads(isolated_assets)) == 1


@pytest.mark.parametrize("key", ["uid", "author", "name"])
def test_any_missing_display_field_stores_nothing(db, isolated_assets, key):
    bad = _asset(_unique(f"sketchfab-tNo{key}"))
    del bad[key]
    report = ingest_sketchfab(db, [("x.glb", bad)], to_glb=_glb_for)
    assert report == {"hosted": 0, "skipped": 0, "errors": 1, "by_variant": {}}
    assert _uploads(isolated_assets) == []


def test_negative_limit_is_rejected(db):
    """`list(items)[:-1]` silently dropped the LAST item instead of meaning anything sensible."""
    items = [("a", _asset(_unique("sketchfab-tNeg"))), ("b", _asset(_unique("sketchfab-tNeg")))]
    with pytest.raises(ValueError, match="limit"):
        ingest_sketchfab(db, items, to_glb=_glb_for, limit=-1)


def test_limit_zero_and_none(db):
    items = [("a", _asset(_unique("sketchfab-tLim")))]
    assert ingest_sketchfab(db, items, to_glb=_glb_for, limit=0)["hosted"] == 0
    assert ingest_sketchfab(db, items, to_glb=_glb_for, limit=None)["hosted"] == 1


def test_unknown_task_raises_runtime_error(db):
    with pytest.raises(RuntimeError, match="subject task not found"):
        ingest_sketchfab(db, [], to_glb=_glb_for, task_title="no such task ☃")


def test_mesh_convert_error_is_skipped_others_are_errors(db):
    def to_glb(path):
        if path == "skip":
            raise MeshConvertError("bad")
        if path == "boom":
            raise OSError("unreadable")
        return _box_bytes(next(_counter) % 500)

    v = _unique("sketchfab-tMix")
    items = [("skip", _asset(v)), ("boom", _asset(v)), ("ok", _asset(v))]
    report = ingest_sketchfab(db, items, to_glb=to_glb)
    assert (report["hosted"], report["skipped"], report["errors"]) == (1, 1, 1)


def test_scorer_runs_and_commits(db):
    seen = []

    def score(db_, out):
        seen.append(out.id)

    v = _unique("sketchfab-tScore")
    report = ingest_sketchfab(db, [("x", _asset(v))], to_glb=_glb_for, score_fn=score)
    assert report["hosted"] == 1 and len(seen) == 1


def test_scorer_failure_with_failing_rollback_keeps_counting(db, capsys):
    class _DB:
        """Wrap the real session but make rollback raise, as on a dead connection."""

        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def rollback(self):
            raise RuntimeError("connection gone")

    def score(db_, out):
        raise RuntimeError("scorer down")

    v = _unique("sketchfab-tRbFail")
    report = ingest_sketchfab(_DB(db), [("x", _asset(v))], to_glb=_glb_for, score_fn=score)
    assert report["hosted"] == 1 and report["errors"] == 0
    assert "score failed" in capsys.readouterr().out


def test_error_path_with_failing_rollback_keeps_counting(db):
    class _DB:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def rollback(self):
            raise RuntimeError("connection gone")

    def to_glb(path):
        raise OSError("disk")

    report = ingest_sketchfab(_DB(db), [("x", _asset(_unique("sketchfab-tE")))], to_glb=to_glb)
    assert report["errors"] == 1


def test_unicode_metadata_round_trips(db):
    v = _unique("sketchfab-tünicode")
    a = _asset(v, name="Tomate — été \U0001f345", author="Jörg Åström")
    report = ingest_sketchfab(db, [("x", a)], to_glb=_glb_for)
    assert report["hosted"] == 1
    out = db.execute(select(ModelOutput).where(ModelOutput.title == a["name"])).scalars().one()
    assert "Jörg Åström" in out.license and "\U0001f345" in out.attribution


# --------------------------------------------------------------------------------------------
# _BLENDER_CONVERT, run against a fake `bpy`
# --------------------------------------------------------------------------------------------


class _Mod:
    def __init__(self, kind):
        self.kind = kind
        self.ratio = 1.0


class _Mods(list):
    def new(self, name, kind):
        m = _Mod(kind)
        self.append(m)
        return m


class _Obj:
    def __init__(self, name, kind="MESH", faces=0):
        self.name = name
        self.type = kind
        self.data = types.SimpleNamespace(polygons=[None] * faces)
        self.modifiers = _Mods()


class _Img:
    def __init__(self, name, w, h):
        self.name = name
        self.size = (w, h)
        self.scaled_to = None

    def scale(self, w, h):
        self.scaled_to = (w, h)


class _Objects(list):
    def remove(self, o, do_unlink=False):
        list.remove(self, o)


def _run_convert(monkeypatch, objects, images=(), **args):
    """Execute the Blender-side script against a fake bpy; return (objects, images, calls)."""
    calls = []
    objs = _Objects(objects)
    imgs = list(images)
    ops = types.SimpleNamespace(
        wm=types.SimpleNamespace(read_factory_settings=lambda **k: calls.append(("reset", k))),
        import_scene=types.SimpleNamespace(gltf=lambda **k: calls.append(("import", k))),
        export_scene=types.SimpleNamespace(gltf=lambda **k: calls.append(("export", k))),
    )
    bpy = types.ModuleType("bpy")
    bpy.ops = ops
    bpy.data = types.SimpleNamespace(objects=objs, images=imgs)
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    payload = {"src": "/in/scene.gltf", "out": "/out/x.glb", "keep": None}
    payload.update(args)
    monkeypatch.setattr(
        sys, "argv", ["blender", "-b", "-P", "convert.py", "--", json.dumps(payload)]
    )
    exec(compile(gs._BLENDER_CONVERT, "convert.py", "exec"), {"__name__": "__main__"})
    return objs, imgs, calls


def test_convert_keep_drops_other_meshes_only(monkeypatch):
    objs, _, calls = _run_convert(
        monkeypatch,
        [_Obj("SM_Tomato_Lv3"), _Obj("Title"), _Obj("Lv1"), _Obj("Cam", kind="CAMERA")],
        keep=["SM_Tomato_Lv3"],
    )
    assert [o.name for o in objs] == ["SM_Tomato_Lv3", "Cam"]
    assert calls[-1] == (
        "export",
        {
            "filepath": "/out/x.glb",
            "export_format": "GLB",
            "use_selection": False,
            "export_apply": True,
        },
    )


def test_convert_decimates_only_above_budget(monkeypatch):
    objs, _, _ = _run_convert(
        monkeypatch, [_Obj("a", faces=600), _Obj("b", faces=400)], max_faces=500
    )
    assert [m.ratio for o in objs for m in o.modifiers] == [0.5, 0.5]
    objs, _, _ = _run_convert(monkeypatch, [_Obj("a", faces=100)], max_faces=500)
    assert [m for o in objs for m in o.modifiers] == []


def test_convert_downscales_only_oversized_textures(monkeypatch):
    big, small, empty = _Img("big", 8192, 4096), _Img("small", 512, 512), _Img("none", 0, 0)
    _run_convert(monkeypatch, [], images=[big, small, empty], max_tex=2048)
    assert big.scaled_to == (2048, 1024)
    assert small.scaled_to is None and empty.scaled_to is None


def test_convert_texture_scale_failure_is_reported_not_fatal(monkeypatch, capsys):
    class _Bad(_Img):
        def scale(self, w, h):
            raise RuntimeError("packed image")

    _, _, calls = _run_convert(monkeypatch, [], images=[_Bad("bad", 4096, 4096)], max_tex=1024)
    assert "tex scale skip bad" in capsys.readouterr().out
    assert calls[-1][0] == "export"


# --------------------------------------------------------------------------------------------
# main(): the fetch/convert driver, with network, Blender and DB scoring all faked
# --------------------------------------------------------------------------------------------


class _Resp(io.BytesIO):
    """A urlopen response: readable, a context manager, records whether it was closed."""

    opened: list["_Resp"] = []

    def __init__(self, data: bytes):
        super().__init__(data)
        _Resp.opened.append(self)


def _zip_with(names: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, b in names.items():
            z.writestr(n, b)
    return buf.getvalue()


@pytest.fixture
def fake_world(tmp_path, monkeypatch):
    """Fake home, token, Blender binary, Sketchfab API, CDN and Blender subprocess."""
    _Resp.opened = []
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    blender = tmp_path / "blender"
    blender.write_text("#!/bin/sh\n")
    monkeypatch.delenv("SKETCHFAB_TOKEN", raising=False)
    monkeypatch.setenv("BLENDER_BIN", str(blender))
    monkeypatch.setattr(socket, "setdefaulttimeout", lambda t: None)  # main mutates a global

    work_dirs = []
    real_mkdtemp = tempfile.mkdtemp

    def mkdtemp(*a, **k):
        k["dir"] = str(tmp_path)
        d = real_mkdtemp(*a, **k)
        work_dirs.append(Path(d))
        return d

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)

    state = types.SimpleNamespace(
        home=home,
        blender=blender,
        work_dirs=work_dirs,
        requests=[],
        api={},  # uid -> JSON body (bytes) or Exception
        archive=_zip_with({"scene.gltf": b"{}"}),
        blender_writes=True,
        blender_calls=[],
    )

    def urlopen(req, timeout=None):
        url = req.full_url if isinstance(req, urllib.request.Request) else req
        state.requests.append((url, dict(req.headers) if hasattr(req, "headers") else {}))
        if url.startswith("https://api.sketchfab.com/v3/models/"):
            uid = url.split("/")[-2]
            body = state.api.get(uid, json.dumps({"gltf": {"url": f"https://cdn.test/{uid}.zip"}}))
            if isinstance(body, Exception):
                raise body
            return _Resp(body.encode() if isinstance(body, str) else body)
        if url.startswith("https://cdn.test/"):
            return _Resp(state.archive)
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    def run(cmd, check=False, timeout=None, **kw):
        state.blender_calls.append(cmd)
        a = json.loads(cmd[cmd.index("--") + 1])
        if state.blender_writes:
            Path(a["out"]).write_bytes(_box_bytes(len(state.blender_calls)))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    return state


def _main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["generate_sketchfab.py", *argv])
    return gs.main()


def _arab_task():
    s = SessionLocal()
    try:
        _ensure_task(s, CROPS["arabidopsis"]["task_title"])
    finally:
        s.close()


def test_main_removes_its_work_dir(fake_world, monkeypatch):
    """Every run left mkdtemp's dir (zips, extracted archives, GLBs; ~100 MB per heavy scan)."""
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    _arab_task()
    rc = _main(monkeypatch, "--crop", "arabidopsis", "--no-score")
    assert rc == 0
    assert len(fake_world.work_dirs) == 1
    assert not fake_world.work_dirs[0].exists()


def test_main_removes_work_dir_when_nothing_fetched(fake_world, monkeypatch):
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    fake_world.api = {a["uid"]: json.dumps({}) for a in CROPS["arabidopsis"]["assets"]}
    assert _main(monkeypatch, "--crop", "arabidopsis", "--no-score") == 1
    assert fake_world.work_dirs and not fake_world.work_dirs[0].exists()


def test_main_removes_work_dir_when_ingest_raises(fake_world, monkeypatch):
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    monkeypatch.setitem(
        CROPS, "ghost", {"task_title": "no such subject", "assets": CROPS["arabidopsis"]["assets"]}
    )
    with pytest.raises(RuntimeError, match="subject task not found"):
        _main(monkeypatch, "--crop", "ghost", "--no-score")
    assert fake_world.work_dirs and not fake_world.work_dirs[0].exists()


def test_main_closes_api_responses(fake_world, monkeypatch):
    """The download-metadata response was read and never closed (one leaked socket per asset)."""
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    _arab_task()
    assert _main(monkeypatch, "--crop", "arabidopsis", "--no-score") == 0
    assert _Resp.opened, "fake API was never called"
    assert all(r.closed for r in _Resp.opened)


def test_main_sends_token_only_to_the_api(fake_world, monkeypatch):
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    _arab_task()
    _main(monkeypatch, "--crop", "arabidopsis", "--no-score")
    for url, headers in fake_world.requests:
        auth = {k.lower(): v for k, v in headers.items()}.get("authorization")
        if url.startswith("https://api.sketchfab.com/"):
            assert auth == "Token t0k"
        else:
            assert auth is None, url


def test_env_token_with_trailing_newline_is_stripped(fake_world, monkeypatch):
    """The file token was stripped but the env token was not; a trailing newline made every
    request fail before it was sent."""
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k\n")
    _arab_task()
    assert _main(monkeypatch, "--crop", "arabidopsis", "--no-score") == 0
    auths = [h.get("Authorization") for u, h in fake_world.requests if "api.sketchfab" in u]
    assert auths and set(auths) == {"Token t0k"}


def test_malformed_token_is_never_printed(tmp_path, monkeypatch, capsys):
    """Real urllib, socket blocked: a token urllib refuses must not reach the log.

    http.client rejects a header value with an embedded newline with
    ValueError("Invalid header value b'Token <token>'"), and main printed that message per
    asset, contradicting the module docstring ("the Sketchfab token is never logged")."""
    import http.client

    def no_network(*a, **k):
        raise AssertionError("network touched")

    monkeypatch.setattr(http.client.HTTPConnection, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket, "setdefaulttimeout", lambda t: None)
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    blender = tmp_path / "blender"
    blender.write_text("")
    monkeypatch.setenv("BLENDER_BIN", str(blender))
    monkeypatch.setattr(tempfile, "mkdtemp", lambda *a, **k: _mk(tmp_path))
    secret = "sekrit-SKETCHFAB-value"
    monkeypatch.setenv("SKETCHFAB_TOKEN", f"{secret}\nX-Injected: 1")
    rc = _main(monkeypatch, "--crop", "arabidopsis", "--no-score")
    out = capsys.readouterr()
    assert secret not in out.out and secret not in out.err
    assert rc == 1


def _mk(base: Path) -> str:
    d = base / f"work-{next(_counter)}"
    d.mkdir()
    return str(d)


def test_token_file_is_used_and_stripped(fake_world, monkeypatch):
    tok = fake_world.home / ".config/sketchfab/token"
    tok.parent.mkdir(parents=True)
    tok.write_text("  filetok \n")
    _arab_task()
    assert _main(monkeypatch, "--crop", "arabidopsis", "--no-score") == 0
    auths = {h.get("Authorization") for u, h in fake_world.requests if "api.sketchfab" in u}
    assert auths == {"Token filetok"}


def test_no_token_returns_1(fake_world, monkeypatch, capsys):
    assert _main(monkeypatch, "--crop", "arabidopsis") == 1
    assert "no Sketchfab token" in capsys.readouterr().out
    assert fake_world.requests == []


def test_missing_blender_returns_1(fake_world, monkeypatch, capsys):
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    rc = _main(monkeypatch, "--crop", "arabidopsis", "--blender", str(fake_world.home / "nope"))
    assert rc == 1
    assert "Blender binary not found" in capsys.readouterr().out
    assert fake_world.requests == []


@pytest.mark.parametrize("flag", ["--max-faces", "--max-tex"])
def test_negative_budgets_are_rejected(fake_world, monkeypatch, flag):
    """A negative budget passed `if mf:` and `total > mf` in the Blender script, so every mesh
    was decimated to the 2% floor (and every texture squashed to 1px) instead of left alone."""
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, "--crop", "arabidopsis", flag, "-1")
    assert e.value.code == 2
    assert fake_world.blender_calls == []


@pytest.mark.parametrize("flag", ["--max-faces", "--max-tex"])
def test_zero_and_positive_budgets_are_passed_through(fake_world, monkeypatch, flag):
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    _arab_task()
    for value in ("0", "150000"):
        fake_world.blender_calls.clear()
        assert _main(monkeypatch, "--crop", "arabidopsis", "--no-score", flag, value) == 0
        key = flag[2:].replace("-", "_")
        sent = {json.loads(c[c.index("--") + 1])[key] for c in fake_world.blender_calls}
        assert sent == {int(value)}


def test_negative_budget_would_destroy_meshes_in_blender(monkeypatch):
    """Documents WHY negatives are refused at the CLI: the Blender script decimates to 2%."""
    objs, _, _ = _run_convert(monkeypatch, [_Obj("a", faces=1000)], max_faces=-1)
    assert [m.ratio for m in objs[0].modifiers] == [0.02]


def test_blender_success_without_glb_is_reported(fake_world, monkeypatch, capsys):
    """Blender exiting 0 without writing the GLB dropped the asset with no message at all."""
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    fake_world.blender_writes = False
    assert _main(monkeypatch, "--crop", "arabidopsis", "--no-score") == 1
    out = capsys.readouterr().out
    for a in CROPS["arabidopsis"]["assets"]:
        assert f"{a['variant']}: Blender wrote no GLB" in out


def test_unknown_only_slug_is_named(fake_world, monkeypatch, capsys):
    """A typo in --only was dropped silently; the run ingested the rest and never said so."""
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    _arab_task()
    good = CROPS["arabidopsis"]["assets"][0]["variant"]
    rc = _main(
        monkeypatch, "--crop", "arabidopsis", "--no-score", "--only", f"{good},sketchfab-typo"
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "sketchfab-typo" in out and "unknown" in out
    assert len(fake_world.blender_calls) == 1  # positive control: the good slug still ran


def test_only_with_known_slugs_does_not_warn(fake_world, monkeypatch, capsys):
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    _arab_task()
    good = CROPS["arabidopsis"]["assets"][0]["variant"]
    assert _main(monkeypatch, "--crop", "arabidopsis", "--no-score", "--only", f" {good} ,,") == 0
    assert "unknown" not in capsys.readouterr().out
    assert len(fake_world.blender_calls) == 1


def test_one_failing_asset_does_not_abort_the_fetch(fake_world, monkeypatch, capsys):
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    _arab_task()
    assets = CROPS["arabidopsis"]["assets"]
    fake_world.api = {
        assets[0]["uid"]: OSError("api down"),
        assets[1]["uid"]: json.dumps({"gltf": None}),
    }
    assert _main(monkeypatch, "--crop", "arabidopsis", "--no-score") == 0
    out = capsys.readouterr().out
    assert f"{assets[0]['variant']} fetch/convert failed: OSError" in out
    assert len(fake_world.blender_calls) == 1


def test_archive_without_gltf_is_reported(fake_world, monkeypatch, capsys):
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    fake_world.archive = _zip_with({"readme.txt": b"hi"})
    assert _main(monkeypatch, "--crop", "arabidopsis", "--no-score") == 1
    assert "no glTF in archive" in capsys.readouterr().out
    assert fake_world.blender_calls == []


def test_archive_with_only_glb_falls_back(fake_world, monkeypatch):
    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    _arab_task()
    fake_world.archive = _zip_with({"model/thing.glb": BOX_GLB})
    assert _main(monkeypatch, "--crop", "arabidopsis", "--no-score") == 0
    srcs = {json.loads(c[c.index("--") + 1])["src"] for c in fake_world.blender_calls}
    assert all(s.endswith("thing.glb") for s in srcs)


def test_scoring_uses_recon_service_unless_disabled(fake_world, monkeypatch):
    from app import recon_service

    monkeypatch.setenv("SKETCHFAB_TOKEN", "t0k")
    _arab_task()
    scored = []
    monkeypatch.setattr(recon_service, "score_and_store", lambda db_, out: scored.append(out.id))
    assert _main(monkeypatch, "--crop", "arabidopsis") == 0
    assert len(scored) == len(CROPS["arabidopsis"]["assets"])


# --------------------------------------------------------------------------------------------
# Property-based tests (hypothesis is a pinned dev dependency)
# --------------------------------------------------------------------------------------------

_CURATED = [a for c in CROPS.values() for a in c["assets"]]


def test_curated_sets_are_well_formed():
    """Every curated record carries every field ingest reads, with unique variants and uids."""
    required = {"variant", "uid", "name", "author", "license", "keep"}
    for a in _CURATED:
        assert required <= set(a), a
        assert a["variant"].startswith("sketchfab-")
        assert len(a["uid"]) == 32 and all(c in "0123456789abcdef" for c in a["uid"])
        assert a["keep"] is None or (isinstance(a["keep"], list) and a["keep"])
    assert len({a["variant"] for a in _CURATED}) == len(_CURATED)
    assert len({a["uid"] for a in _CURATED}) == len(_CURATED)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    faces=st.lists(st.integers(0, 5_000_000), min_size=0, max_size=6),
    budget=st.integers(0, 3_000_000),
)
def test_decimation_ratio_invariants(faces, budget):
    """For a non-negative budget: no modifier unless total > budget > 0; ratio in [0.02, 1)."""
    mp = pytest.MonkeyPatch()
    try:
        objs, _, _ = _run_convert(
            mp, [_Obj(f"o{i}", faces=f) for i, f in enumerate(faces)], max_faces=budget
        )
    finally:
        mp.undo()
    total = sum(faces)
    ratios = [m.ratio for o in objs for m in o.modifiers]
    if budget and total > budget:
        assert len(ratios) == len(faces)
        assert len(set(ratios)) == 1
        assert 0.02 <= ratios[0] < 1
        assert ratios[0] == max(0.02, budget / total)
    else:
        assert ratios == []


@settings(max_examples=40, deadline=None, derandomize=True)
@given(w=st.integers(0, 20000), h=st.integers(0, 20000), cap=st.integers(0, 8192))
def test_texture_scale_invariants(w, h, cap):
    """Scaled textures fit the cap, never hit 0px, and untouched ones were already within it."""
    img = _Img("i", w, h)
    mp = pytest.MonkeyPatch()
    try:
        _run_convert(mp, [], images=[img], max_tex=cap)
    finally:
        mp.undo()
    if img.scaled_to is None:
        assert not cap or not (w and h) or max(w, h) <= cap
    else:
        sw, sh = img.scaled_to
        assert 1 <= sw and 1 <= sh
        assert max(sw, sh) <= cap
        assert sw <= w and sh <= h


_good = st.builds(lambda i: ("ok", i), st.integers(0, 10**6))
_bad = st.sampled_from(
    [("skip", None), ("err", None), ("novariant", None), ("nolicense", None), ("triple", None)]
)


@settings(
    max_examples=25,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(plan=st.lists(st.one_of(_good, _bad), max_size=8), limit=st.integers(0, 10))
def test_report_accounts_for_every_item(db, plan, limit):
    """hosted + skipped + errors == min(len(items), limit); by_variant sums to hosted; a bad
    record anywhere never stops the good ones around it."""
    tag = _unique("sketchfab-tProp")
    items = []
    for kind, i in plan:
        if kind == "ok":
            items.append((f"ok:{next(_counter)}", _asset(tag)))
        elif kind == "skip":
            items.append(("skip", _asset(tag)))
        elif kind == "err":
            items.append(("err", _asset(tag)))
        elif kind == "novariant":
            items.append(("ok:x", {k: v for k, v in _asset(tag).items() if k != "variant"}))
        elif kind == "nolicense":
            items.append(("ok:y", {k: v for k, v in _asset(tag).items() if k != "license"}))
        else:
            items.append(("a", "b", "c"))

    def to_glb(path):
        if path == "skip":
            raise MeshConvertError("no")
        if path == "err":
            raise OSError("no")
        return _box_bytes(next(_counter) % 100_000)

    report = ingest_sketchfab(db, items, to_glb=to_glb, limit=limit)
    considered = plan[:limit]
    assert report["hosted"] + report["skipped"] + report["errors"] == len(considered)
    assert sum(report["by_variant"].values()) == report["hosted"]
    assert report["hosted"] == sum(1 for k, _ in considered if k == "ok")
    assert report["skipped"] == sum(1 for k, _ in considered if k == "skip")
