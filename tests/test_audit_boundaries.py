"""Boundary-value audit: zero, one, maximum, off-by-one, empty, very long, NaN/inf, negative.

Test-only. Every confirmed bug is pinned as a STRICT xfail whose `raises=` names the exact way
the bug shows today, so the test turns red (XPASS) the moment the bug is fixed and must then be
un-marked. Each test also runs a positive control on the valid side of the same boundary. A
control that fails raises `PositiveControlFailed`, which no xfail here accepts, so a broken
fixture or an unrelated regression is reported as a real failure instead of hiding inside an
expected one.

Nothing here makes a network call, starts Blender, runs a subprocess or touches a GPU: HTTP
clients are replaced with `httpx.Response` fakes and the routes run in-process on TestClient.
"""

from __future__ import annotations

import importlib
import io
import json
import math
import os
import re
import struct
import uuid
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from app import config

BIG_ID = 2**63  # one past SQLite's signed 64-bit INTEGER maximum
MAX_ID = 2**63 - 1  # SQLite's maximum: the positive control for every id boundary
ADMIN = {"X-Admin-Token": "test-token"}


class PositiveControlFailed(Exception):
    """The valid side of a boundary misbehaved: a real failure, never an expected one."""


def control(ok: bool, msg: str) -> None:
    if not ok:
        raise PositiveControlFailed(msg)


def bug(reason: str, raises: type[BaseException] = AssertionError):
    """Strict xfail that accepts only the failure the bug produces today."""
    return pytest.mark.xfail(strict=True, raises=raises, reason=reason)


def _strict_json(raw: bytes | str):
    """RFC 8259 JSON: NaN / Infinity / -Infinity are not JSON and are refused."""

    def refuse(token):
        raise AssertionError(f"non-JSON constant {token!r} in document")

    return json.loads(raw, parse_constant=refuse)


def _glb_json_chunk(glb: bytes) -> bytes:
    magic, _version, total = struct.unpack_from("<4sII", glb, 0)
    assert (magic, total) == (b"glTF", len(glb))
    json_len, tag = struct.unpack_from("<I4s", glb, 12)
    assert tag == b"JSON"
    return glb[20 : 20 + json_len]


def _json_only_glb(doc: dict) -> bytes:
    """A GLB holding only a JSON chunk (enough for readers that never touch BIN)."""
    body = json.dumps(doc).encode()
    body += b" " * (-len(body) % 4)
    total = 12 + 8 + len(body)
    return b"glTF" + struct.pack("<II", 2, total) + struct.pack("<I4s", len(body), b"JSON") + body


# ================================================================== HTTP routes (in-process)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    from app.main import app

    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def task_id():
    from app.database import SessionLocal
    from tests.factories import make_outputs

    with SessionLocal() as db:
        return make_outputs(db, 1)[0].task_id


BOX_GLB = trimesh.creation.box().export(file_type="glb")


@bug("an output id past SQLite's INTEGER range reaches db.get and 500s (OverflowError)")
def test_media_output_id_past_sqlite_int_max_is_404_not_500(client):
    at_max = client.get(f"/media/o/{MAX_ID}.glb", follow_redirects=False)
    control(at_max.status_code == 404, f"id 2**63-1 should be 404, got {at_max.status_code}")
    past_max = client.get(f"/media/o/{BIG_ID}.glb", follow_redirects=False)
    assert past_max.status_code == 404, past_max.status_code


@bug("a comparison_id past SQLite's INTEGER range reaches db.get and 500s (OverflowError)")
def test_vote_comparison_id_past_sqlite_int_max_is_4xx_not_500(client):
    at_max = client.post("/api/vote", json={"comparison_id": MAX_ID, "winner": "a"})
    control(at_max.status_code == 404, f"id 2**63-1 should be 404, got {at_max.status_code}")
    past_max = client.post("/api/vote", json={"comparison_id": BIG_ID, "winner": "a"})
    assert 400 <= past_max.status_code < 500, past_max.status_code


@bug("a NaN literal in an int JSON field 500s: the 422 body echoes NaN, which JSONResponse refuses")
def test_vote_nan_literal_in_body_is_422_not_500(client):
    headers = {"content-type": "application/json"}
    wrong_type = client.post(
        "/api/vote", content='{"comparison_id": "abc", "winner": "a"}', headers=headers
    )
    control(
        wrong_type.status_code == 422, f"a string id should be 422, got {wrong_type.status_code}"
    )
    nan = client.post("/api/vote", content='{"comparison_id": NaN, "winner": "a"}', headers=headers)
    assert nan.status_code == 422, nan.status_code


@bug("/api/submit accepts meta={'x': NaN} and stores a non-JSON NaN token in submission.meta_json")
def test_submit_meta_with_nan_is_refused(client, task_id):
    from app.database import SessionLocal
    from app.models import Submission

    def submit(meta: str):
        return client.post(
            "/api/submit",
            data={"task_id": task_id, "generator_slug": f"g-{uuid.uuid4().hex[:8]}", "meta": meta},
            files={"file": ("a.glb", BOX_GLB, "model/gltf-binary")},
        )

    finite = submit('{"x": 1.5}')
    control(finite.status_code == 200, f"finite meta should be accepted: {finite.status_code}")
    with SessionLocal() as db:
        stored = db.get(Submission, finite.json()["submission_id"]).meta_json
    control(_strict_json(stored)["x"] == 1.5, f"finite meta not stored as given: {stored!r}")

    nan = submit('{"x": NaN}')
    assert nan.status_code == 400, nan.status_code


@bug("/api/outputs with meta={'x': NaN} commits the output row, then 500s serialising the reply")
def test_outputs_meta_with_nan_is_refused_before_commit(client, task_id):
    from app.database import SessionLocal
    from app.models import ModelOutput

    def upload(meta: str):
        return client.post(
            "/api/outputs",
            headers=ADMIN,
            data={"task_id": task_id, "generator_slug": f"g-{uuid.uuid4().hex[:8]}", "meta": meta},
            files={"file": ("a.glb", BOX_GLB, "model/gltf-binary")},
        )

    finite = upload('{"x": 2}')
    control(finite.status_code == 200, f"finite meta should be accepted: {finite.status_code}")

    nan = upload('{"x": NaN}')
    with SessionLocal() as db:
        poisoned = [
            o.id
            for o in db.query(ModelOutput).filter_by(task_id=task_id)
            if "NaN" in (o.meta_json or "")
        ]
    assert (nan.status_code, poisoned) == (400, []), (nan.status_code, poisoned)


@bug("POST /admin/task with category_id=0 (no such row) 500s on the FOREIGN KEY failure")
def test_admin_task_with_category_id_zero_is_4xx(client):
    from app.database import SessionLocal
    from app.models import Category

    with SessionLocal() as db:
        cat = Category(slug=f"audit-{uuid.uuid4().hex[:8]}", name="Audit")
        db.add(cat)
        db.commit()
        cat_id = cat.id
    form = {"token": "test-token", "title": "t", "prompt": "p"}
    ok = client.post("/admin/task", data={**form, "category_id": cat_id}, follow_redirects=False)
    control(ok.status_code == 303, f"a real category should redirect, got {ok.status_code}")
    zero = client.post("/admin/task", data={**form, "category_id": 0}, follow_redirects=False)
    assert 400 <= zero.status_code < 500, zero.status_code


# ================================================================== point clouds / meshes


def _decode_points(glb: bytes) -> np.ndarray:
    doc = _strict_json(_glb_json_chunk(glb))
    bin_len, tag = struct.unpack_from("<I4s", glb, 20 + len(_glb_json_chunk(glb)))
    assert tag == b"BIN\x00"
    blob = glb[28 + len(_glb_json_chunk(glb)) :][:bin_len]
    (prim,) = doc["meshes"][0]["primitives"]
    acc = doc["accessors"][prim["attributes"]["POSITION"]]
    view = doc["bufferViews"][acc["bufferView"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return np.frombuffer(blob, np.float32, acc["count"] * 3, start).reshape(-1, 3)


_STOOD_UP = [[-0.5, -2.0, 0.5], [0.5, 0.0, 0.5], [-0.5, 2.0, -0.5]]


@bug("one NaN point makes stand_up_z recentre every point to NaN and writes NaN into GLB JSON")
def test_points_glb_one_nan_row_does_not_poison_the_cloud():
    from app.points_convert import PointsConvertError, array_to_glb

    finite = np.array([[0, 0, 0], [1, 0, 2], [0, 1, 4]], dtype=float)
    good = _decode_points(array_to_glb(finite, up_axis="z"))
    control(
        sorted(good.tolist()) == sorted(_STOOD_UP),
        f"finite cloud should stand up and recentre exactly: {good.tolist()}",
    )

    with_nan = np.vstack([finite, [np.nan, np.nan, np.nan]])
    try:
        glb = array_to_glb(with_nan, up_axis="z")
    except PointsConvertError:
        return  # refusing a cloud with a non-finite row is an acceptable fix
    pts = _decode_points(glb)  # strict JSON: a NaN accessor min/max fails here
    finite_rows = pts[np.isfinite(pts).all(axis=1)]
    assert sorted(finite_rows.tolist()) == sorted(_STOOD_UP), pts.tolist()


@bug("derive_flags shows a NaN chamfer as ('ok', 'scored'): every NaN comparison is False")
def test_spotlight_nan_chamfer_is_not_reported_ok():
    from app.spotlight import derive_flags

    def metric(chamfer):
        return SimpleNamespace(
            status="ok", chamfer=chamfer, gt_band_lo=0.05, gt_band_hi=0.2, coverage=0.9, fscore=0.9
        )

    control(
        derive_flags(metric(0.1)) == [("ok", "within natural variation")],
        f"in-band chamfer: {derive_flags(metric(0.1))}",
    )
    control(
        derive_flags(metric(0.3)) == [("shape", "outside natural variation")],
        f"out-of-band chamfer: {derive_flags(metric(0.3))}",
    )
    flags = derive_flags(metric(float("nan")))
    assert all(kind != "ok" for kind, _ in flags), flags


@bug("one NaN voxel makes vol.min()/max() NaN, so a valid threshold is reported 'outside range'")
def test_volume_with_one_nan_voxel_still_converts_or_names_nan(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("skimage")
    from app.volume_convert import VolumeConvertError, volume_to_glb

    vol = np.zeros((20, 20, 20), np.float32)
    vol[5:15, 5:15, 5:15] = 1.0
    clean = tmp_path / "clean.tif"
    tifffile.imwrite(clean, vol)
    out = volume_to_glb(str(clean), threshold=0.5)
    control(out[:4] == b"glTF", "a clean 0/1 volume at threshold 0.5 should convert")

    vol[0, 0, 0] = np.nan  # masked MRI volumes are NaN outside the mask
    masked = tmp_path / "masked.tif"
    tifffile.imwrite(masked, vol)
    try:
        out = volume_to_glb(str(masked), threshold=0.5)
    except VolumeConvertError as exc:
        message = str(exc).replace(str(masked), "<path>")  # tmp_path itself contains "nan"
        assert re.search(r"\bnan\b|non-finite|not finite", message, re.I), message
    else:
        assert out[:4] == b"glTF"


@bug("duplicated points make the median NN distance 0, so eps=0 and the cloud collapses to 2 pts")
def test_largest_component_keeps_a_cloud_with_duplicate_points():
    pytest.importorskip("scipy")
    from app.hero_points import largest_component

    base = np.random.default_rng(0).random((100, 3))
    control(largest_component(base).shape == (100, 3), "one random blob is one component")
    doubled = np.vstack([base, base])
    assert largest_component(doubled).shape == (200, 3), largest_component(doubled).shape


@bug(
    "to_glb(max_faces=1) decimates to nothing and returns a GLB with no mesh, not MeshConvertError"
)
def test_mesh_convert_face_budget_of_one_raises_or_keeps_a_face(tmp_path):
    from app.mesh_convert import MeshConvertError, to_glb

    src = tmp_path / "box.glb"
    src.write_bytes(BOX_GLB)
    full = _strict_json(_glb_json_chunk(to_glb(str(src))))
    control(len(full.get("meshes", [])) == 1, f"full-resolution export: {full.get('meshes')}")
    try:
        doc = _strict_json(_glb_json_chunk(to_glb(str(src), max_faces=1)))
    except MeshConvertError:
        return
    assert len(doc.get("meshes", [])) == 1, sorted(doc)


@bug(
    "a 10**400 baseColorFactor channel raises OverflowError; the contract is 'malformed -> False'",
    raises=OverflowError,
)
def test_geometry_only_check_fails_open_on_an_overflowing_colour_channel():
    from app.texture_audit import is_geometry_only_glb

    def glb(factor_json: str) -> bytes:
        raw = (
            json.dumps(
                {
                    "asset": {"version": "2.0"},
                    "materials": [{"pbrMetallicRoughness": {"baseColorFactor": "@F@"}}],
                }
            )
            .replace('"@F@"', factor_json)
            .encode()
        )
        raw += b" " * (-len(raw) % 4)
        return (
            b"glTF"
            + struct.pack("<II", 2, 20 + len(raw))
            + struct.pack("<I4s", len(raw), b"JSON")
            + raw
        )

    control(is_geometry_only_glb(glb("[1, 1, 1, 1]")) is True, "white material is achromatic")
    control(is_geometry_only_glb(glb("[1, 0, 0, 1]")) is False, "red material has hue")
    assert is_geometry_only_glb(glb("[1, 1, 1" + "0" * 400 + ", 1]")) is False


# ================================================================== scoring / data helpers


@pytest.fixture
def calib_db():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.calibration import STUDY_CRITERIA
    from app.models import Base, Category, Criterion, Generator, ModelOutput, Task

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    db = Session(engine)
    cat, gen = Category(slug="c", name="C"), Generator(slug="g", name="G")
    db.add_all([cat, gen, *[Criterion(slug=s, name=s) for s in STUDY_CRITERIA]])
    db.flush()
    task = Task(category_id=cat.id, title="t", prompt="p")
    db.add(task)
    db.flush()
    db.add_all(
        [
            ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"o{i}.glb")
            for i in range(5)
        ]
    )
    db.commit()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


@bug("n_per_criterion=-1 slices universe[:-1] and inserts every pair but one (27 rows), not 0")
def test_calibration_negative_sample_size_inserts_nothing(calib_db):
    from app.calibration import STUDY_CRITERIA, build_calibration_set

    zero = build_calibration_set(calib_db, n_per_criterion=0)
    control(zero["created"] == 0, f"n=0: {zero}")
    two = build_calibration_set(calib_db, n_per_criterion=2)
    control(
        two
        == {"created": 2 * len(STUDY_CRITERIA), "per_criterion": dict.fromkeys(STUDY_CRITERIA, 2)},
        f"n=2: {two}",
    )
    try:
        neg = build_calibration_set(calib_db, n_per_criterion=-1)
    except ValueError:
        return
    assert neg["created"] == 0, neg


def _write_sidecar(ref_dir, name: str, **override) -> None:
    record = {
        "subject": "Rosa (whole plant)",
        "file": f"{name}.jpg",
        "source": "Wikimedia Commons",
        "source_url": "https://example.invalid/page",
        "download_url": "https://example.invalid/file.jpg",
        "license": "CC-BY-4.0",
        "author": "A. Author",
        "attribution": "A. Author, CC-BY-4.0",
        "title": "Rose",
        "note": "",
    }
    record.update(override)
    (ref_dir / f"{name}.json").write_text(json.dumps(record))


@bug("a sidecar with author/attribution/title = null is CLEARED: str(None) is the non-empty 'None'")
def test_reference_sidecar_with_null_author_is_not_cleared(tmp_path, monkeypatch):
    from app.reference_provenance import cleared_reference_images

    ref = tmp_path / "reference"
    ref.mkdir()
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    _write_sidecar(ref, "good_ref")
    _write_sidecar(ref, "blank_ref", author="", attribution="", title="")
    control(cleared_reference_images() == {"good_ref.jpg"}, "valid clears, empty strings do not")
    _write_sidecar(ref, "null_ref", author=None, attribution=None, title=None)
    assert cleared_reference_images() == {"good_ref.jpg"}, cleared_reference_images()


@bug("'=oops' parses to the empty key '', which os.environ rejects with a bare OSError at import")
def test_env_file_line_with_empty_key_is_not_a_key():
    from app.envfile import parse_env_file

    control(
        parse_env_file("export A=1\nB='x y'\n# c\n\nnovalue") == {"A": "1", "B": "x y"},
        "ordinary lines",
    )
    assert "" not in parse_env_file("=oops\nexport =x\nGOOD=1"), parse_env_file("=oops\nGOOD=1")


def _extract_resp(*traits: dict):
    block = SimpleNamespace(
        type="tool_use", name="record_extracted_traits", input={"traits": list(traits)}
    )
    return SimpleNamespace(content=[block])


@bug("a whitespace-only quote is a substring of any text, so it passes the 'verbatim' screen")
def test_extracted_trait_with_blank_quote_is_dropped():
    from app.trait_sources import parse_extracted

    text = "Petals are bright red; the habit is a low shrub."

    def keep(quote, key="petal_colour", expected="red"):
        resp = _extract_resp(
            {"key": key, "trait_class": "habit", "quote": quote, "expected": expected}
        )
        return parse_extracted(resp, text, citation="doi:x", source_detail="doi:x")

    control([t["quote"] for t in keep("bright red")] == ["bright red"], "verbatim quote kept")
    control(keep("deep blue") == [], "a quote not in the text is dropped")
    control(keep("") == [], "an empty quote is dropped")
    assert keep(" ") == [], keep(" ")


@bug("build_payload accepts a 1-char key; the module's own spec says 8-128 of [a-zA-Z0-9-]")
def test_indexnow_key_shorter_than_eight_is_refused():
    from app.indexnow import build_payload, generate_key

    urls = ["https://taxon3d.example/a", "https://taxon3d.example/b"]
    key = generate_key()
    control(len(key) == 32 and build_payload(urls, key=key)["key"] == key, "32-hex key accepted")
    control(build_payload(urls, key="a" * 8)["key"] == "a" * 8, "8 chars is the lower edge")
    try:
        build_payload(urls, key="a" * 7)
    except ValueError:
        return
    raise AssertionError("a 7-character key was accepted")


@bug(
    "an empty 2xx body raises JSONDecodeError, not the documented ScorerError",
    raises=json.JSONDecodeError,
)
def test_recon_scorer_empty_success_body_is_a_scorer_error(monkeypatch):
    from app import recon_client

    def fake(status, content=b""):
        def post(url, **_kw):
            return httpx.Response(status, content=content, request=httpx.Request("POST", url))

        return post

    monkeypatch.setattr(recon_client.httpx, "post", fake(200, b'{"metrics": {"chamfer": 0.1}}'))
    got = recon_client.score_output(b"glb", "rose", base_url="http://scorer.invalid")
    control(got == {"metrics": {"chamfer": 0.1}}, f"2xx JSON body: {got}")
    monkeypatch.setattr(recon_client.httpx, "post", fake(503))
    try:
        recon_client.score_output(b"glb", "rose", base_url="http://scorer.invalid")
    except recon_client.ScorerError:
        pass
    else:
        raise PositiveControlFailed("a 503 should raise ScorerError")

    monkeypatch.setattr(recon_client.httpx, "post", fake(200, b""))
    with pytest.raises(recon_client.ScorerError):
        recon_client.score_output(b"glb", "rose", base_url="http://scorer.invalid")


@bug("_truncate re-measures the string once per dropped character: O(n) measurements, O(n^2) time")
def test_og_truncate_of_a_very_long_name_measures_logarithmically():
    from app.og import _truncate

    calls = []

    class FakeDraw:
        def textlength(self, text, font=None):
            calls.append(len(text))
            return 10 * len(text)

    control(_truncate(FakeDraw(), "Rosa", None, 100) == "Rosa", "short name is untouched")
    control(len(calls) == 1, f"short name measured once, got {len(calls)}")
    calls.clear()
    out = _truncate(FakeDraw(), "x" * 4000, None, 1000)
    control(out == "x" * 99 + "…", f"cut to the widest fitting prefix, got {len(out)} chars")
    assert len(calls) <= 64, f"{len(calls)} textlength calls for a 4000-char name"


# ================================================================== env-configured numbers


def _reload_config_with(env: dict[str, str]):
    """Re-import app.config under `env`; return its UPPERCASE settings or the import error.

    The real environment is restored and config reloaded again before returning, so no other
    test sees the patched values."""
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        importlib.reload(config)
        return {k: getattr(config, k) for k in dir(config) if k.isupper()}
    except (ValueError, RuntimeError) as exc:
        return exc
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(config)


def _limiter_run(monkeypatch, window: float) -> tuple[int, bool]:
    """(allowed out of 10 burst calls at t=0 with limit 3, allowed one call at t=10_000)."""
    from app import integrity

    now = [0.0]
    monkeypatch.setattr(integrity.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", window)
    lim = integrity.InMemoryRateLimiter()
    burst = sum(lim.allow("s", limit=3) for _ in range(10))
    now[0] = 10_000.0
    return burst, lim.allow("s", limit=3)


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("-5", marks=bug("a negative window empties every bucket: no limit at all")),
        pytest.param("nan", marks=bug("a NaN window never drains: the key stays blocked forever")),
    ],
)
def test_vote_rate_window_must_be_a_positive_number(monkeypatch, raw):
    ok = _reload_config_with({"BIO3D_VOTE_RATE_WINDOW": "30"})
    control(isinstance(ok, dict) and ok["VOTE_RATE_WINDOW"] == 30.0, f"30 parses: {ok!r}")
    control(_limiter_run(monkeypatch, 30.0) == (3, True), "limit 3 holds, then the window drains")

    got = _reload_config_with({"BIO3D_VOTE_RATE_WINDOW": raw})
    if isinstance(got, Exception):
        return  # refusing the value at import is an acceptable fix
    assert _limiter_run(monkeypatch, got["VOTE_RATE_WINDOW"]) == (3, True), got["VOTE_RATE_WINDOW"]


@bug("BIO3D_GOLD_RATE=nan passes the '<= 0' off switch and then never wins rng() < nan")
def test_gold_rate_nan_is_refused_or_finite():
    ok = _reload_config_with({"BIO3D_GOLD_RATE": "0.25"})
    control(isinstance(ok, dict) and ok["GOLD_RATE"] == 0.25, f"0.25 parses: {ok!r}")
    got = _reload_config_with({"BIO3D_GOLD_RATE": "nan"})
    if isinstance(got, Exception):
        return
    assert math.isfinite(got["GOLD_RATE"]) and 0.0 <= got["GOLD_RATE"] <= 1.0, got["GOLD_RATE"]


@bug("BIO3D_REQUIRE_CAPTCHA='true\\n' is not stripped and reads as False: captcha fails open")
def test_require_captcha_tolerates_a_trailing_newline():
    keys = {"BIO3D_CAPTCHA_SITE_KEY": "0x-site", "BIO3D_CAPTCHA_SECRET": "sek"}
    on = _reload_config_with({**keys, "BIO3D_REQUIRE_CAPTCHA": "true"})
    control(isinstance(on, dict) and on["REQUIRE_CAPTCHA"] is True, f"'true' enables: {on!r}")
    off = _reload_config_with({**keys, "BIO3D_REQUIRE_CAPTCHA": "false"})
    control(isinstance(off, dict) and off["REQUIRE_CAPTCHA"] is False, "'false' disables")
    got = _reload_config_with({**keys, "BIO3D_REQUIRE_CAPTCHA": "true\n"})
    assert isinstance(got, dict), got
    assert got["REQUIRE_CAPTCHA"] is True, got["REQUIRE_CAPTCHA"]


# ================================================================== boundaries that hold


def test_judge_conditions_fill_their_grid_exactly():
    """capture_multi returns one PNG per azimuth and tile_contact_sheet does not check the count,
    so every condition's azimuth list must fill its cols x rows grid exactly."""
    from app.judge_render import CONDITIONS

    assert {k: (len(v["azimuths"]), v["cols"] * v["rows"]) for k, v in CONDITIONS.items()} == {
        "single": (1, 1),
        "multi4": (4, 4),
        "turntable": (8, 8),
    }


def test_tile_contact_sheet_one_by_one_and_two_by_two():
    from PIL import Image

    from app.judge_render import tile_contact_sheet

    def png(rgb):
        buf = io.BytesIO()
        Image.new("RGB", (3, 2), rgb).save(buf, "PNG")
        return buf.getvalue()

    one = Image.open(io.BytesIO(tile_contact_sheet([png((1, 2, 3))], 1, 1)))
    assert (one.size, one.getpixel((2, 1))) == ((3, 2), (1, 2, 3))
    four = Image.open(
        io.BytesIO(tile_contact_sheet([png((i, 0, 0)) for i in (10, 20, 30, 40)], 2, 2))
    )
    assert four.size == (6, 4)
    assert [four.getpixel(p)[0] for p in [(0, 0), (3, 0), (0, 2), (5, 3)]] == [10, 20, 30, 40]


def test_indexnow_batches_split_exactly_at_the_ten_thousand_ceiling():
    from app.indexnow import MAX_URLS_PER_REQUEST, batches

    assert MAX_URLS_PER_REQUEST == 10_000
    assert [len(b) for b in batches([])] == []
    assert [len(b) for b in batches(["u"])] == [1]
    assert [len(b) for b in batches(["u"] * 10_000)] == [10_000]
    assert [len(b) for b in batches(["u"] * 10_001)] == [10_000, 1]


def test_texture_target_size_edges():
    from app.texture_downscale import target_size

    assert target_size((1536, 1536), 1536) is None  # at the cap: untouched
    assert target_size((1537, 1), 1536) == (1536, 1)  # one past: capped, short edge floored at 1
    assert target_size((0, 0), 1536) is None
    assert target_size((3072, 1024), 1536) == (1536, 512)


def test_campaign_label_length_edge():
    from app.study import campaign_label

    assert campaign_label("a" * 40) == "a" * 40
    assert campaign_label("a" * 41) is None
    assert campaign_label("  wave2 \n") == "wave2"
    assert campaign_label("") is None
    assert campaign_label(None) is None


def test_expected_score_at_extreme_and_non_finite_ratings():
    from app.ranking import elo_update, expected_score

    assert expected_score(1000.0, 1000.0) == 0.5
    assert expected_score(1e308, -1e308) == 1.0
    assert expected_score(-1e308, 1e308) == 0.0
    assert expected_score(math.inf, 0.0) == 1.0
    assert math.isnan(expected_score(math.nan, 0.0))
    assert elo_update(1200.0, 1000.0, 1.0, k=0.0) == (1200.0, 1000.0)


def test_cohens_kappa_empty_single_and_mismatched():
    from app.calibration import cohens_kappa

    assert cohens_kappa([], []) is None
    assert cohens_kappa(["a"], ["a", "b"]) is None
    assert cohens_kappa(["a"], ["a"]) == 1.0
    assert cohens_kappa(["a", "b"], ["a", "b"]) == 1.0


def test_points_glb_single_point_and_max_points_one():
    from app.points_convert import PointsConvertError, array_to_glb

    one = _decode_points(array_to_glb(np.array([[1.0, 2.0, 3.0]])))
    assert one.tolist() == [[1.0, 2.0, 3.0]]
    sub = _decode_points(array_to_glb(np.array([[0.0, 0, 0], [5.0, 5, 5]]), max_points=1))
    assert sub.shape == (1, 3) and sub.tolist()[0] in ([0.0, 0, 0], [5.0, 5, 5])
    for bad in (0, -1):
        with pytest.raises(PointsConvertError, match="max_points must be >= 1"):
            array_to_glb(np.array([[0.0, 0, 0]]), max_points=bad)
    with pytest.raises(PointsConvertError, match="no vertices"):
        array_to_glb(np.empty((0, 3)))
