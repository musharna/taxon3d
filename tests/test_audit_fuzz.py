"""Fuzz audit (2026-12-15): Hypothesis and seeded-input tests for the parsers and decoders of
external input that `tests/test_property_fuzz.py` and `tests/test_malformed_external_inputs.py`
do not already reach.

Covered here: integer ids taken from a URL or a JSON body, the `/api/submit` `meta` field, an
output's stored `meta_json` as the vote pool and the ballot read it, the image-to-3D provider
transports (fal, Replicate, Tripo, NVS) and their retry loop, the NVS contact-sheet de-tiler, the
OpenRouter completion readers, the recon-scorer client, and small decoders (script extraction,
traceback lines, A/B answers, image sniffing, content types, client IPs, the test-DB guard).

Every test asserts an exact value or an exact exception type and carries a positive control, so
a change that refuses everything cannot pass. Each bug this pass found is a minimal reproduction
marked `xfail(strict=True)`: when the bug is fixed the test XPASSes, which fails the run, and
the marker comes off. Master fixed four of them while this file was in review (the over-long
`meta` integer, non-object `meta_json` in `untextured_flag`, fal's missing `response_url`, and
non-object manifest entries) and bounded the admin routes' ids; those tests now pin the fix.

Nothing here reaches the network, a subprocess, Blender or a GPU: provider and scorer HTTP goes
through `httpx.MockTransport`, the OpenRouter `post` is a stand-in, and `time.sleep` is
recorded rather than slept. Hypothesis runs derandomized with no example database.
"""

from __future__ import annotations

import io
import json
import math
import uuid
from types import SimpleNamespace as NS

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from PIL import Image

from app import agentic, benchmarks, commission, config, image3d, integrity, recon_client
from app.database import SessionLocal, init_db
from app.dgen_ab import _parse_ab
from app.image3d import Image3DError
from app.ingest import IngestError
from app.main import _client_ip, app
from app.mesh_compress import parse_node_major
from app.models import Category, Generator, ModelOutput, Task
from app.reference_qa import _sniff_media_type
from app.routes.research import _parse_meta
from app.routes.vote import _arena_lod_url
from app.service import _split_provider
from app.sourcing import untextured_flag
from app.storage import _CONTENT_TYPES, content_type_for
from tests.factories import overall_criterion


def setup_module(_module):
    init_db()


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(300)
SLOW = _settings(40)

# Arbitrary JSON, as a malformed provider body or a corrupt stored row can carry.
_leaf = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-3, 70),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=6),
)


def _json(keys: list[str]):
    return st.recursive(
        _leaf,
        lambda inner: st.one_of(
            st.lists(inner, max_size=3),
            st.dictionaries(
                st.one_of(st.sampled_from(keys), st.text(max_size=4)), inner, max_size=4
            ),
        ),
        max_leaves=12,
    )


# ============================================================ 1. integer ids from a request

# One past the largest SQLite INTEGER (a signed 64-bit value). FastAPI and pydantic accept any
# Python int for an `int` parameter, so unless a route bounds it this reaches `db.get` unchanged.
_TOO_BIG = 2**63
# The largest Postgres INTEGER id, the range the admin routes now accept, and one no test row has.
_ABSENT = 2**31 - 1


def _id_requests(n: int) -> dict[str, tuple[str, str, dict]]:
    """Each route that takes an integer id from the client, sent id `n`."""
    tok = {"X-Admin-Token": config.ADMIN_TOKEN}
    glb = {"file": ("x.glb", b"glTF", "model/gltf-binary")}
    return {
        "vote": ("POST", "/api/vote", {"json": {"comparison_id": n, "winner": "a"}}),
        "kvote": ("POST", "/api/kvote", {"json": {"ballot_id": n}}),
        "media": ("GET", f"/media/o/{n}.glb", {}),
        "media_lod": ("GET", f"/media/o/{n}.lod.glb", {}),
        "trait": ("GET", f"/trait/{n}", {}),
        "submit": (
            "POST",
            "/api/submit",
            {"data": {"task_id": str(n), "generator_slug": "fuzz-gen"}, "files": glb},
        ),
        "api_outputs": (
            "POST",
            "/api/outputs",
            {
                "data": {"task_id": str(n), "generator_slug": "fuzz-gen"},
                "files": glb,
                "headers": tok,
            },
        ),
        "admin_hide": ("POST", f"/admin/outputs/{n}/hide", {"data": {"token": config.ADMIN_TOKEN}}),
    }


# What each route answers for an id it has no row for: the answer an out-of-range id should get.
_NOT_FOUND = {
    "vote": (404, "Unknown comparison"),
    "kvote": (404, "Unknown ballot"),
    "media": (404, "Unknown output"),
    "media_lod": (404, "Unknown output"),
    "trait": (404, "Unknown output"),
    "submit": (400, f"Unknown task_id {_ABSENT}."),
    "api_outputs": (400, None),  # ingest refuses the 4-byte file before looking the task up
    "admin_hide": (404, "Unknown output"),
}


def _send(route: str, n: int):
    integrity.reset_rate_limits()
    method, url, kw = _id_requests(n)[route]
    return TestClient(app, raise_server_exceptions=False).request(method, url, **kw)


@pytest.mark.parametrize("route", sorted(_NOT_FOUND))
def test_an_id_no_row_has_is_a_client_error(route):
    """Positive control for the tests below: the largest storable id is answered as unknown."""
    r = _send(route, _ABSENT)
    status, detail = _NOT_FOUND[route]
    assert r.status_code == status, r.text[:300]
    if detail is not None:
        assert r.json()["detail"] == detail


def test_an_admin_route_refuses_an_id_past_the_integer_column_with_a_422():
    """Admin path ids are bounded to a Postgres INTEGER, so FastAPI refuses before the handler."""
    r = _send("admin_hide", _TOO_BIG)
    assert r.status_code == 422, r.text[:300]
    assert [(e["loc"], e["type"]) for e in r.json()["detail"]] == [
        (["path", "output_id"], "less_than_equal")
    ]


_UNBOUNDED = pytest.mark.xfail(
    strict=True,
    reason="an integer id >= 2**63 reaches db.get unchecked; SQLite raises OverflowError -> 500",
)
# Routes that still hand an out-of-range id to db.get. vote, kvote, media and media_lod now
# answer it as unknown (app/routes/vote.py `_get_by_request_id`), and api_outputs does too
# (app/ingest.py `_id_fits`), so those run as ordinary regression tests.
_STILL_UNBOUNDED = {"submit", "trait"}


@pytest.mark.parametrize(
    "route",
    [
        pytest.param(r, marks=_UNBOUNDED) if r in _STILL_UNBOUNDED else r
        for r in sorted(_NOT_FOUND)
        if r != "admin_hide"
    ],
)
def test_an_id_past_the_integer_column_is_a_client_error_not_a_500(route):
    r = _send(route, _TOO_BIG)
    assert r.status_code < 500, f"{route}: {r.status_code} {r.text[:200]}"


# ============================================================ 2. /api/submit `meta`


def _meta_status(meta: str) -> int | dict:
    try:
        return _parse_meta(meta)
    except HTTPException as e:
        return e.status_code


def _has_non_finite(value) -> bool:
    """Whether `value` holds an Infinity anywhere. json.dumps writes one, but it is not JSON, and
    `_parse_meta` refuses it with a 400 (`_servable_json` dumps with allow_nan=False) because the
    reply that echoes the meta back could not be served."""
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, list):
        return any(_has_non_finite(v) for v in value)
    if isinstance(value, dict):
        return any(_has_non_finite(v) for v in value.values())
    return False


@FAST
@given(
    st.recursive(
        st.one_of(
            st.none(),
            st.booleans(),
            st.integers(-(10**300), 10**300),
            st.floats(allow_nan=False),
            st.text(max_size=8),
        ),
        lambda inner: st.one_of(
            st.lists(inner, max_size=3), st.dictionaries(st.text(max_size=5), inner, max_size=3)
        ),
        max_leaves=10,
    )
)
# Pinned, not left to the generator: Hypothesis seeds its draws with constants it finds in the
# code under test, so whether a run draws an Infinity changes when unrelated app code does.
@example({"": float("inf")})
@example({"n": [1, -float("inf")]})
@example({"n": 1.5e308})  # positive control: the largest floats are finite and round-trip
def test_meta_parses_to_exactly_the_object_sent_or_is_a_400(value):
    got = _meta_status(json.dumps(value))
    if value is None:
        assert got == {}
    elif isinstance(value, dict) and not _has_non_finite(value):
        assert got == value
    else:
        assert got == 400


@FAST
@given(st.text(max_size=40))
def test_meta_text_is_an_object_or_a_400(text):
    got = _meta_status(text)
    assert got == 400 or isinstance(got, dict)


def test_meta_with_an_over_long_integer_is_a_400():
    """json raises a plain ValueError (not JSONDecodeError) past Python's 4300-digit limit."""
    meta = '{"n": ' + "9" * 4301 + "}"
    with pytest.raises(HTTPException) as exc:
        _parse_meta(meta)
    assert exc.value.status_code == 400
    assert exc.value.detail.startswith("meta must be valid JSON: Exceeds the limit (4300 digits)")


def test_meta_at_the_integer_digit_limit_still_parses():
    """Positive control for the test above: 4300 digits is within Python's limit."""
    assert _parse_meta('{"n": ' + "9" * 4300 + "}") == {"n": int("9" * 4300)}


def test_submit_route_refuses_an_over_long_integer_meta_with_a_400():
    integrity.reset_rate_limits()
    r = TestClient(app, raise_server_exceptions=False).post(
        "/api/submit",
        data={
            "task_id": str(_ABSENT),
            "generator_slug": "fuzz-gen",
            "meta": '{"n": ' + "9" * 4301 + "}",
        },
        files={"file": ("x.glb", b"glTF", "model/gltf-binary")},
    )
    assert r.status_code == 400, r.text[:200]
    assert r.json()["detail"].startswith("meta must be valid JSON: ")


def test_submit_route_reads_a_valid_meta_then_checks_the_task():
    """Positive control: a valid meta gets past the parser to the task lookup (nothing stored)."""
    integrity.reset_rate_limits()
    r = TestClient(app, raise_server_exceptions=False).post(
        "/api/submit",
        data={"task_id": str(_ABSENT), "generator_slug": "fuzz-gen", "meta": '{"n": 1}'},
        files={"file": ("x.glb", b"glTF", "model/gltf-binary")},
    )
    assert (r.status_code, r.json()["detail"]) == (400, f"Unknown task_id {_ABSENT}.")


# ============================================================ 3. stored meta_json readers

_META_KEYS = ["untextured", "lod", "input_image", "variant"]


@FAST
@given(_json(_META_KEYS).filter(lambda v: isinstance(v, dict)))
def test_untextured_flag_reads_any_object_meta_as_its_truthiness(meta):
    o = NS(id=1, meta_json=json.dumps(meta))
    assert untextured_flag(o) is bool(meta.get("untextured"))


def test_untextured_flag_scopes_an_unparseable_row_to_none():
    """Positive control: the documented batch contract for text that is not JSON."""
    assert untextured_flag(NS(id=7, meta_json='{"untextured": tru')) is None
    assert untextured_flag(NS(id=8, meta_json='{"untextured": true}')) is True
    assert untextured_flag(NS(id=9, meta_json="")) is False


@pytest.mark.parametrize("meta_json", ["null", "[]", "3", '"x"'])
def test_untextured_flag_scopes_a_non_object_row_to_none(meta_json):
    """JSON that parses to a non-object is as unreadable as JSON that does not parse: the batch
    wrapper scopes it to the row instead of letting AttributeError abort the whole pass."""
    assert untextured_flag(NS(id=1, meta_json=meta_json)) is None


def _output_with_meta(db, meta_json: str) -> int:
    r = uuid.uuid4().hex[:10]
    c = Category(slug=f"c-fuzz-{r}", name="Plants")
    g = Generator(slug=f"g-fuzz-{r}", name=f"G fuzz {r}", kind="model")
    db.add_all([c, g])
    db.flush()
    t = Task(category_id=c.id, title=f"t-fuzz-{r}", prompt="p")
    db.add(t)
    db.flush()
    o = ModelOutput(
        task_id=t.id,
        generator_id=g.id,
        asset_path=f"seed/{r}.glb",
        asset_format="glb",
        source="bio3d-arena",
        meta_json=meta_json,
    )
    db.add(o)
    db.commit()
    return o.id


def _leaderboard_status(meta_json: str) -> tuple[int, int]:
    with SessionLocal() as db:
        overall_criterion(db)
        oid = _output_with_meta(db, meta_json)
    try:
        integrity.reset_rate_limits()
        client = TestClient(app, raise_server_exceptions=False)
        return client.get("/leaderboard").status_code, client.get("/api/leaderboard").status_code
    finally:  # never leave the row behind for another module's leaderboard
        with SessionLocal() as db:
            db.get(ModelOutput, oid).meta_json = "{}"
            db.commit()


def test_leaderboard_renders_beside_an_output_with_object_meta():
    """Positive control for the test below."""
    assert _leaderboard_status('{"untextured": false}') == (200, 200)


def test_leaderboard_renders_beside_an_output_with_null_meta():
    assert _leaderboard_status("null") == (200, 200)


@FAST
@given(_json(_META_KEYS).filter(lambda v: isinstance(v, dict) or v is None))
def test_arena_lod_url_follows_the_lod_flag(meta):
    o = NS(id=42, asset_format="glb", meta_json=json.dumps(meta))
    want = "/media/o/42.lod.glb" if (meta or {}).get("lod") else None
    assert _arena_lod_url(o) == want


def test_arena_lod_url_reads_unparseable_meta_as_no_lod():
    """Positive control: the docstring's contract for text that does not parse."""
    assert _arena_lod_url(NS(id=1, asset_format="glb", meta_json="{lod")) is None
    assert (
        _arena_lod_url(NS(id=1, asset_format="glb", meta_json='{"lod": 1}')) == "/media/o/1.lod.glb"
    )
    assert _arena_lod_url(NS(id=1, asset_format="ply", meta_json='{"lod": 1}')) is None


@pytest.mark.parametrize("meta_json", ["[1]", "3", '"lod"'])
def test_arena_lod_url_reads_non_object_meta_as_no_lod(meta_json):
    assert _arena_lod_url(NS(id=1, asset_format="glb", meta_json=meta_json)) is None


# ============================================================ 4. provider transports


def _client(*bodies):
    """An httpx.Client whose n-th request is answered 200 with the n-th body (JSON or bytes)."""
    queue = list(bodies)

    def handler(request: httpx.Request) -> httpx.Response:
        body = queue.pop(0) if queue else {"status": "IN_QUEUE"}
        if isinstance(body, bytes):
            return httpx.Response(200, content=body, request=request)
        return httpx.Response(200, content=json.dumps(body).encode(), request=request)

    return httpx.Client(transport=httpx.MockTransport(handler))


_REPLICATE_MODEL = {
    "latest_version": {
        "id": "v1",
        "openapi_schema": {"components": {"schemas": {"Input": {"properties": {"image": {}}}}}},
    }
}
_FAL_HANDLE = {"status_url": "https://q/status", "response_url": "https://q/response"}
_REPLICATE_HANDLE = {"urls": {"get": "https://r/prediction"}}


def _poll_fal(status_body, result_body=None, handle=_FAL_HANDLE):
    t = image3d.FalTransport(_client(handle, status_body, result_body or {}))
    return t.poll(t.submit(b"\xff\xd8\xff", "m", "k"), "k")


def _poll_replicate(body):
    t = image3d.ReplicateTransport(_client(_REPLICATE_MODEL, _REPLICATE_HANDLE, body))
    return t.poll(t.submit(b"\xff\xd8\xff", "m", "k"), "k")


def _poll_nvs(body, *images):
    t = image3d.NvsReplicateTransport(_client(_REPLICATE_MODEL, _REPLICATE_HANDLE, body, *images))
    return t.poll(t.submit(b"\xff\xd8\xff", "m", "k"), "k")


def test_transports_read_a_well_formed_success_exactly():
    """Positive control for the fuzz and xfails below."""
    assert _poll_fal({"status": "COMPLETED"}, {"model_mesh": {"url": "https://x/m.glb"}}) == (
        "COMPLETED",
        "https://x/m.glb",
    )
    assert _poll_fal({"status": "IN_PROGRESS"}) == ("IN_PROGRESS", None)
    assert _poll_replicate({"status": "succeeded", "output": ["a", "https://x/m.glb"]}) == (
        "succeeded",
        "https://x/m.glb",
    )
    assert _poll_replicate({"status": "succeeded", "output": {"glb": "u"}}) == ("succeeded", "u")
    assert _poll_nvs({"status": "succeeded", "output": "https://x/s.png"}, b"PNG!") == (
        "succeeded",
        [b"PNG!"],
    )
    tripo = image3d.TripoTransport(
        _client(
            {"code": 0, "data": {"image_token": "tok"}},
            {"code": 0, "data": {"task_id": "t1"}},
            {"code": 0, "data": {"status": "success", "output": {"model": "https://x/m.glb"}}},
        )
    )
    assert tripo.create_task(tripo.upload(b"x", "k"), "k") == "t1"
    assert tripo.poll("t1", "k") == ("success", "https://x/m.glb")


_STATUS = st.one_of(
    st.sampled_from(["COMPLETED", "succeeded", "success", "IN_PROGRESS", "failed", ""]),
    st.text(max_size=6),
)
_PROVIDER_KEYS = ["model_mesh", "model_glb", "mesh", "url", "output", "glb", "model_file"]


@FAST
@given(_STATUS, _json(_PROVIDER_KEYS).filter(lambda v: isinstance(v, dict)))
def test_fal_poll_answers_status_and_a_url_or_none(status, result):
    got_status, url = _poll_fal({"status": status}, result)
    assert got_status == status
    if status.lower() not in image3d._SUCCESS:
        assert url is None


@FAST
@given(_STATUS, _json(_PROVIDER_KEYS))
def test_replicate_poll_answers_status_and_a_url_or_none(status, output):
    got_status, url = _poll_replicate({"status": status, "output": output})
    assert got_status == status
    if status.lower() not in image3d._SUCCESS:
        assert url is None
    elif isinstance(output, str):
        assert url == output


@FAST
@given(
    st.dictionaries(
        st.sampled_from(["code", "message", "data"]), _json(["code", "message", "data"])
    )
)
def test_tripo_envelope_answers_its_data_or_raises_image3derror(body):
    resp = httpx.Response(200, json=body, request=httpx.Request("GET", "https://t"))
    try:
        data = image3d._ok(resp)
    except Image3DError as e:
        assert body.get("code") != 0
        assert str(e) == f"tripo error {body.get('code')}: {body.get('message')}"
        return
    except KeyError:
        assert body.get("code") == 0 and "data" not in body
        return
    assert body.get("code") == 0 and data == body["data"]


def test_fal_poll_without_a_status_url_is_an_image3derror():
    """Positive control: the guard the transport has for a malformed submit handle."""
    with pytest.raises(Image3DError, match="^fal: no status_url in submit response$"):
        _poll_fal({"status": "COMPLETED"}, handle={"response_url": "https://q/r"})


def test_fal_poll_without_a_response_url_is_an_image3derror():
    with pytest.raises(
        Image3DError, match="^fal: job COMPLETED but no response_url in submit response$"
    ):
        _poll_fal({"status": "COMPLETED"}, handle={"status_url": "https://q/s"})
    # an unfinished job never needs the response_url, so its absence is not yet an error
    assert _poll_fal({"status": "IN_PROGRESS"}, handle={"status_url": "https://q/s"}) == (
        "IN_PROGRESS",
        None,
    )


@pytest.mark.xfail(
    strict=True,
    reason="the fal, Replicate and NVS pollers call .lower() on the body's status, so a null "
    "status raises AttributeError (generate_* already reads a None status as pending)",
)
@pytest.mark.parametrize(
    "poll", [_poll_fal, _poll_replicate, _poll_nvs], ids=["fal", "replicate", "nvs"]
)
def test_a_null_status_reads_as_not_finished(poll):
    status, out = poll({"status": None})
    assert status in (None, "") and out is None


# ------------------------------------------------------------ Retry-After


@FAST
@given(st.text(max_size=10), st.sampled_from([429, 500, 502, 503, 504]))
def test_retry_after_waits_are_bounded_and_read_only_ascii_digits(header, code):
    sleeps: list[float] = []
    real_sleep = image3d.time.sleep
    image3d.time.sleep = sleeps.append
    try:
        replies = iter([NS(status_code=code, headers={"Retry-After": header}), NS(status_code=200)])
        assert image3d._send_with_retry(lambda: next(replies)).status_code == 200
    finally:
        image3d.time.sleep = real_sleep
    want = min(float(header), 60.0) if header.isascii() and header.isdigit() else 2.0
    assert sleeps == [want]


def test_retry_after_positive_control():
    sleeps: list[float] = []
    real_sleep = image3d.time.sleep
    image3d.time.sleep = sleeps.append
    try:
        replies = iter(
            [
                NS(status_code=429, headers={"Retry-After": "7"}),
                NS(status_code=503, headers={"Retry-After": "99999"}),
                NS(status_code=502, headers={"Retry-After": "²"}),
                NS(status_code=201),
            ]
        )
        assert image3d._send_with_retry(lambda: next(replies)).status_code == 201
    finally:
        image3d.time.sleep = real_sleep
    assert sleeps == [7.0, 60.0, 8.0]


# ------------------------------------------------------------ NVS contact sheet


def _png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 200, 30)).save(buf, "PNG")
    return buf.getvalue()


@SLOW
@given(st.integers(1, 4), st.integers(1, 4), st.integers(1, 16))
def test_a_sheet_detiles_into_exactly_n_views_of_one_tile_each(cols, rows, n_views):
    sheet = _png(cols * 8, rows * 6)
    try:
        views = image3d._normalize_views([sheet], n_views, (cols, rows))
    except Image3DError as e:
        assert cols * rows < n_views
        assert str(e) == f"NVS sheet de-tiled to {cols * rows} < {n_views}"
        return
    if n_views == 1:
        assert views == [sheet]  # one output already satisfies one view
        return
    assert len(views) == n_views
    assert {Image.open(io.BytesIO(v)).size for v in views} == {(8, 6)}


@pytest.mark.xfail(
    strict=True,
    reason="_normalize_views lets PIL's UnidentifiedImageError escape for a single provider "
    "output that is not an image, where every other bad NVS output is an Image3DError",
)
def test_an_undecodable_sheet_is_an_image3derror():
    with pytest.raises(Image3DError):
        image3d._normalize_views([b"<html>Service Unavailable</html>"], 6, (2, 3))


# ============================================================ 5. OpenRouter completion readers

_COMPLETERS = {
    "openrouter": lambda post, sleep: commission.openrouter_complete(
        post, "m", "p", api_key="k", sleep_fn=sleep
    ),
    "vision": lambda post, sleep: agentic.vision_complete(
        post, "m", "p", b"\x89PNG", api_key="k", sleep_fn=sleep
    ),
}


def _post_answering(body):
    calls: list[dict] = []

    def post(url, **kw):
        calls.append({"url": url, **kw})
        raw = json.dumps(body).encode()
        return httpx.Response(200, content=raw, request=httpx.Request("POST", url))

    return post, calls


@FAST
@given(st.sampled_from(sorted(_COMPLETERS)), st.text(max_size=30))
def test_a_well_formed_completion_returns_its_content_once(which, content):
    post, calls = _post_answering({"choices": [{"message": {"content": content}}]})
    sleeps: list[float] = []
    assert _COMPLETERS[which](post, sleeps.append) == content
    assert len(calls) == 1 and sleeps == []
    assert calls[0]["headers"] == {"Authorization": "Bearer k"}


@SLOW
@given(
    st.sampled_from(sorted(_COMPLETERS)),
    _json(["choices", "message", "content"]).filter(
        lambda b: (
            not (
                isinstance(b, dict)
                and isinstance(b.get("choices"), list)
                and b["choices"]
                and isinstance(b["choices"][0], dict)
                and isinstance(b["choices"][0].get("message"), dict)
                and "content" in b["choices"][0]["message"]
            )
        )
    ),
)
def test_a_malformed_completion_is_retried_three_times_then_reraised(which, body):
    post, calls = _post_answering(body)
    sleeps: list[float] = []
    with pytest.raises((KeyError, IndexError, TypeError)):
        _COMPLETERS[which](post, sleeps.append)
    assert len(calls) == 3 and sleeps == [1, 2]


@FAST
@given(st.text(max_size=60), st.sampled_from(["```python\n", "```\n", "```python  \n"]))
def test_extract_script_returns_a_closed_fence_body_stripped(body, fence):
    if "```" in body:
        return
    text = f"Here you go:\n{fence}{body}```\ntrailing prose"
    assert commission.extract_script(text) == body.strip()


@FAST
@given(st.text(max_size=80))
def test_extract_script_is_total_and_never_keeps_an_opening_fence_line(text):
    out = commission.extract_script(text)
    assert isinstance(out, str)
    assert not out.startswith("```python\n")


def test_extract_script_positive_control():
    assert commission.extract_script("```python\nimport bpy\n```") == "import bpy"
    assert commission.extract_script("```python\nimport bpy\nx = 1") == "import bpy\nx = 1"
    assert commission.extract_script("  import bpy  ") == "import bpy"
    assert commission.extract_script("") == ""


@FAST
@given(st.text(max_size=120))
def test_final_exception_line_is_one_of_the_non_sentinel_lines(error):
    out = commission._final_exception_line(error)
    lines = [ln.strip() for ln in error.splitlines() if ln.strip()]
    real = [ln for ln in lines if "@@BIO3D_MODEL_ERROR@@" not in ln]
    assert out == "" if not real else out in real


def test_final_exception_line_positive_control():
    tb = (
        "Traceback (most recent call last):\n"
        '  File "x.py", line 3\n'
        "AttributeError: 'NoneType' object has no attribute 'data'\n"
        "@@BIO3D_MODEL_ERROR@@ RuntimeError: wrapped\n"
    )
    assert commission._final_exception_line(tb) == (
        "AttributeError: 'NoneType' object has no attribute 'data'"
    )


@FAST
@given(st.one_of(st.none(), st.text(max_size=30)))
def test_parse_ab_answers_a_b_or_none(text):
    got = _parse_ab(text)
    assert got in ("A", "B", None)
    if got is not None:
        assert got in (text or "").upper()


def test_parse_ab_positive_control():
    assert [_parse_ab(t) for t in ["a", " B.", "I pick model A.", "neither", None, ""]] == [
        "A",
        "B",
        "A",
        None,
        None,
        None,
    ]


# ============================================================ 6. recon scorer client


def _scorer(monkeypatch, handler):
    def post(url, **kw):
        with httpx.Client(transport=httpx.MockTransport(handler)) as c:
            return c.post(url, **kw)

    monkeypatch.setattr(recon_client.httpx, "post", post)


@pytest.mark.parametrize("status", [400, 404, 500, 503])
def test_a_scorer_http_failure_is_a_scorererror(monkeypatch, status):
    _scorer(monkeypatch, lambda r: httpx.Response(status, json={"detail": "x"}))
    with pytest.raises(recon_client.ScorerError, match=r"^recon scorer at http://s: "):
        recon_client.score_output(b"glb", "zea_mays", base_url="http://s")
    with pytest.raises(recon_client.ScorerError, match=r"^structure scorer at http://s: "):
        recon_client.score_structure({"species": "x"}, base_url="http://s")


def test_an_unreachable_scorer_is_a_scorererror(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    _scorer(monkeypatch, refuse)
    with pytest.raises(recon_client.ScorerError, match="refused"):
        recon_client.score_output(b"glb", "zea_mays", base_url="http://s")


def test_the_scorer_request_and_answer_are_passed_through_exactly(monkeypatch):
    """Positive control: raw GLB body, query params, and the JSON card returned verbatim."""
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"task_id": "zea_mays", "metrics": {"f": 0.5}})

    _scorer(monkeypatch, handler)
    card = recon_client.score_output(b"GLB!", "zea_mays", base_url="http://s", scale_cm=2.0)
    assert card == {"task_id": "zea_mays", "metrics": {"f": 0.5}}
    assert seen[0].content == b"GLB!"
    assert dict(seen[0].url.params) == {
        "task_id": "zea_mays",
        "n_points": "30000",
        "tau": "0.05",
        "scale_cm": "2.0",
    }


# ============================================================ 7. small decoders


@FAST
@given(st.binary(max_size=16))
def test_sniff_media_type_follows_the_magic_bytes(data):
    got = _sniff_media_type(data)
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        assert got == "image/png"
    elif data.startswith((b"GIF87a", b"GIF89a")):
        assert got == "image/gif"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        assert got == "image/webp"
    else:
        assert got == "image/jpeg"


@FAST
@given(st.binary(max_size=24))
def test_data_uri_round_trips_the_bytes(data):
    import base64

    uri = image3d._data_uri(data)
    head, b64 = uri.split(",", 1)
    assert base64.b64decode(b64) == data
    assert head == (
        "data:image/png;base64" if data[:8] == b"\x89PNG\r\n\x1a\n" else "data:image/jpeg;base64"
    )


@FAST
@given(st.text(max_size=12), st.text(alphabet="abcdefghijklmnopqrstuvwxyz", max_size=5))
def test_content_type_for_ignores_the_extension_case_and_the_directory(stem, ext):
    path = f"{stem}.{ext}"
    got = content_type_for(path)
    assert got == content_type_for(f"dir/x.{ext.upper()}")
    assert got in {*_CONTENT_TYPES.values(), "application/octet-stream"}


def test_content_type_for_positive_control():
    assert content_type_for("a/b.GLB") == "model/gltf-binary"
    assert content_type_for("x.png") == "image/png"
    assert content_type_for("noext") == "application/octet-stream"


@FAST
@given(st.one_of(st.none(), st.text(max_size=12)))
def test_parse_node_major_reads_only_a_leading_version(raw):
    got = parse_node_major(raw)
    assert got is None or (isinstance(got, int) and got >= 0)


def test_parse_node_major_positive_control():
    assert [parse_node_major(r) for r in ["v20.11.1\n", "18.0.0", "node", "", None, "v.1"]] == [
        20,
        18,
        None,
        None,
        None,
        None,
    ]


@FAST
@given(st.text(max_size=12), st.text(min_size=1, max_size=8), st.sampled_from(["api:", "recon:"]))
def test_split_provider_round_trips_the_display_name(name, provider, prefix):
    full = f"{name} ({provider})"
    base, prov = _split_provider(full, prefix + "x")
    if prov is None:
        assert base == full
    else:
        assert f"{base} ({prov})" == full


def test_split_provider_positive_control():
    assert _split_provider("TRELLIS (fal)", "api:trellis") == ("TRELLIS", "fal")
    assert _split_provider("Plant3D (Salk)", "plant3d") == ("Plant3D (Salk)", None)
    assert _split_provider("(fal)", "api:x") == ("(fal)", None)


_HEADER = st.text(alphabet=st.characters(min_codepoint=0x20, max_codepoint=0x7E), max_size=16)


@FAST
@given(
    st.fixed_dictionaries(
        {},
        optional={
            "cf-connecting-ip": _HEADER,
            "fly-client-ip": _HEADER,
            "x-forwarded-for": _HEADER,
        },
    ),
    st.booleans(),
    st.booleans(),
    st.booleans(),
)
def test_client_ip_reads_only_the_headers_it_is_told_to_trust(headers, cf, fly, xff):
    saved = (config.BEHIND_CLOUDFLARE, config.TRUST_FLY_CLIENT_IP, config.TRUST_FORWARDED_FOR)
    config.BEHIND_CLOUDFLARE, config.TRUST_FLY_CLIENT_IP, config.TRUST_FORWARDED_FOR = cf, fly, xff
    try:
        got = _client_ip(NS(headers=headers, client=NS(host="203.0.113.9")))
    finally:
        config.BEHIND_CLOUDFLARE, config.TRUST_FLY_CLIENT_IP, config.TRUST_FORWARDED_FOR = saved
    candidates = ["203.0.113.9"]
    if cf and headers.get("cf-connecting-ip", "").strip():
        candidates.append(headers["cf-connecting-ip"].strip())
    if fly and headers.get("fly-client-ip", "").strip():
        candidates.append(headers["fly-client-ip"].strip())
    if xff and headers.get("x-forwarded-for", "").strip():
        candidates.append(headers["x-forwarded-for"].split(",")[0].strip())
    assert got in candidates
    if not (cf or fly or xff):
        assert got == "203.0.113.9"  # no trusted edge: a header is never believed


def test_client_ip_positive_control(monkeypatch):
    monkeypatch.setattr(config, "BEHIND_CLOUDFLARE", True)
    monkeypatch.setattr(config, "TRUST_FLY_CLIENT_IP", True)
    monkeypatch.setattr(config, "TRUST_FORWARDED_FOR", True)
    req = NS(
        headers={
            "cf-connecting-ip": " 1.1.1.1 ",
            "fly-client-ip": "2.2.2.2",
            "x-forwarded-for": "3.3.3.3",
        },
        client=NS(host="9.9.9.9"),
    )
    assert _client_ip(req) == "1.1.1.1"
    monkeypatch.setattr(config, "BEHIND_CLOUDFLARE", False)
    assert _client_ip(req) == "2.2.2.2"
    monkeypatch.setattr(config, "TRUST_FLY_CLIENT_IP", False)
    assert _client_ip(req) == "3.3.3.3"


@FAST
@given(
    st.one_of(
        st.none(),
        st.text(max_size=30),
        st.lists(
            st.sampled_from(
                ["/", "_", "-", ".", "test", "tests", "late", "con", ":memory:", "x", "/tmp/"]
            ),
            max_size=6,
        ).map("".join),
    )
)
def test_the_conftest_db_guard_agrees_with_the_unit_tested_one(value):
    """conftest inlines a copy of config.is_safe_test_db_target (it must run before app import)
    and says the logic is unit-tested through the app copy; the two must agree on every input."""
    import conftest

    assert conftest._is_safe_test_db_target(value) is config.is_safe_test_db_target(value)


# ============================================================ 8. benchmark manifest


def _manifest(tmp_path, doc) -> "pathlib.Path":  # noqa: F821 - annotation only
    p = tmp_path / "manifest.json"
    p.write_text(doc if isinstance(doc, str) else json.dumps(doc))
    return p


_ENTRY = {f: "v" for f in benchmarks.REQUIRED_FIELDS}


def test_load_manifest_positive_control(tmp_path):
    assert benchmarks.load_manifest(_manifest(tmp_path, [_ENTRY])) == [_ENTRY]
    with pytest.raises(IngestError, match=r"^Manifest entry 0 missing fields: \['format'\]$"):
        benchmarks.load_manifest(_manifest(tmp_path, [{k: "v" for k in _ENTRY if k != "format"}]))
    with pytest.raises(IngestError, match="^Manifest must be a JSON list of entries.$"):
        benchmarks.load_manifest(_manifest(tmp_path, {"entries": []}))


@pytest.mark.parametrize(
    "entry,kind", [(" ".join(benchmarks.REQUIRED_FIELDS), "str"), (5, "int")], ids=["str", "int"]
)
def test_load_manifest_refuses_an_entry_that_is_not_an_object(tmp_path, entry, kind):
    """A string naming every field used to pass `f in entry`, and a number raised TypeError."""
    with pytest.raises(IngestError, match=rf"^Manifest entry 0 is a {kind}, not an object\.$"):
        benchmarks.load_manifest(_manifest(tmp_path, [entry]))
