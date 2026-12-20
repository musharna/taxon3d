"""Tests for app/client.py, the Python client generator pipelines use to register outputs.

Every request goes to an `httpx.MockTransport` (or, in the one end-to-end test, to the app
in-process through TestClient), so nothing here opens a socket. Each test pins one part of the
contract the server side expects: the URL, method, headers and body of every call, what the
client returns, and that a non-2xx answer raises `httpx.HTTPStatusError`.
"""

from __future__ import annotations

import json
import math
import tempfile
import urllib.parse
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path

import httpx
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.client import Taxon3DClient

BASE = "http://taxon3d.test"


def _client(handler, token: str | None = "tok", base: str = BASE) -> Taxon3DClient:
    """A client whose every request goes to `handler` instead of the network."""
    c = Taxon3DClient(base, admin_token=token)
    c._http.close()
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


class _Recorder:
    """A MockTransport handler that records each request and answers with a fixed response."""

    def __init__(self, status: int = 200, body=None, headers: dict | None = None):
        self.status = status
        self.body = {} if body is None else body
        self.headers = headers or {}
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        return httpx.Response(self.status, json=self.body, headers=self.headers)

    @property
    def only(self) -> httpx.Request:
        assert len(self.requests) == 1, self.requests
        return self.requests[0]


def _multipart(request: httpx.Request) -> dict[str, tuple[str | None, str, bytes]]:
    """The multipart body as {field: (filename, content type, payload)}."""
    raw = (
        b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n" + request.content
    )
    msg = BytesParser(policy=HTTP).parsebytes(raw)
    out = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        out[name] = (part.get_filename(), part.get_content_type(), part.get_payload(decode=True))
    return out


def _glb(tmp_path: Path, name: str = "out.glb", data: bytes = b"glTF-bytes") -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


# ------------------------------------------------- regression: non-finite floats in meta


@pytest.mark.parametrize(
    "meta",
    [
        {"seed": math.nan},
        {"scale": math.inf},
        {"scale": -math.inf},
        {"nested": {"params": [1.0, math.nan]}},
    ],
)
def test_register_output_refuses_non_finite_meta_before_uploading(tmp_path, meta):
    """`json.dumps` writes NaN/Infinity as bare `NaN`/`Infinity`, which is not JSON. The server's
    `json.loads` accepted it, stored the output, then failed to encode the response: a 500 with
    the row already committed, and every later re-register of the same asset (a dedup hit, which
    echoes the stored meta) a 500 too. The client now refuses it, and sends nothing."""
    rec = _Recorder()
    c = _client(rec)
    with pytest.raises(ValueError, match="not JSON compliant"):
        c.register_output(1, "gen", _glb(tmp_path), meta=meta)
    assert rec.requests == []


def test_register_output_sends_finite_float_meta_unchanged(tmp_path):
    """Positive control: finite floats, including tiny, huge and negative ones, go through."""
    meta = {"seed": 7, "scale": 1e308, "tiny": 5e-324, "neg": -2.5, "params": [0.0, -0.0]}
    rec = _Recorder(body={"id": 3, "created": True})
    c = _client(rec)
    assert c.register_output(1, "gen", _glb(tmp_path), meta=meta) == {"id": 3, "created": True}
    sent = _multipart(rec.only)["meta"][2].decode()
    assert json.loads(sent) == meta


def test_non_finite_meta_is_refused_end_to_end_and_nothing_is_stored(tmp_path):
    """The same refusal against the real app (in-process): the NaN registration stores nothing,
    and the identical asset with valid meta then registers as new."""
    from fastapi.testclient import TestClient

    from app.assets_gen import build_asset
    from app.main import app

    c = Taxon3DClient("http://testserver", admin_token="test-token")
    c._http.close()
    c._http = TestClient(app)
    try:
        c.upsert_category("client-e2e", "Client E2E")
        task = c.create_task("client-e2e", "Client e2e task", "prompt")
        c.upsert_generator("client-e2e-gen", "Client E2E Gen")
        glb = tmp_path / "flower.glb"
        build_asset("flower", 8675309, glb)

        with pytest.raises(ValueError):
            c.register_output(task["id"], "client-e2e-gen", glb, meta={"seed": math.nan})
        (row,) = [t for t in c.list_tasks() if t["id"] == task["id"]]
        assert row["n_outputs"] == 0

        first = c.register_output(task["id"], "client-e2e-gen", glb, meta={"seed": 1.5})
        assert first["created"] is True
        assert first["meta"]["seed"] == 1.5
        again = c.register_output(task["id"], "client-e2e-gen", glb, meta={"seed": 1.5})
        assert again["created"] is False
        assert again["id"] == first["id"]
        assert c.recompute()["status"] == "recomputed"
        assert isinstance(c.leaderboard(), list)
    finally:
        c.close()


def test_upsert_generator_with_a_paradigm_puts_it_on_the_vote_roster():
    """The client's paradigm reaches the stored row, so the generator is served for voting; one
    upserted without a paradigm stays off the roster (positive control for the comparison)."""
    from fastapi.testclient import TestClient

    from app import service
    from app.database import SessionLocal
    from app.main import app
    from app.models import Generator

    c = Taxon3DClient("http://testserver", admin_token="test-token")
    c._http.close()
    c._http = TestClient(app)
    try:
        on = c.upsert_generator("client-roster-on", "On", paradigm="image_recon")
        off = c.upsert_generator("client-roster-off", "Off")
    finally:
        c.close()
    with SessionLocal() as db:
        excluded = service.vote_pool_excluded_generator_ids(db)
        assert db.get(Generator, on["id"]).paradigm == "image_recon"
        assert on["id"] not in excluded
        assert off["id"] in excluded


# ------------------------------------------------------------------------ construction


@pytest.mark.parametrize(
    "base, expected",
    [
        ("http://h", "http://h"),
        ("http://h/", "http://h"),
        ("http://h///", "http://h"),
        ("http://h/prefix/", "http://h/prefix"),
    ],
)
def test_base_url_trailing_slashes_are_stripped(base, expected):
    rec = _Recorder()
    c = _client(rec, base=base)
    assert c.base_url == expected
    c.health()
    assert str(rec.only.url) == f"{expected}/healthz"


@pytest.mark.parametrize("token", [None, ""])
def test_no_token_sends_no_admin_header(token):
    rec = _Recorder()
    c = _client(rec, token=token)
    c.upsert_category("s")
    assert "x-admin-token" not in rec.only.headers


def test_timeout_is_passed_to_the_http_client():
    c = Taxon3DClient(BASE, timeout=4.5)
    try:
        assert c._http.timeout == httpx.Timeout(4.5)
    finally:
        c.close()
    d = Taxon3DClient(BASE)
    try:
        assert d._http.timeout == httpx.Timeout(30.0)
    finally:
        d.close()


def test_close_closes_the_http_client():
    c = Taxon3DClient(BASE)
    c.close()
    assert c._http.is_closed


# ------------------------------------------------------------------------------- reads


@pytest.mark.parametrize(
    "call, path, body, expected",
    [
        (lambda c: c.health(), "/healthz", {"status": "ok"}, {"status": "ok"}),
        (lambda c: c.meta(), "/api/meta", {"categories": []}, {"categories": []}),
        (lambda c: c.list_tasks(), "/api/tasks", {"tasks": [{"id": 1}]}, [{"id": 1}]),
    ],
)
def test_reads_get_the_right_path_and_return_the_payload(call, path, body, expected):
    rec = _Recorder(body=body)
    c = _client(rec)
    assert call(c) == expected
    req = rec.only
    assert req.method == "GET"
    assert req.url.path == path
    assert req.url.query == b""
    assert req.headers["x-admin-token"] == "tok"


def test_leaderboard_sends_criterion_and_category_and_returns_rows():
    rows = [{"rank": 1, "generator": "a"}, {"rank": 1, "generator": "b"}]
    rec = _Recorder(body={"rows": rows, "boards": []})
    c = _client(rec)
    assert c.leaderboard() == rows
    assert dict(rec.requests[0].url.params) == {"criterion": "overall", "category": "all"}
    c.leaderboard("realism", "flowers & trees")
    assert dict(rec.requests[1].url.params) == {
        "criterion": "realism",
        "category": "flowers & trees",
    }
    assert rec.requests[1].url.path == "/api/leaderboard"


def test_a_read_missing_its_key_is_a_key_error():
    c = _client(_Recorder(body={}))
    with pytest.raises(KeyError):
        c.list_tasks()
    with pytest.raises(KeyError):
        c.leaderboard()


# -------------------------------------------------------------------------- JSON posts


@pytest.mark.parametrize(
    "call, path, payload",
    [
        (
            lambda c: c.upsert_category("flowers"),
            "/api/categories",
            {"slug": "flowers", "name": "flowers", "description": ""},
        ),
        (
            lambda c: c.upsert_category("flowers", "", "d"),
            "/api/categories",
            {"slug": "flowers", "name": "flowers", "description": "d"},
        ),
        (
            lambda c: c.upsert_category("f", "Flowers", "desc"),
            "/api/categories",
            {"slug": "f", "name": "Flowers", "description": "desc"},
        ),
        (
            lambda c: c.upsert_generator("g"),
            "/api/generators",
            {"slug": "g", "name": "g", "kind": "model", "description": ""},
        ),
        (
            lambda c: c.upsert_generator("g", "G", "procedural", "x"),
            "/api/generators",
            {"slug": "g", "name": "G", "kind": "procedural", "description": "x"},
        ),
        (
            lambda c: c.create_task("flowers", "Rose", "Make a rose."),
            "/api/tasks",
            {"category": "flowers", "title": "Rose", "prompt": "Make a rose.", "criteria_note": ""},
        ),
        (
            lambda c: c.create_task("c", "T", "P", "note"),
            "/api/tasks",
            {"category": "c", "title": "T", "prompt": "P", "criteria_note": "note"},
        ),
    ],
)
def test_json_posts_send_the_documented_body_with_the_admin_header(call, path, payload):
    rec = _Recorder(body={"id": 9})
    c = _client(rec)
    assert call(c) == {"id": 9}
    req = rec.only
    assert req.method == "POST"
    assert req.url.path == path
    assert req.headers["x-admin-token"] == "tok"
    assert req.headers["content-type"] == "application/json"
    assert json.loads(req.content) == payload


def test_unicode_strings_survive_a_json_post():
    rec = _Recorder()
    c = _client(rec)
    c.create_task("flores", "Rosa 🌹 ñ", "生成一朵玫瑰")
    body = json.loads(rec.only.content.decode("utf-8"))
    assert body["title"] == "Rosa 🌹 ñ"
    assert body["prompt"] == "生成一朵玫瑰"


# ---------------------------------------------------------------------- register_output


def test_register_output_sends_the_multipart_form(tmp_path):
    rec = _Recorder(body={"id": 5, "created": True})
    c = _client(rec)
    p = _glb(tmp_path, data=b"\x00glb\xff" * 10)
    out = c.register_output(12, "my-gen", str(p), title="Rose", meta={"seed": 7})
    assert out == {"id": 5, "created": True}
    req = rec.only
    assert req.method == "POST"
    assert req.url.path == "/api/outputs"
    assert req.headers["x-admin-token"] == "tok"
    form = _multipart(req)
    assert set(form) == {"task_id", "generator_slug", "title", "meta", "file"}
    assert form["task_id"][2] == b"12"
    assert form["generator_slug"][2] == b"my-gen"
    assert form["title"][2] == b"Rose"
    assert json.loads(form["meta"][2]) == {"seed": 7}
    assert form["file"][:2] == ("out.glb", "model/gltf-binary")
    assert form["file"][2] == b"\x00glb\xff" * 10


@pytest.mark.parametrize("meta", [None, {}])
def test_register_output_without_meta_sends_an_empty_object(tmp_path, meta):
    rec = _Recorder()
    c = _client(rec)
    c.register_output(1, "g", _glb(tmp_path), meta=meta)
    assert _multipart(rec.only)["meta"][2] == b"{}"


def test_register_output_sends_generator_name_only_when_given(tmp_path):
    rec = _Recorder()
    c = _client(rec)
    c.register_output(1, "g", _glb(tmp_path), generator_name="Gen One")
    c.register_output(1, "g", _glb(tmp_path), generator_name="")
    c.register_output(1, "g", _glb(tmp_path))
    assert _multipart(rec.requests[0])["generator_name"][2] == b"Gen One"
    assert "generator_name" not in _multipart(rec.requests[1])
    assert "generator_name" not in _multipart(rec.requests[2])


def test_register_output_sends_only_the_file_name_not_its_directory(tmp_path):
    rec = _Recorder()
    c = _client(rec)
    sub = tmp_path / "deep" / "dir"
    sub.mkdir(parents=True)
    c.register_output(1, "g", _glb(sub, name="rosé bloom.GLB"))
    assert _multipart(rec.only)["file"][0] == "rosé bloom.GLB"


def test_register_output_missing_file_raises_before_any_request(tmp_path):
    rec = _Recorder()
    c = _client(rec)
    with pytest.raises(FileNotFoundError):
        c.register_output(1, "g", tmp_path / "nope.glb")
    assert rec.requests == []


def test_register_output_unserialisable_meta_raises_before_any_request(tmp_path):
    rec = _Recorder()
    c = _client(rec)
    with pytest.raises(TypeError):
        c.register_output(1, "g", _glb(tmp_path), meta={"path": Path("x")})
    assert rec.requests == []


@pytest.mark.parametrize("fail", ["status", "transport"])
def test_register_output_closes_the_file_whatever_the_outcome(tmp_path, monkeypatch, fail):
    glb = _glb(tmp_path)
    opened = []
    real_open = Path.open

    def spy_open(self, *a, **k):
        fh = real_open(self, *a, **k)
        opened.append(fh)
        return fh

    monkeypatch.setattr(Path, "open", spy_open)

    def handler(request):
        if fail == "transport":
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(400, json={"detail": "bad asset"})

    c = _client(handler)
    with pytest.raises((httpx.ConnectError, httpx.HTTPStatusError)):
        c.register_output(1, "g", glb)
    assert len(opened) == 1
    assert opened[0].closed


# ---------------------------------------------------------------------------- recompute


def test_recompute_sends_the_token_as_a_form_field_not_a_header():
    rec = _Recorder(body={"status": "recomputed", "detail": {}})
    c = _client(rec, token="s3cr&t=x")
    assert c.recompute() == {"status": "recomputed", "detail": {}}
    req = rec.only
    assert req.method == "POST"
    assert req.url.path == "/admin/recompute"
    assert "x-admin-token" not in req.headers
    assert urllib.parse.parse_qs(req.content.decode()) == {"token": ["s3cr&t=x"]}


def test_recompute_without_a_token_sends_an_empty_one():
    rec = _Recorder()
    c = _client(rec, token=None)
    c.recompute()
    assert rec.only.content == b"token="


# ----------------------------------------------------------------------- error handling

_CALLS = [
    lambda c, p: c.health(),
    lambda c, p: c.meta(),
    lambda c, p: c.list_tasks(),
    lambda c, p: c.leaderboard(),
    lambda c, p: c.upsert_category("s"),
    lambda c, p: c.upsert_generator("s"),
    lambda c, p: c.create_task("c", "t", "p"),
    lambda c, p: c.register_output(1, "g", p),
    lambda c, p: c.recompute(),
]


@pytest.mark.parametrize("status", [301, 400, 401, 404, 422, 500, 503])
@pytest.mark.parametrize("call", _CALLS)
def test_every_call_raises_on_a_non_2xx_answer(tmp_path, call, status):
    rec = _Recorder(
        status=status, body={"detail": "nope"}, headers={"location": "http://evil.test/"}
    )
    c = _client(rec)
    with pytest.raises(httpx.HTTPStatusError) as exc:
        call(c, _glb(tmp_path))
    assert exc.value.response.status_code == status
    # A redirect is not followed, so the admin token never reaches the location it names.
    assert len(rec.requests) == 1


# --------------------------------------------------------------------- property tests

PROPS = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

_json_scalars = (
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**80), max_value=2**80)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=20)
)
_json_values = st.recursive(
    _json_scalars,
    lambda inner: (
        st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=8), inner, max_size=4)
    ),
    max_leaves=15,
)
_finite_meta = st.dictionaries(st.text(max_size=10), _json_values, max_size=6)
_non_finite = st.sampled_from([math.nan, math.inf, -math.inf])

_GLB_DIR = Path(tempfile.mkdtemp(prefix="taxon3d_client_test_"))
_GLB = _GLB_DIR / "prop.glb"
_GLB.write_bytes(b"glTF")


@PROPS
@given(meta=_finite_meta)
def test_property_finite_meta_round_trips_as_strict_json(meta):
    """Whatever JSON-shaped dict of finite values is passed, the server receives text that a
    strict JSON parser (one that refuses NaN/Infinity) decodes back to the same dict."""
    rec = _Recorder()
    c = _client(rec)
    c.register_output(1, "g", _GLB, meta=meta)

    def _refuse(tok):
        raise AssertionError(f"non-JSON constant {tok!r} sent")

    sent = _multipart(rec.only)["meta"][2].decode("ascii")
    assert json.loads(sent, parse_constant=_refuse) == meta


@PROPS
@given(meta=_finite_meta, bad=_non_finite, key=st.text(max_size=5), nest=st.integers(0, 3))
def test_property_any_non_finite_float_anywhere_is_refused_unsent(meta, bad, key, nest):
    value = bad
    for _ in range(nest):
        value = [value] if nest % 2 else {"k": value}
    meta = {**meta, key: value}
    rec = _Recorder()
    c = _client(rec)
    with pytest.raises(ValueError):
        c.register_output(1, "g", _GLB, meta=meta)
    assert rec.requests == []


_path_segment = st.text(
    alphabet=st.characters(min_codepoint=ord("a"), max_codepoint=ord("z")), min_size=1, max_size=8
)


@PROPS
@given(prefix=st.lists(_path_segment, max_size=3), slashes=st.integers(0, 4))
def test_property_every_path_is_joined_to_the_base_with_exactly_one_slash(prefix, slashes):
    base = BASE + "".join("/" + s for s in prefix) + "/" * slashes
    rec = _Recorder(body={"tasks": [], "rows": []})
    c = _client(rec, base=base)
    c.health()
    c.list_tasks()
    c.leaderboard()
    c.upsert_category("s")
    c.recompute()
    root = "".join("/" + s for s in prefix)
    assert [r.url.path for r in rec.requests] == [
        f"{root}/healthz",
        f"{root}/api/tasks",
        f"{root}/api/leaderboard",
        f"{root}/api/categories",
        f"{root}/admin/recompute",
    ]


@PROPS
@given(slug=st.text(min_size=1, max_size=20), name=st.none() | st.text(max_size=20))
def test_property_name_falls_back_to_slug_exactly_when_it_is_empty(slug, name):
    rec = _Recorder()
    c = _client(rec)
    c.upsert_category(slug, name)
    c.upsert_generator(slug, name)
    expected = name if name else slug
    for req in rec.requests:
        body = json.loads(req.content.decode("utf-8"))
        assert body["slug"] == slug
        assert body["name"] == expected


@PROPS
@given(
    title=st.text(max_size=30),
    gen=st.text(min_size=1, max_size=30),
    task_id=st.integers(min_value=-(2**63), max_value=2**63),
)
def test_property_form_text_fields_round_trip(title, gen, task_id):
    rec = _Recorder()
    c = _client(rec)
    c.register_output(task_id, gen, _GLB, title=title)
    form = _multipart(rec.only)
    assert form["task_id"][2].decode() == str(task_id)
    assert form["generator_slug"][2].decode("utf-8") == gen.replace("\r\n", "\n")
    assert form["title"][2].decode("utf-8") == title.replace("\r\n", "\n")
