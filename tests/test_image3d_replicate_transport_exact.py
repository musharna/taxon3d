"""ReplicateTransport pinned exactly (#195): every request sent and every value read back.

No network: a real httpx.Client over an httpx.MockTransport records each request and answers
from a script; `time.sleep` is recorded so a retried request costs nothing.
"""

import json

import httpx
import pytest

from app import image3d
from app.image3d import Image3DError, ReplicateTransport


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """A real transport, built by a fault in the code under test, fails here instead of connecting."""

    def refuse(self, request):
        raise AssertionError(f"real network call to {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


API = "https://api.replicate.com/v1"


class Wire:
    """A scripted HTTP peer: answers each request with the next (status, body) and keeps it."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.sent = []

    def __call__(self, request):
        self.sent.append(request)
        status, body = self.answers.pop(0)
        if isinstance(body, bytes):
            return httpx.Response(status, content=body)
        return httpx.Response(status, json=body)

    def rep(self):
        return ReplicateTransport(httpx.Client(transport=httpx.MockTransport(self)))

    def calls(self):
        return [
            (
                r.method,
                str(r.url),
                r.headers.get("authorization"),
                r.content and json.loads(r.content),
            )
            for r in self.sent
        ]


@pytest.fixture
def slept(monkeypatch):
    s = []
    monkeypatch.setattr(image3d.time, "sleep", s.append)
    return s


URI = image3d._data_uri(b"img1")  # undecodable bytes pass _downscale_image unchanged
MODEL_GET = ("GET", f"{API}/models/o/m", "Bearer rk-1", b"")
CREATED = {"id": "p1", "urls": {"get": f"{API}/predictions/p1", "cancel": "c"}}


def model(props=None, version="v9"):
    schema = {"components": {"schemas": {"Input": {"properties": props}}}}
    return {
        "latest_version": {"id": version, "openapi_schema": schema if props is not None else None}
    }


def post(inp, version="v9"):
    return ("POST", f"{API}/predictions", "Bearer rk-1", {"version": version, "input": inp})


def test_init_builds_a_60s_client_only_when_none_is_given(monkeypatch):
    made = []
    monkeypatch.setattr(image3d.httpx, "Client", lambda **kw: made.append(kw) or "built")
    assert ReplicateTransport()._client == "built"
    assert made == [{"timeout": 60}]
    given = object()
    assert ReplicateTransport(given)._client is given
    assert made == [{"timeout": 60}]


def test_hdr_is_a_bearer_header():
    assert ReplicateTransport(object())._hdr("rk-1") == {"Authorization": "Bearer rk-1"}


@pytest.mark.parametrize(
    "props, inp",
    [
        (
            {"images": {}, "image": {}, "generate_model": {}},
            {"images": [URI], "generate_model": True},
        ),
        ({"image": {}, "image_url": {}, "seed": {}}, {"image": URI}),
        ({"image_url": {}, "input_image": {}}, {"image_url": URI}),
        (
            {"input_image": {}, "generate_model": {"default": False}},
            {"input_image": URI, "generate_model": True},
        ),
    ],
)
def test_submit_sends_the_image_in_the_first_known_schema_field(slept, props, inp):
    w = Wire((200, model(props)), (201, CREATED))
    assert w.rep().submit(b"img1", "o/m", "rk-1") == {"get_url": f"{API}/predictions/p1"}
    assert w.calls() == [MODEL_GET, post(inp)]
    assert slept == []


def test_submit_text_sends_the_prompt_and_merges_extra_input():
    w = Wire((200, model(None, "v2")), (201, CREATED))
    extra = {"output_type": "mesh", "prompt": "override"}
    assert w.rep().submit("a fern", "o/m", "rk-1", "text", extra) == {
        "get_url": f"{API}/predictions/p1"
    }
    assert w.calls() == [MODEL_GET, post({"prompt": "override", "output_type": "mesh"}, "v2")]
    w2 = Wire((200, model({"image": {}})), (201, {}))
    assert w2.rep().submit(b"img1", "o/m", "rk-1", "image", {"seed": 3}) == {"get_url": None}
    assert w2.calls()[1] == post({"image": URI, "seed": 3})


@pytest.mark.parametrize(
    "body",
    [{}, {"latest_version": None}, {"latest_version": {}}, {"latest_version": {"id": ""}}],
)
def test_submit_refuses_a_model_with_no_version(body):
    w = Wire((200, body))
    with pytest.raises(Image3DError) as e:
        w.rep().submit(b"img1", "o/m", "rk-1")
    assert str(e.value) == "replicate o/m: no latest_version to pin"
    assert w.calls() == [MODEL_GET]
    ok = Wire((200, model({"image": {}})), (201, CREATED))
    assert ok.rep().submit(b"img1", "o/m", "rk-1") == {"get_url": f"{API}/predictions/p1"}


@pytest.mark.parametrize(
    "version, listed",
    [
        ({"id": "v9"}, "[]"),
        ({"id": "v9", "openapi_schema": {"components": {"schemas": {}}}}, "[]"),
        ({"id": "v9", "openapi_schema": {"components": {"schemas": {"Input": {}}}}}, "[]"),
        (model({"prompt": {}, "seed": {}})["latest_version"], "['prompt', 'seed']"),
    ],
)
def test_submit_refuses_a_schema_with_no_known_image_field(version, listed):
    w = Wire((200, {"latest_version": version}))
    with pytest.raises(Image3DError) as e:
        w.rep().submit(b"img1", "o/m", "rk-1")
    assert str(e.value) == f"replicate o/m: no known image input field in schema {listed}"
    assert len(w.sent) == 1
    ok = Wire((200, model({"prompt": {}, "image": {}})), (201, CREATED))
    assert ok.rep().submit(b"img1", "o/m", "rk-1") == {"get_url": f"{API}/predictions/p1"}


def test_submit_retries_both_requests_and_raises_final_errors(slept):
    w = Wire((503, {}), (200, model({"image": {}})), (429, {}), (201, CREATED))
    assert w.rep().submit(b"img1", "o/m", "rk-1") == {"get_url": f"{API}/predictions/p1"}
    assert w.calls() == [MODEL_GET, MODEL_GET, post({"image": URI}), post({"image": URI})]
    assert slept == [2.0, 2.0]
    for answers in [((404, {}),), ((200, model({"image": {}})), (422, {}))]:
        with pytest.raises(httpx.HTTPStatusError) as e:
            Wire(*answers).rep().submit(b"img1", "o/m", "rk-1")
        assert e.value.response.status_code == answers[-1][0]


GET = {"get_url": f"{API}/predictions/p1"}


@pytest.mark.parametrize("req", [{}, {"get_url": ""}, {"get_url": None}])
def test_poll_refuses_a_submit_response_without_get_url(req):
    w = Wire()
    with pytest.raises(Image3DError) as e:
        w.rep().poll(req, "rk-1")
    assert str(e.value) == "replicate: no prediction poll url in submit response"
    assert w.sent == []
    assert Wire((200, {"status": "starting"})).rep().poll(GET, "rk-1") == ("starting", None)


@pytest.mark.parametrize(
    "body, expected",
    [
        ({"status": "processing", "output": "ignored"}, ("processing", None)),
        ({"output": "ignored"}, ("", None)),
        ({"status": "succeeded", "output": "https://o.glb"}, ("succeeded", "https://o.glb")),
        ({"status": "Succeeded", "output": ["a.mp4", "b.png", "c.glb"]}, ("Succeeded", "c.glb")),
        ({"status": "succeeded", "output": ["only.glb"]}, ("succeeded", "only.glb")),
        ({"status": "succeeded", "output": []}, ("succeeded", None)),
        (
            {"status": "succeeded", "output": {"mesh": "M", "glb": "G", "model_file": "F"}},
            ("succeeded", "M"),
        ),
        (
            {"status": "succeeded", "output": {"mesh": None, "glb": "G", "model_file": "F"}},
            ("succeeded", "G"),
        ),
        ({"status": "succeeded", "output": {"model_file": "F"}}, ("succeeded", "F")),
        ({"status": "succeeded", "output": {"video": "V"}}, ("succeeded", None)),
        ({"status": "succeeded", "output": None}, ("succeeded", None)),
        ({"status": "succeeded", "output": 7}, ("succeeded", None)),
    ],
)
def test_poll_reads_status_and_the_mesh_url(body, expected):
    w = Wire((200, body))
    assert w.rep().poll(GET, "rk-1") == expected
    assert w.calls() == [("GET", f"{API}/predictions/p1", "Bearer rk-1", b"")]


def test_poll_retries_and_raises_a_final_error(slept):
    w = Wire((500, {}), (200, {"status": "succeeded", "output": "u"}))
    assert w.rep().poll(GET, "rk-1") == ("succeeded", "u")
    assert len(w.sent) == 2 and slept == [2.0]
    with pytest.raises(httpx.HTTPStatusError) as e:
        Wire((401, {})).rep().poll(GET, "rk-1")
    assert e.value.response.status_code == 401


def test_download_gets_the_url_without_auth(slept):
    w = Wire((502, b""), (200, b"glTF"))
    assert w.rep().download("https://cdn/m.glb") == b"glTF"
    assert [(r.method, str(r.url), r.headers.get("authorization")) for r in w.sent] == [
        ("GET", "https://cdn/m.glb", None)
    ] * 2
    assert slept == [2.0]
    with pytest.raises(httpx.HTTPStatusError) as e:
        Wire((404, b"missing")).rep().download("https://cdn/m.glb")
    assert e.value.response.status_code == 404
