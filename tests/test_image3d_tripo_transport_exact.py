"""_ok and TripoTransport pinned exactly (#195): every request sent and every value read back.

No network: the client is a real httpx.Client over an httpx.MockTransport that records each
request and answers from a script.
"""

import json

import httpx
import pytest

from app import image3d
from app.image3d import Image3DError, TripoTransport, _ok


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """A real transport, built by a fault in the code under test, fails here instead of connecting."""

    def refuse(self, request):
        raise AssertionError(f"real network call to {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


BASE = "https://api.tripo3d.ai/v2/openapi"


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

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))


def test_the_network_guard_refuses_a_real_transport_and_passes_a_mock():
    with pytest.raises(AssertionError) as e:
        httpx.Client().get("https://api.tripo3d.ai/v2/openapi/task/x")
    assert str(e.value) == "real network call to https://api.tripo3d.ai/v2/openapi/task/x"
    w = Wire((200, b"ok"))
    assert w.client().get("https://api.tripo3d.ai/v2/openapi/task/x").content == b"ok"


def _resp(status, body):
    return httpx.Response(status, json=body, request=httpx.Request("GET", "https://t/x"))


def test_ok_returns_data_of_a_zero_code_envelope():
    assert _ok(_resp(200, {"code": 0, "data": {"a": 1}, "message": "fine"})) == {"a": 1}


@pytest.mark.parametrize(
    "body, msg",
    [
        ({"code": 2002, "message": "bad key", "data": {}}, "tripo error 2002: bad key"),
        ({"data": {"a": 1}}, "tripo error None: None"),
        ({"code": "0", "data": {}}, "tripo error 0: None"),
    ],
)
def test_ok_refuses_a_nonzero_code_naming_code_and_message(body, msg):
    with pytest.raises(Image3DError) as e:
        _ok(_resp(200, body))
    assert str(e.value) == msg
    assert _ok(_resp(200, {"code": 0, "data": [3]})) == [3]


def test_ok_raises_for_http_status_before_reading_the_body():
    with pytest.raises(httpx.HTTPStatusError) as e:
        _ok(_resp(500, {"code": 0, "data": {"a": 1}}))
    assert e.value.response.status_code == 500
    assert _ok(_resp(201, {"code": 0, "data": "d"})) == "d"


def test_init_builds_a_60s_client_only_when_none_is_given(monkeypatch):
    made = []

    def fake_client(**kw):
        made.append(kw)
        return "built"

    monkeypatch.setattr(image3d.httpx, "Client", fake_client)
    assert TripoTransport()._client == "built"
    assert made == [{"timeout": 60}]
    given = object()
    assert TripoTransport(given)._client is given
    assert made == [{"timeout": 60}]


def test_hdr_is_a_bearer_header():
    assert TripoTransport(object())._hdr("sk-1") == {"Authorization": "Bearer sk-1"}


def _multipart_file(request):
    ctype = request.headers["content-type"]
    assert ctype.startswith("multipart/form-data; boundary=")
    boundary = ctype.split("boundary=", 1)[1].encode()
    parts = [p for p in request.content.split(b"--" + boundary) if p.strip(b"-\r\n")]
    assert len(parts) == 1
    head, _, body = parts[0].partition(b"\r\n\r\n")
    return head.strip().split(b"\r\n"), body[: -len(b"\r\n")]


@pytest.mark.parametrize(
    "data, token",
    [
        ({"image_token": "img-t", "file_token": "file-t"}, "img-t"),
        ({"image_token": "", "file_token": "file-t"}, "file-t"),
        ({"file_token": "file-t"}, "file-t"),
    ],
)
def test_upload_posts_the_image_and_returns_its_token(data, token):
    w = Wire((200, {"code": 0, "data": data}))
    assert TripoTransport(w.client()).upload(b"\xff\xd8JPEG", "sk-1") == token
    (r,) = w.sent
    assert (r.method, str(r.url)) == ("POST", f"{BASE}/upload")
    assert r.headers["authorization"] == "Bearer sk-1"
    head, body = _multipart_file(r)
    assert head == [
        b'Content-Disposition: form-data; name="file"; filename="ref.jpg"',
        b"Content-Type: image/jpeg",
    ]
    assert body == b"\xff\xd8JPEG"


def test_upload_refuses_an_error_envelope():
    w = Wire((200, {"code": 1, "message": "quota"}))
    with pytest.raises(Image3DError) as e:
        TripoTransport(w.client()).upload(b"I", "k")
    assert str(e.value) == "tripo error 1: quota"
    ok = Wire((200, {"code": 0, "data": {"file_token": "f"}}))
    assert TripoTransport(ok.client()).upload(b"I", "k") == "f"


def test_create_task_posts_an_image_to_model_task():
    w = Wire((200, {"code": 0, "data": {"task_id": "T-77"}}))
    assert TripoTransport(w.client()).create_task("ftok", "sk-2") == "T-77"
    (r,) = w.sent
    assert (r.method, str(r.url)) == ("POST", f"{BASE}/task")
    assert r.headers["authorization"] == "Bearer sk-2"
    assert r.headers["content-type"] == "application/json"
    assert json.loads(r.content) == {
        "type": "image_to_model",
        "file": {"type": "jpg", "file_token": "ftok"},
    }


def test_create_task_refuses_an_error_envelope():
    w = Wire((200, {"code": 7, "message": "nope"}))
    with pytest.raises(Image3DError) as e:
        TripoTransport(w.client()).create_task("f", "k")
    assert str(e.value) == "tripo error 7: nope"
    ok = Wire((200, {"code": 0, "data": {"task_id": "t"}}))
    assert TripoTransport(ok.client()).create_task("f", "k") == "t"


@pytest.mark.parametrize(
    "data, expected",
    [
        (
            {"status": "success", "output": {"pbr_model": "P", "model": "M", "base_model": "B"}},
            ("success", "P"),
        ),
        ({"status": "success", "output": {"model": "M", "base_model": "B"}}, ("success", "M")),
        ({"status": "success", "output": {"pbr_model": "", "base_model": "B"}}, ("success", "B")),
        ({"status": "running", "output": {}}, ("running", None)),
        ({"status": "running", "output": None}, ("running", None)),
        ({"status": "queued"}, ("queued", None)),
        ({"output": {"model": "M"}}, ("", "M")),
    ],
)
def test_poll_reads_status_and_the_best_model_url(data, expected):
    w = Wire((200, {"code": 0, "data": data}))
    assert TripoTransport(w.client()).poll("T-5", "sk-3") == expected
    (r,) = w.sent
    assert (r.method, str(r.url)) == ("GET", f"{BASE}/task/T-5")
    assert r.headers["authorization"] == "Bearer sk-3"


def test_poll_refuses_an_error_envelope():
    w = Wire((200, {"code": 3, "message": "gone"}))
    with pytest.raises(Image3DError) as e:
        TripoTransport(w.client()).poll("T", "k")
    assert str(e.value) == "tripo error 3: gone"
    ok = Wire((200, {"code": 0, "data": {"status": "s"}}))
    assert TripoTransport(ok.client()).poll("T", "k") == ("s", None)


def test_download_gets_the_url_without_auth_and_returns_its_bytes():
    w = Wire((200, b"glTF-bytes"))
    assert TripoTransport(w.client()).download("https://cdn/m.glb") == b"glTF-bytes"
    (r,) = w.sent
    assert (r.method, str(r.url)) == ("GET", "https://cdn/m.glb")
    assert "authorization" not in r.headers


def test_download_raises_for_http_status():
    w = Wire((404, b"missing"))
    with pytest.raises(httpx.HTTPStatusError) as e:
        TripoTransport(w.client()).download("https://cdn/m.glb")
    assert e.value.response.status_code == 404
    ok = Wire((200, b"g"))
    assert TripoTransport(ok.client()).download("https://cdn/m.glb") == b"g"
