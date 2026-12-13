"""NvsReplicateTransport pinned exactly (#195): every request sent and every value read back.

No network: a real httpx.Client over an httpx.MockTransport records each request and answers
from a script; `time.sleep` is recorded so a retried request costs nothing.
"""

import json

import httpx
import pytest

from app import image3d
from app.image3d import Image3DError, NvsReplicateTransport


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """A real transport, built by a fault in the code under test, fails here instead of connecting."""

    def refuse(self, request):
        raise AssertionError(f"real network call to {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


API = "https://api.replicate.com/v1"
URI = image3d._data_uri(b"img1")  # undecodable bytes pass _downscale_image unchanged
MODEL_GET = ("GET", f"{API}/models/jd/zero", "Bearer rk-1", b"")
CREATED = {"id": "p1", "urls": {"get": f"{API}/predictions/p1"}}
GET = {"get_url": f"{API}/predictions/p1"}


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

    def nvs(self):
        return NvsReplicateTransport(httpx.Client(transport=httpx.MockTransport(self)))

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


def post(version="v7"):
    return (
        "POST",
        f"{API}/predictions",
        "Bearer rk-1",
        {"version": version, "input": {"image": URI}},
    )


def test_init_builds_a_60s_client_only_when_none_is_given(monkeypatch):
    made = []
    monkeypatch.setattr(image3d.httpx, "Client", lambda **kw: made.append(kw) or "built")
    assert NvsReplicateTransport()._client == "built"
    assert made == [{"timeout": 60}]
    given = object()
    assert NvsReplicateTransport(given)._client is given
    assert made == [{"timeout": 60}]


def test_hdr_is_a_bearer_header():
    assert NvsReplicateTransport(object())._hdr("rk-1") == {"Authorization": "Bearer rk-1"}


def test_submit_pins_the_latest_version_and_sends_the_image(slept):
    w = Wire((200, {"latest_version": {"id": "v7"}}), (201, CREATED))
    assert w.nvs().submit(b"img1", "jd/zero", "rk-1") == GET
    assert w.calls() == [MODEL_GET, post()]
    assert slept == []
    w2 = Wire((200, {"latest_version": {"id": "v8"}}), (201, {"urls": {}}))
    assert w2.nvs().submit(b"img1", "jd/zero", "rk-1") == {"get_url": None}
    w3 = Wire((200, {"latest_version": {"id": "v8"}}), (201, {}))
    assert w3.nvs().submit(b"img1", "jd/zero", "rk-1") == {"get_url": None}
    assert w3.calls() == [MODEL_GET, post("v8")]


@pytest.mark.parametrize(
    "body", [{}, {"latest_version": None}, {"latest_version": {}}, {"latest_version": {"id": ""}}]
)
def test_submit_refuses_a_model_with_no_version(body):
    w = Wire((200, body))
    with pytest.raises(Image3DError) as e:
        w.nvs().submit(b"img1", "jd/zero", "rk-1")
    assert str(e.value) == "NVS jd/zero: no latest_version to pin"
    assert w.calls() == [MODEL_GET]
    ok = Wire((200, {"latest_version": {"id": "v7"}}), (201, CREATED))
    assert ok.nvs().submit(b"img1", "jd/zero", "rk-1") == GET


def test_submit_retries_both_requests_and_raises_final_errors(slept):
    w = Wire((503, {}), (200, {"latest_version": {"id": "v7"}}), (500, {}), (201, CREATED))
    assert w.nvs().submit(b"img1", "jd/zero", "rk-1") == GET
    assert w.calls() == [MODEL_GET, MODEL_GET, post(), post()]
    assert slept == [2.0, 2.0]
    for answers in [((404, {}),), ((200, {"latest_version": {"id": "v7"}}), (422, {}))]:
        with pytest.raises(httpx.HTTPStatusError) as e:
            Wire(*answers).nvs().submit(b"img1", "jd/zero", "rk-1")
        assert e.value.response.status_code == answers[-1][0]


@pytest.mark.parametrize("req", [{}, {"get_url": ""}, {"get_url": None}])
def test_poll_refuses_a_submit_response_without_get_url(req):
    w = Wire()
    with pytest.raises(Image3DError) as e:
        w.nvs().poll(req, "rk-1")
    assert str(e.value) == "NVS: no prediction poll url in submit response"
    assert w.sent == []
    assert Wire((200, {"status": "starting"})).nvs().poll(GET, "rk-1") == ("starting", None)


@pytest.mark.parametrize(
    "body, status", [({"status": "processing", "output": "u"}, "processing"), ({}, "")]
)
def test_poll_returns_a_pending_status_without_downloading(body, status):
    w = Wire((200, body))
    assert w.nvs().poll(GET, "rk-1") == (status, None)
    assert w.calls() == [("GET", f"{API}/predictions/p1", "Bearer rk-1", b"")]


@pytest.mark.parametrize(
    "output, urls",
    [
        ("https://o/sheet.png", ["https://o/sheet.png"]),
        (["https://o/a.png", None, "", "https://o/b.png"], ["https://o/a.png", "https://o/b.png"]),
        ([], []),
        (None, []),
        ({"image": "https://o/x.png"}, []),
    ],
)
def test_poll_downloads_every_output_image_without_auth(output, urls):
    w = Wire((200, {"status": "Succeeded", "output": output}), *[(200, u.encode()) for u in urls])
    assert w.nvs().poll(GET, "rk-1") == ("Succeeded", [u.encode() for u in urls])
    assert [(r.method, str(r.url), r.headers.get("authorization")) for r in w.sent] == [
        ("GET", f"{API}/predictions/p1", "Bearer rk-1")
    ] + [("GET", u, None) for u in urls]


def test_poll_retries_and_raises_a_final_error(slept):
    w = Wire(
        (500, {}),
        (200, {"status": "succeeded", "output": "https://o/u"}),
        (503, b""),
        (200, b"png"),
    )
    assert w.nvs().poll(GET, "rk-1") == ("succeeded", [b"png"])
    assert [str(r.url) for r in w.sent] == [
        GET["get_url"],
        GET["get_url"],
        "https://o/u",
        "https://o/u",
    ]
    assert slept == [2.0, 2.0]
    with pytest.raises(httpx.HTTPStatusError) as e:
        Wire((401, {})).nvs().poll(GET, "rk-1")
    assert e.value.response.status_code == 401


@pytest.mark.parametrize(
    "answers, code",
    [
        (((200, b"view-a"), (404, b"Not Found")), 404),  # an expired or missing output URL
        (((200, b"view-a"),) + ((503, b"<html>busy</html>"),) * 5, 503),  # retries exhausted
    ],
)
def test_poll_raises_for_a_failed_image_download_instead_of_returning_its_body(
    slept, answers, code
):
    out = ["https://o/a.png", "https://o/b.png"]
    w = Wire((200, {"status": "succeeded", "output": out}), *answers)
    with pytest.raises(httpx.HTTPStatusError) as e:
        w.nvs().poll(GET, "rk-1")
    assert e.value.response.status_code == code
    assert str(e.value.request.url) == "https://o/b.png"
    ok = Wire((200, {"status": "succeeded", "output": out}), (200, b"view-a"), (200, b"view-b"))
    assert ok.nvs().poll(GET, "rk-1") == ("succeeded", [b"view-a", b"view-b"])
