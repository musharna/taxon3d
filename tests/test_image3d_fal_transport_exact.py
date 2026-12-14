"""FalTransport pinned exactly (#195): every request sent and every value read back.

No network: a real httpx.Client over an httpx.MockTransport records each request and answers
from a script; `time.sleep` is recorded so a retried request costs nothing.
"""

import json

import httpx
import pytest

from app import image3d
from app.image3d import FalTransport, Image3DError


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """A real transport, built by a fault in the code under test, fails here instead of connecting."""

    def refuse(self, request):
        raise AssertionError(f"real network call to {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


AUTH = {"Authorization": "Key fk-1"}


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

    def fal(self):
        return FalTransport(httpx.Client(transport=httpx.MockTransport(self)))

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


def uri(b):  # undecodable bytes pass _downscale_image unchanged, so the URI is exact
    return image3d._data_uri(b)


def test_init_builds_a_60s_client_only_when_none_is_given(monkeypatch):
    made = []
    monkeypatch.setattr(image3d.httpx, "Client", lambda **kw: made.append(kw) or "built")
    assert FalTransport()._client == "built"
    assert made == [{"timeout": 60}]
    given = object()
    assert FalTransport(given)._client is given
    assert made == [{"timeout": 60}]


def test_hdr_is_a_key_header():
    assert FalTransport(object())._hdr("fk-1") == AUTH


SUBMITTED = {"request_id": "r1", "status_url": "https://s", "response_url": "https://r"}


@pytest.mark.parametrize(
    "args, body",
    [
        ((b"img1",), {"image_url": uri(b"img1")}),
        ((b"img1", "image", "input_image_url"), {"input_image_url": uri(b"img1")}),
        ((b"img1", "image", "input_image_urls"), {"input_image_urls": [uri(b"img1")]}),
        (("a red fern", "text"), {"prompt": "a red fern"}),
        (("a red fern", "text", "input_image_urls"), {"prompt": "a red fern"}),
        (([b"v1", b"v2"], "multiview"), {"image_urls": [uri(b"v1"), uri(b"v2")]}),
        (([b"v1"], "multiview", "input_image_urls"), {"input_image_urls": [uri(b"v1")]}),
        (
            (b"img1", "image", "image_url", {"textured_mesh": True, "image_url": "override"}),
            {"image_url": "override", "textured_mesh": True},
        ),
        (("p", "text", "image_url", {}), {"prompt": "p"}),
    ],
)
def test_submit_posts_the_input_at_the_body_root(slept, args, body):
    w = Wire((200, SUBMITTED))
    source, *rest = args
    assert w.fal().submit(source, "fal-ai/trellis", "fk-1", *rest) == SUBMITTED
    assert w.calls() == [("POST", "https://queue.fal.run/fal-ai/trellis", "Key fk-1", body)]
    assert slept == []


def test_submit_retries_a_transient_status_then_raises_a_final_one(slept):
    w = Wire((503, {}), (200, SUBMITTED))
    assert w.fal().submit(b"i", "m", "fk-1") == SUBMITTED
    assert len(w.sent) == 2 and slept == [2.0]
    bad = Wire((422, {"detail": "image_url field required"}))
    with pytest.raises(httpx.HTTPStatusError) as e:
        bad.fal().submit(b"i", "m", "fk-1")
    assert e.value.response.status_code == 422


@pytest.mark.parametrize("req", [{}, {"status_url": ""}, {"status_url": None, "response_url": "r"}])
def test_poll_refuses_a_submit_response_without_status_url(req):
    w = Wire()
    with pytest.raises(Image3DError) as e:
        w.fal().poll(req, "fk-1")
    assert str(e.value) == "fal: no status_url in submit response"
    assert w.sent == []
    ok = Wire((200, {"status": "IN_QUEUE"}))
    assert ok.fal().poll({"status_url": "https://s"}, "fk-1") == ("IN_QUEUE", None)


@pytest.mark.parametrize("body, status", [({"status": "IN_PROGRESS"}, "IN_PROGRESS"), ({}, "")])
def test_poll_returns_a_pending_status_without_fetching_the_result(body, status):
    w = Wire((200, body))
    assert w.fal().poll(SUBMITTED, "fk-1") == (status, None)
    assert w.calls() == [("GET", "https://s", "Key fk-1", b"")]


@pytest.mark.parametrize(
    "result, url",
    [
        ({"model_mesh": {"url": "M"}, "model_glb": {"url": "G"}, "mesh": {"url": "X"}}, "M"),
        ({"model_glb": {"url": "G"}, "mesh": {"url": "X"}}, "G"),
        ({"model_mesh": {}, "mesh": {"url": "X"}}, "X"),
        ({"model_glb": "https://direct.glb"}, "https://direct.glb"),
        ({"model_mesh": {"file_name": "a.glb"}}, None),
        ({"other": 1}, None),
    ],
)
def test_poll_fetches_the_result_once_completed(result, url):
    w = Wire((200, {"status": "COMPLETED"}), (200, result))
    assert w.fal().poll(SUBMITTED, "fk-1") == ("COMPLETED", url)
    assert w.calls() == [
        ("GET", "https://s", "Key fk-1", b""),
        ("GET", "https://r", "Key fk-1", b""),
    ]


def test_poll_retries_both_requests_and_raises_final_errors(slept):
    w = Wire((502, {}), (200, {"status": "completed"}), (429, {}), (200, {"mesh": {"url": "U"}}))
    assert w.fal().poll(SUBMITTED, "fk-1") == ("completed", "U")
    assert [str(r.url) for r in w.sent] == ["https://s", "https://s", "https://r", "https://r"]
    assert slept == [2.0, 2.0]
    for answers in [((401, {}),), ((200, {"status": "COMPLETED"}), (404, {}))]:
        bad = Wire(*answers)
        with pytest.raises(httpx.HTTPStatusError) as e:
            bad.fal().poll(SUBMITTED, "fk-1")
        assert e.value.response.status_code == answers[-1][0]


def test_download_gets_the_url_without_auth(slept):
    w = Wire((503, b""), (200, b"glTF"))
    assert w.fal().download("https://cdn/m.glb") == b"glTF"
    assert [(r.method, str(r.url), r.headers.get("authorization")) for r in w.sent] == [
        ("GET", "https://cdn/m.glb", None)
    ] * 2
    assert slept == [2.0]
    bad = Wire((404, b"missing"))
    with pytest.raises(httpx.HTTPStatusError) as e:
        bad.fal().download("https://cdn/m.glb")
    assert e.value.response.status_code == 404
