"""generate_tripo pinned exactly (#195): every call the job makes, every sleep, every message.

No network: the transport is a scripted recorder, and `time.sleep` and `time.monotonic` are
one fake clock, so a poll loop that would never end raises instead of hanging.
"""

import httpx
import pytest

from app import image3d
from app.image3d import Image3DError, generate_tripo


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """A real transport, built by a fault in the code under test, fails here instead of connecting."""

    def refuse(self, request):
        raise AssertionError(f"real network call to {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


class Script:
    """A Tripo transport that records each call and answers from a script of poll results."""

    def __init__(self, polls, glb=b"GLB-BYTES"):
        self.polls = list(polls)
        self.glb = glb
        self.log = []

    def __enter__(self):  # only a transport generate_* built itself is entered, then closed
        return self

    def __exit__(self, *exc):
        self.log.append(("close",))

    def upload(self, image_bytes, api_key):
        self.log.append(("upload", image_bytes, api_key))
        return "tok-1"

    def create_task(self, file_token, api_key):
        self.log.append(("create_task", file_token, api_key))
        return "task-9"

    def poll(self, task_id, api_key):
        self.log.append(("poll", task_id, api_key))
        return self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]

    def download(self, url):
        self.log.append(("download", url))
        return self.glb


@pytest.fixture
def sleeps(monkeypatch):
    slept = []
    now = [0.0]  # one fake clock: the budget is wall clock, and only a sleep moves it here

    def fake_sleep(s):
        slept.append(s)
        now[0] += s
        if len(slept) > 500:
            raise RuntimeError("poll loop did not stop")

    monkeypatch.setattr(image3d.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(image3d.time, "sleep", fake_sleep)
    return slept


def test_success_after_polls_makes_every_call_with_its_arguments(sleeps):
    t = Script([("queued", None), ("running", None), ("success", "https://m/x.glb")])
    out = generate_tripo(b"IMG", api_key="K", transport=t, timeout_s=100, poll_interval_s=7)
    assert out == b"GLB-BYTES"
    assert t.log == [
        ("upload", b"IMG", "K"),
        ("create_task", "tok-1", "K"),
        ("poll", "task-9", "K"),
        ("poll", "task-9", "K"),
        ("poll", "task-9", "K"),
        ("download", "https://m/x.glb"),
    ]
    assert sleeps == [7, 7]


def test_defaults_wait_300s_in_5s_steps(sleeps):
    t = Script([("running", None)])
    with pytest.raises(Image3DError) as e:
        generate_tripo(b"IMG", api_key="K", transport=t)
    assert str(e.value) == "tripo task task-9 timed out after 300s"
    assert sleeps == [5] * 60
    # positive control: the same defaults return the GLB once the task succeeds
    sleeps.clear()
    ok = Script([("running", None), ("success", "u")])
    assert generate_tripo(b"IMG", api_key="K", transport=ok) == b"GLB-BYTES"
    assert sleeps == [5]


def test_timeout_is_reached_exactly_at_the_budget(sleeps):
    t = Script([("running", None)])
    with pytest.raises(Image3DError) as e:
        generate_tripo(b"IMG", api_key="K", transport=t, timeout_s=10, poll_interval_s=5)
    assert str(e.value) == "tripo task task-9 timed out after 10s"
    assert sleeps == [5, 5]
    assert [c[0] for c in t.log] == ["upload", "create_task", "poll", "poll", "poll"]
    # positive control: success on the last poll the budget allows
    sleeps.clear()
    ok = Script([("running", None), ("running", None), ("success", "u")])
    out = generate_tripo(b"IMG", api_key="K", transport=ok, timeout_s=10, poll_interval_s=5)
    assert out == b"GLB-BYTES"
    assert sleeps == [5, 5]


def test_wait_counts_from_zero(sleeps):
    t = Script([("running", None)])
    with pytest.raises(Image3DError) as e:
        generate_tripo(b"IMG", api_key="K", transport=t, timeout_s=3, poll_interval_s=1)
    assert str(e.value) == "tripo task task-9 timed out after 3s"
    assert sleeps == [1, 1, 1]
    sleeps.clear()
    ok = Script([("running", None)] * 3 + [("success", "u")])
    out = generate_tripo(b"IMG", api_key="K", transport=ok, timeout_s=3, poll_interval_s=1)
    assert out == b"GLB-BYTES"
    assert sleeps == [1, 1, 1]


@pytest.mark.parametrize("status", sorted(image3d._FAILED))
def test_failed_status_names_task_and_status(sleeps, status):
    t = Script([("running", None), (status, None)])
    with pytest.raises(Image3DError) as e:
        generate_tripo(b"IMG", api_key="K", transport=t, poll_interval_s=1)
    assert str(e.value) == f"tripo task task-9 ended: {status}"
    assert sleeps == [1]
    assert ("download", None) not in t.log
    ok = Script([(status.upper(), None), ("success", "u")])  # case matters: not a failed status
    assert generate_tripo(b"IMG", api_key="K", transport=ok, poll_interval_s=1) == b"GLB-BYTES"


@pytest.mark.parametrize("status", sorted(image3d._SUCCESS))
def test_every_success_spelling_downloads(sleeps, status):
    t = Script([(status, "https://m/y.glb")])
    assert generate_tripo(b"IMG", api_key="K", transport=t) == b"GLB-BYTES"
    assert t.log[-1] == ("download", "https://m/y.glb")
    assert sleeps == []


@pytest.mark.parametrize("url", [None, ""])
def test_success_without_url_is_refused(sleeps, url):
    t = Script([("success", url)])
    with pytest.raises(Image3DError) as e:
        generate_tripo(b"IMG", api_key="K", transport=t)
    assert str(e.value) == "tripo: success but no model url"
    assert [c[0] for c in t.log] == ["upload", "create_task", "poll"]
    assert generate_tripo(b"IMG", api_key="K", transport=Script([("success", "u")])) == b"GLB-BYTES"


def test_empty_download_is_refused(sleeps):
    t = Script([("success", "u")], glb=b"")
    with pytest.raises(Image3DError) as e:
        generate_tripo(b"IMG", api_key="K", transport=t)
    assert str(e.value) == "tripo: empty model download"
    assert generate_tripo(b"IMG", api_key="K", transport=Script([("success", "u")])) == b"GLB-BYTES"


def test_no_transport_builds_the_real_one(sleeps, monkeypatch):
    built = []

    def factory():
        built.append(Script([("success", "u")]))
        return built[-1]

    monkeypatch.setattr(image3d, "TripoTransport", factory)
    assert generate_tripo(b"IMG", api_key="K") == b"GLB-BYTES"
    assert len(built) == 1 and built[0].log[0] == ("upload", b"IMG", "K")
    # a transport given is used instead of building one
    given = Script([("success", "u")])
    assert generate_tripo(b"IMG", api_key="K", transport=given) == b"GLB-BYTES"
    assert len(built) == 1 and given.log
    assert built[0].log[-1] == ("close",) and ("close",) not in given.log
