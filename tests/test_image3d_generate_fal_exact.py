"""generate_fal pinned exactly (#195): every call, every sleep on a fake clock, every message.

No network: the transport is a scripted recorder. `time.monotonic` and `time.sleep` are one
fake clock, so the wall-clock budget is checked to the second and a loop that never ends
raises instead of hanging.
"""

import httpx
import pytest

from app import image3d
from app.image3d import Image3DError, generate_fal


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """A real transport, built by a fault in the code under test, fails here instead of connecting."""

    def refuse(self, request):
        raise AssertionError(f"real network call to {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def monotonic(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s
        if len(self.slept) > 500:
            raise RuntimeError("poll loop did not stop")


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(image3d.time, "monotonic", c.monotonic)
    monkeypatch.setattr(image3d.time, "sleep", c.sleep)
    return c


class Script:
    """A fal transport that records each call; each poll may also spend `poll_cost` seconds."""

    def __init__(self, polls, glb=b"GLB", clock=None, poll_cost=0):
        self.polls = list(polls)
        self.glb = glb
        self.clock, self.poll_cost = clock, poll_cost
        self.log = []

    def __enter__(self):  # only a transport generate_* built itself is entered, then closed
        return self

    def __exit__(self, *exc):
        self.log.append(("close",))

    def submit(self, *args):
        self.log.append(("submit",) + args)
        return {"req": 1}

    def poll(self, req, api_key):
        self.log.append(("poll", req, api_key))
        if self.clock:
            self.clock.now += self.poll_cost
        return self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]

    def download(self, url):
        self.log.append(("download", url))
        return self.glb


def test_defaults_reach_submit_and_every_call_is_recorded(clock):
    t = Script([("IN_QUEUE", None), ("IN_PROGRESS", None), ("COMPLETED", "https://f/x.glb")])
    assert generate_fal(b"IMG", api_key="K", model="fal-ai/m", transport=t) == b"GLB"
    assert t.log == [
        ("submit", b"IMG", "fal-ai/m", "K", "image", "image_url", None),
        ("poll", {"req": 1}, "K"),
        ("poll", {"req": 1}, "K"),
        ("poll", {"req": 1}, "K"),
        ("download", "https://f/x.glb"),
    ]
    assert clock.slept == [5, 5]


def test_given_mode_field_and_extra_input_reach_submit(clock):
    t = Script([("completed", "u")])
    extra = {"textured_mesh": True}
    out = generate_fal(
        ["v1", "v2"],
        api_key="K2",
        model="m2",
        mode="multiview",
        image_field="input_image_urls",
        extra_input=extra,
        transport=t,
    )
    assert out == b"GLB"
    assert t.log[0] == ("submit", ["v1", "v2"], "m2", "K2", "multiview", "input_image_urls", extra)


def test_default_budget_is_300s_in_5s_sleeps(clock):
    t = Script([("IN_PROGRESS", None)])
    with pytest.raises(Image3DError) as e:
        generate_fal(b"IMG", api_key="K", model="m", transport=t)
    assert str(e.value) == "fal m: timed out after 300s"
    assert clock.slept == [5] * 60
    clock.slept.clear()
    ok = Script([("IN_PROGRESS", None)] * 60 + [("COMPLETED", "u")])
    assert generate_fal(b"IMG", api_key="K", model="m", transport=ok) == b"GLB"
    assert clock.slept == [5] * 60


def test_budget_counts_time_spent_inside_poll(clock):
    t = Script([("IN_PROGRESS", None)], clock=clock, poll_cost=4)
    with pytest.raises(Image3DError) as e:
        generate_fal(b"I", api_key="K", model="m", transport=t, timeout_s=10, poll_interval_s=1)
    assert str(e.value) == "fal m: timed out after 10s"
    assert clock.slept == [1, 1]  # polls end at 4, 9, 14 s: the third is past the budget
    clock.slept.clear()
    ok = Script([("IN_PROGRESS", None)] * 2 + [("COMPLETED", "u")], clock=clock, poll_cost=4)
    assert generate_fal(b"I", api_key="K", model="m", transport=ok, timeout_s=10, poll_interval_s=1)
    assert clock.slept == [1, 1]


def test_status_is_matched_case_insensitively_and_reported_as_sent(clock):
    t = Script([("In_Progress", None), ("Failed", None)])
    with pytest.raises(Image3DError) as e:
        generate_fal(b"I", api_key="K", model="m", transport=t, poll_interval_s=2)
    assert str(e.value) == "fal m: Failed"
    assert clock.slept == [2]
    assert generate_fal(b"I", api_key="K", model="m", transport=Script([("Succeeded", "u")]))


def test_a_missing_status_keeps_polling(clock):
    t = Script([(None, None), ("", None), ("COMPLETED", "u")])
    assert generate_fal(b"I", api_key="K", model="m", transport=t, poll_interval_s=3) == b"GLB"
    assert clock.slept == [3, 3]


@pytest.mark.parametrize("url", [None, ""])
def test_success_without_url_is_refused(clock, url):
    t = Script([("COMPLETED", url)])
    with pytest.raises(Image3DError) as e:
        generate_fal(b"I", api_key="K", model="fal-ai/x", transport=t)
    assert str(e.value) == "fal fal-ai/x: completed but no model url"
    assert [c[0] for c in t.log] == ["submit", "poll"]
    assert generate_fal(b"I", api_key="K", model="m", transport=Script([("COMPLETED", "u")]))


def test_empty_download_is_refused(clock):
    with pytest.raises(Image3DError) as e:
        generate_fal(
            b"I",
            api_key="K",
            model="fal-ai/x",
            transport=Script([("OK", None), ("COMPLETED", "u")], glb=b""),
        )
    assert str(e.value) == "fal fal-ai/x: empty download"
    assert (
        generate_fal(b"I", api_key="K", model="m", transport=Script([("COMPLETED", "u")])) == b"GLB"
    )


def test_no_transport_builds_the_real_one(clock, monkeypatch):
    built = []
    monkeypatch.setattr(
        image3d, "FalTransport", lambda: built.append(Script([("COMPLETED", "u")])) or built[-1]
    )
    assert generate_fal(b"I", api_key="K", model="m") == b"GLB"
    assert len(built) == 1 and built[0].log[0][0] == "submit"
    given = Script([("COMPLETED", "u")])
    assert generate_fal(b"I", api_key="K", model="m", transport=given) == b"GLB"
    assert len(built) == 1 and given.log
    assert built[0].log[-1] == ("close",) and ("close",) not in given.log
