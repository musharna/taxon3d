"""generate_nvs pinned exactly (#195): every call, every sleep on a fake clock, every message.

No network: the transport is a scripted recorder. `time.monotonic` and `time.sleep` are one
fake clock, so the wall-clock budget is checked to the second and a loop that never ends
raises instead of hanging.
"""

import io

import httpx
import pytest
from PIL import Image

from app import image3d
from app.image3d import Image3DError, generate_nvs


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """A real transport, built by a fault in the code under test, fails here instead of connecting."""

    def refuse(self, request):
        raise AssertionError(f"real network call to {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


VIEWS = [b"v%d" % i for i in range(8)]


class Clock:
    def __init__(self):
        self.now = 700.0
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
    """An NVS transport that records each call; each poll may spend `poll_cost` seconds."""

    def __init__(self, polls, clock=None, poll_cost=0):
        self.polls = list(polls)
        self.clock, self.poll_cost = clock, poll_cost
        self.log = []

    def __enter__(self):  # only a transport generate_* built itself is entered, then closed
        return self

    def __exit__(self, *exc):
        self.log.append(("close",))

    def submit(self, *args):
        self.log.append(("submit",) + args)
        return {"get_url": "g"}

    def poll(self, req, api_key):
        self.log.append(("poll", req, api_key))
        if self.clock:
            self.clock.now += self.poll_cost
        return self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]


def run(t, **kw):
    return generate_nvs(b"IMG", api_key="K", model="o/zero", transport=t, **kw)


def test_every_call_is_recorded_and_six_views_kept_by_default(clock):
    t = Script([("starting", None), ("processing", None), ("succeeded", VIEWS)])
    assert run(t) == VIEWS[:6]
    assert t.log == [
        ("submit", b"IMG", "o/zero", "K"),
        ("poll", {"get_url": "g"}, "K"),
        ("poll", {"get_url": "g"}, "K"),
        ("poll", {"get_url": "g"}, "K"),
    ]
    assert clock.slept == [5, 5]


def test_n_views_and_grid_reach_the_normaliser(clock):
    assert run(Script([("succeeded", VIEWS)]), n_views=3) == VIEWS[:3]
    im = Image.new("RGB", (6, 2))
    im.putdata([(x, y, 0) for y in range(2) for x in range(6)])
    buf = io.BytesIO()
    im.save(buf, "PNG")
    tiles = run(Script([("succeeded", [buf.getvalue()])]), n_views=3, grid=(3, 1))
    assert [Image.open(io.BytesIO(t)).tobytes() for t in tiles] == [
        bytes(v for y in range(2) for x in range(x0, x0 + 2) for v in (x, y, 0)) for x0 in (0, 2, 4)
    ]


def test_default_budget_is_300s_in_5s_sleeps(clock):
    with pytest.raises(Image3DError) as e:
        run(Script([("processing", None)]))
    assert str(e.value) == "NVS o/zero: timed out after 300s"
    assert clock.slept == [5] * 60
    clock.slept.clear()
    assert run(Script([("processing", None)] * 60 + [("succeeded", VIEWS)])) == VIEWS[:6]
    assert clock.slept == [5] * 60


def test_budget_counts_time_spent_inside_poll(clock):
    t = Script([("processing", None)], clock=clock, poll_cost=4)
    with pytest.raises(Image3DError) as e:
        run(t, timeout_s=10, poll_interval_s=1)
    assert str(e.value) == "NVS o/zero: timed out after 10s"
    assert clock.slept == [1, 1]  # polls end at 4, 9, 14 s: the third is past the budget
    clock.slept.clear()
    ok = Script([("processing", None)] * 2 + [("succeeded", VIEWS)], clock=clock, poll_cost=4)
    assert run(ok, timeout_s=10, poll_interval_s=1) == VIEWS[:6]
    assert clock.slept == [1, 1]


def test_status_is_matched_case_insensitively_and_reported_as_sent(clock):
    with pytest.raises(Image3DError) as e:
        run(Script([("Processing", None), ("FAILED", None)]), poll_interval_s=2)
    assert str(e.value) == "NVS o/zero: FAILED"
    assert clock.slept == [2]
    assert run(Script([("Succeeded", VIEWS)])) == VIEWS[:6]


def test_a_missing_status_keeps_polling(clock):
    assert (
        run(Script([(None, None), ("", None), ("succeeded", VIEWS)]), poll_interval_s=3)
        == VIEWS[:6]
    )
    assert clock.slept == [3, 3]


@pytest.mark.parametrize("outs", [None, []])
def test_success_without_images_is_refused(clock, outs):
    t = Script([("succeeded", outs)])
    with pytest.raises(Image3DError) as e:
        run(t)
    assert str(e.value) == "NVS o/zero: succeeded but no output images"
    assert [c[0] for c in t.log] == ["submit", "poll"]
    assert run(Script([("succeeded", VIEWS)])) == VIEWS[:6]


def test_no_transport_builds_the_real_one(clock, monkeypatch):
    built = []
    monkeypatch.setattr(
        image3d,
        "NvsReplicateTransport",
        lambda: built.append(Script([("succeeded", VIEWS)])) or built[-1],
    )
    assert generate_nvs(b"I", api_key="K", model="m") == VIEWS[:6]
    assert len(built) == 1 and built[0].log[0] == ("submit", b"I", "m", "K")
    given = Script([("succeeded", VIEWS)])
    assert run(given) == VIEWS[:6]
    assert len(built) == 1 and given.log
    assert built[0].log[-1] == ("close",) and ("close",) not in given.log
