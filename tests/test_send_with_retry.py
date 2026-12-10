"""`image3d._send_with_retry`, pinned to exact values (nightly mutation survivors, #195).

Ten tests reached it before. Four called it (test_image3d_aggregators.py): each replaced
`time.sleep` with a function that ignores its argument, passed `base_delay=0`, sent no
`Retry-After`, never used up the attempts, and checked one status code and a call count. The other
six drive a transport whose fake response has neither a status code nor headers. The nightly left
38 of the function's 65 mutants alive under them: how long each wait is, the default budget of
tries and delay, what the last try does, how `Retry-After` is read, and the error for a loop that
never ran could all change with no test failing.

Every test here compares the object that comes back and the whole trace: each call of the thunk
and each wait the helper asks for, in the order they happened. Waits listed apart from a count of
calls would not do: five tries sent back to back, with the waits slept afterwards, give the same
list and the same count.

The three mutants these leave alive are equivalent:

- One stores `None` instead of the caught error in `last_exc`. That name is read only after the
  loop, and with one attempt or more the loop cannot run out: its last pass re-raises the error
  or returns the response. With no attempts nothing is caught, so the store never matters.
- Two change the status a response with no `status_code` is taken to have, from 200 to `None`
  and to 201. That value is only compared with the retryable statuses and with 403, and none of
  the three is among them.

No test here reaches the network or waits: responses are built in memory, and inside
`app.image3d` the `time` module is replaced by a recorder.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from app import image3d
from app.image3d import Image3DError

# The statuses the helper asks again about. 403 is one of them on the first two tries only.
RETRIED = [429, 500, 502, 503, 504, 403]

# The default budget used up: five tries, and between them waits of 2 s that double each time.
FIVE_TRIES = ["call", 2.0, "call", 4.0, "call", 8.0, "call", 16.0, "call"]


@pytest.fixture
def trace(monkeypatch):
    """What the helper did, in order: "call" for each call of the thunk, and for each wait the
    seconds it asked for, in place of the wait itself.

    Only the name `time` inside app.image3d is replaced, not `time.sleep` for the whole process,
    so a sleep made by any other code cannot land in the trace.
    """
    events: list = []
    monkeypatch.setattr(image3d, "time", SimpleNamespace(sleep=events.append))
    return events


class _Script:
    """The thunk under retry: each call is written to the trace and plays the next step, raising
    it if it is an exception and returning it otherwise. A call past the last step fails the
    test, so one try too many cannot pass for a retry."""

    def __init__(self, trace, *steps):
        self._trace = trace
        self._steps = steps
        self._played = 0

    def __call__(self):
        self._trace.append("call")
        assert self._played < len(self._steps), (
            f"call {self._played + 1} of {len(self._steps)} scripted"
        )
        step = self._steps[self._played]
        self._played += 1
        if isinstance(step, BaseException):
            raise step
        return step


def _resp(status: int, retry_after: bytes | None = None, *, name: bytes = b"Retry-After"):
    """A real httpx response, its header given as the bytes a server would send."""
    return httpx.Response(status, headers=[] if retry_after is None else [(name, retry_after)])


def test_a_status_that_is_not_retried_is_returned_at_once(trace):
    """Every status from 100 to 599 but the five retried ones and 403. That takes in 501, 505 and
    a gateway's 52x, which are 5xx too, and 408, 409 and 425."""
    for status in range(100, 600):
        if status in RETRIED:
            continue
        trace.clear()
        only = _resp(status)
        assert image3d._send_with_retry(_Script(trace, only)) is only, status
        assert trace == ["call"], status

    # behind a 503 such a reply is reached on the second try, so a retry would have shown
    trace.clear()
    behind = _resp(501)
    assert image3d._send_with_retry(_Script(trace, _resp(503), behind)) is behind
    assert trace == ["call", 2.0, "call"]


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_each_retryable_status_is_asked_again_after_the_first_backoff(trace, status):
    ok = _resp(200)
    assert image3d._send_with_retry(_Script(trace, _resp(status), ok)) is ok
    assert trace == ["call", 2.0, "call"]


def test_a_status_that_never_clears_comes_back_after_five_tries_and_four_doubling_waits(trace):
    last = _resp(503)
    script = _Script(trace, _resp(503), _resp(503), _resp(503), _resp(503), last)
    # the fifth response itself, for the caller's own raise_for_status
    assert image3d._send_with_retry(script) is last
    assert trace == FIVE_TRIES  # each wait falls between two tries; none follows the last

    # one that clears on the fifth try is returned after the same four waits
    trace.clear()
    ok = _resp(200)
    script = _Script(trace, _resp(503), _resp(503), _resp(503), _resp(503), ok)
    assert image3d._send_with_retry(script) is ok
    assert trace == FIVE_TRIES


def test_a_transport_error_that_never_clears_is_raised_after_five_tries_and_four_waits(trace):
    errors = [httpx.ReadError(f"reset {n}") for n in range(5)]
    with pytest.raises(httpx.ReadError) as raised:
        image3d._send_with_retry(_Script(trace, *errors))
    assert raised.value is errors[4]
    assert trace == FIVE_TRIES  # no wait after the last try

    # the same error once is waited out, and the response that follows is returned
    trace.clear()
    ok = _resp(200)
    assert image3d._send_with_retry(_Script(trace, httpx.ReadError("reset"), ok)) is ok
    assert trace == ["call", 2.0, "call"]


@pytest.mark.parametrize(
    "kind",
    [
        httpx.ConnectTimeout,
        httpx.ReadTimeout,
        httpx.WriteTimeout,
        httpx.PoolTimeout,
        httpx.ConnectError,
        httpx.ReadError,
        httpx.WriteError,
        httpx.CloseError,
        httpx.RemoteProtocolError,
        httpx.ProxyError,
    ],
)
def test_a_timeout_a_network_error_a_dropped_reply_and_a_proxy_error_are_each_waited_out(
    trace, kind
):
    """The transport errors another try can cure. `LocalProtocolError` and `UnsupportedProtocol`
    are transport errors as well and are waited out the same way today, though no second try can
    cure a request that was wrong when it was built; that is left unpinned here."""
    ok = _resp(200)
    assert image3d._send_with_retry(_Script(trace, kind("gone"), ok)) is ok
    assert trace == ["call", 2.0, "call"]


@pytest.mark.parametrize(
    "error",
    [
        httpx.DecodingError("bad gzip"),
        httpx.TooManyRedirects("loop"),
        OSError("disk"),
        ValueError("bad"),
        KeyError("missing"),
        RuntimeError("boom"),
    ],
    ids=["undecodable-body", "redirect-loop", "os-error", "value-error", "key-error", "runtime"],
)
def test_an_error_that_is_not_a_transport_error_is_raised_at_once(trace, error):
    with pytest.raises(type(error)) as raised:
        image3d._send_with_retry(_Script(trace, error, _resp(200)))
    assert raised.value is error
    assert trace == ["call"]

    # a timeout is a transport error: it is waited out and the response returned
    trace.clear()
    ok = _resp(200)
    assert image3d._send_with_retry(_Script(trace, httpx.ReadTimeout("slow"), ok)) is ok
    assert trace == ["call", 2.0, "call"]


def test_attempts_and_base_delay_set_the_number_of_tries_and_the_waits(trace):
    last = _resp(502)
    script = _Script(trace, _resp(502), _resp(502), last)
    assert image3d._send_with_retry(script, attempts=3, base_delay=0.5) is last
    assert trace == ["call", 0.5, "call", 1.0, "call"]

    # the same budget when the third try answers
    trace.clear()
    ok = _resp(200)
    script = _Script(trace, _resp(502), _resp(502), ok)
    assert image3d._send_with_retry(script, attempts=3, base_delay=0.5) is ok
    assert trace == ["call", 0.5, "call", 1.0, "call"]

    # a Retry-After is the provider's number: base_delay does not scale it
    trace.clear()
    script = _Script(trace, _resp(502, b"7"), ok)
    assert image3d._send_with_retry(script, attempts=3, base_delay=0.5) is ok
    assert trace == ["call", 7.0, "call"]


@pytest.mark.parametrize("failed_by", ["status", "error"])
def test_the_backoff_goes_on_doubling_for_as_many_tries_as_are_asked_for(trace, failed_by):
    """Neither backoff has a ceiling: an eighth try comes after a wait of 128 s."""
    failures = [
        _resp(503) if failed_by == "status" else httpx.ReadError(f"reset {n}") for n in range(7)
    ]
    ok = _resp(200)
    assert image3d._send_with_retry(_Script(trace, *failures, ok), attempts=8) is ok
    assert trace == [*FIVE_TRIES, 32.0, "call", 64.0, "call", 128.0, "call"]


def test_the_wait_doubles_with_each_try_whether_it_failed_by_error_or_by_status(trace):
    ok = _resp(200)
    script = _Script(
        trace, httpx.ConnectError("refused"), _resp(503), httpx.ReadTimeout("slow"), _resp(429), ok
    )
    assert image3d._send_with_retry(script) is ok
    assert trace == FIVE_TRIES


def test_with_no_attempts_nothing_is_called_and_the_error_names_the_exhausted_loop(trace):
    with pytest.raises(Image3DError) as raised:
        image3d._send_with_retry(_Script(trace), attempts=0)
    assert raised.value.args == ("retry loop exhausted without a response",)
    assert trace == []

    # one attempt is one call, and its response comes back with no wait
    ok = _resp(200)
    assert image3d._send_with_retry(_Script(trace, ok), attempts=1) is ok
    assert trace == ["call"]


def test_with_one_attempt_a_failure_comes_straight_back_with_no_wait_and_no_second_try(trace):
    only = _resp(503)
    assert image3d._send_with_retry(_Script(trace, only), attempts=1) is only
    assert trace == ["call"]

    trace.clear()
    error = httpx.ReadError("reset")
    with pytest.raises(httpx.ReadError) as raised:
        image3d._send_with_retry(_Script(trace, error), attempts=1)
    assert raised.value is error
    assert trace == ["call"]

    # a second attempt is what buys the wait and the second try
    trace.clear()
    ok = _resp(200)
    assert image3d._send_with_retry(_Script(trace, _resp(503), ok), attempts=2) is ok
    assert trace == ["call", 2.0, "call"]


@pytest.mark.parametrize("status", RETRIED)
@pytest.mark.parametrize(
    ("header", "seconds"), [(b"0", 0.0), (b"7", 7.0), (b"007", 7.0), (b"60", 60.0)]
)
def test_a_retry_after_in_whole_seconds_is_the_wait_in_place_of_the_backoff(
    trace, status, header, seconds
):
    ok = _resp(200)
    assert image3d._send_with_retry(_Script(trace, _resp(status, header), ok)) is ok
    assert trace == ["call", seconds, "call"]


def test_retry_after_is_read_from_each_response_and_the_backoff_keeps_its_place(trace):
    ok = _resp(200)
    script = _Script(trace, _resp(503, b"7"), _resp(503), _resp(503, b"3"), ok)
    assert image3d._send_with_retry(script) is ok
    # the second response names no wait: it gets the second backoff (4 s), not the first again
    assert trace == ["call", 7.0, "call", 4.0, "call", 3.0, "call"]


def test_the_header_is_found_however_its_name_is_spelled(trace):
    """httpx matches a header's name without regard to case, so one sent in lower case is read
    the same."""
    ok = _resp(200)
    script = _Script(trace, _resp(429, b"7", name=b"retry-after"), ok)
    assert image3d._send_with_retry(script) is ok
    assert trace == ["call", 7.0, "call"]


def test_a_response_whose_headers_are_a_plain_dict_is_asked_for_retry_after_by_that_name(trace):
    """Not every response is an httpx one: a unit test's fake may carry a dict, which matches a
    name exactly. This pins the spelling the helper asks for."""
    ok = SimpleNamespace(status_code=200, headers={})
    first = SimpleNamespace(status_code=429, headers={"Retry-After": "7"})
    assert image3d._send_with_retry(_Script(trace, first, ok)) is ok
    assert trace == ["call", 7.0, "call"]

    # such a fake may hand over the number itself in place of its text
    trace.clear()
    first = SimpleNamespace(status_code=429, headers={"Retry-After": 7})
    assert image3d._send_with_retry(_Script(trace, first, ok)) is ok
    assert trace == ["call", 7.0, "call"]


@pytest.mark.parametrize("status", RETRIED)
@pytest.mark.parametrize(
    "header",
    [b"Wed, 21 Oct 2026 07:28:00 GMT", b"1.5", b"-1", b""],
    ids=["a-date", "a-fraction", "negative", "empty"],
)
def test_a_retry_after_that_is_not_whole_seconds_leaves_the_backoff_in_place(trace, status, header):
    """The odd header rides on the second reply, where the backoff has moved on to 4 s: a wait of
    2 s there would be the first delay over again, not the backoff."""
    ok = _resp(200)
    script = _Script(trace, _resp(status), _resp(status, header), ok)
    assert image3d._send_with_retry(script) is ok
    assert trace == ["call", 2.0, "call", 4.0, "call"]

    # whole seconds in the same place are the wait
    trace.clear()
    script = _Script(trace, _resp(status), _resp(status, b"7"), ok)
    assert image3d._send_with_retry(script) is ok
    assert trace == ["call", 2.0, "call", 7.0, "call"]


def test_a_retryable_response_with_no_headers_at_all_waits_the_backoff(trace):
    ok = SimpleNamespace(status_code=200)
    assert image3d._send_with_retry(_Script(trace, SimpleNamespace(status_code=503), ok)) is ok
    assert trace == ["call", 2.0, "call"]

    # the same object with headers that name a wait gets that wait
    trace.clear()
    first = SimpleNamespace(status_code=503, headers={"Retry-After": "7"})
    assert image3d._send_with_retry(_Script(trace, first, ok)) is ok
    assert trace == ["call", 7.0, "call"]


def test_a_response_with_no_status_code_is_returned_at_once(trace):
    """What the transports' unit tests hand in: an object with no status code and no headers."""
    bare = object()
    assert image3d._send_with_retry(_Script(trace, bare)) is bare
    assert trace == ["call"]

    # an object that does carry a retryable status is asked again
    trace.clear()
    script = _Script(trace, SimpleNamespace(status_code=503), bare)
    assert image3d._send_with_retry(script) is bare
    assert trace == ["call", 2.0, "call"]


def test_a_403_is_asked_again_twice_and_the_third_one_is_returned(trace):
    third = _resp(403)
    script = _Script(trace, _resp(403), _resp(403), third)
    assert image3d._send_with_retry(script) is third  # a locked account: three tries, not five
    assert trace == ["call", 2.0, "call", 4.0, "call"]

    # fal's lock flap: two 403s, then the response that was wanted
    trace.clear()
    ok = _resp(200)
    assert image3d._send_with_retry(_Script(trace, _resp(403), _resp(403), ok)) is ok
    assert trace == ["call", 2.0, "call", 4.0, "call"]


@pytest.mark.parametrize("status", RETRIED)
@pytest.mark.parametrize(
    "header",
    [b"\xb2", b"\xc2\xb2", b"1\xb2", b"\xb9\xb2\xb3", b"\xe2\x91\xa0", b"\xd9\xa3"],
    ids=[
        "superscript-two-as-latin-1",
        "superscript-two-as-utf-8",
        "one-then-superscript-two",
        "three-superscripts",
        "circled-one",
        "arabic-indic-three",
    ],
)
def test_digits_that_are_not_ascii_are_not_a_retry_after_and_leave_the_backoff_in_place(
    trace, status, header
):
    """Regression (#195). `str.isdigit()` is true of "²" and "①", which `float()` cannot read, so
    a retryable reply carrying one ended the retry with a ValueError instead of a wait.
    delay-seconds is ASCII digits (RFC 9110, 10.2.3); anything else is not a wait the provider
    named. The odd header rides on the second reply, where the backoff is 4 s."""
    odd = _resp(status, header)
    value = odd.headers["Retry-After"]
    assert value.isdigit() and not value.isascii()  # the trap: isdigit() alone lets it through
    ok = _resp(200)
    assert image3d._send_with_retry(_Script(trace, _resp(status), odd, ok)) is ok
    assert trace == ["call", 2.0, "call", 4.0, "call"]

    # ASCII digits in the same place are still the wait
    trace.clear()
    script = _Script(trace, _resp(status), _resp(status, b"7"), ok)
    assert image3d._send_with_retry(script) is ok
    assert trace == ["call", 2.0, "call", 7.0, "call"]


@pytest.mark.parametrize("status", RETRIED)
@pytest.mark.parametrize(
    "header",
    [b"61", b"3600", b"9223372037", b"9" * 4301],
    ids=["a-second-over", "an-hour", "past-what-sleep-accepts", "more-digits-than-int-reads"],
)
def test_a_retry_after_of_more_than_a_minute_is_a_wait_of_one_minute(trace, status, header):
    """Regression (#195). The provider's number was the wait whatever it said: a maintenance
    page's `Retry-After: 3600` was an hour's sleep on each retry, and from 9223372037 up the real
    `time.sleep` raised OverflowError instead of sleeping. (4301 digits are one more than `int()`
    reads by default; `float()` reads any number of them.)"""
    ok = _resp(200)
    assert image3d._send_with_retry(_Script(trace, _resp(status, header), ok)) is ok
    assert trace == ["call", 60.0, "call"]

    # up to a minute, the provider's own number is still the wait
    trace.clear()
    script = _Script(trace, _resp(status, b"59"), _resp(status, b"60"), ok)
    assert image3d._send_with_retry(script) is ok
    assert trace == ["call", 59.0, "call", 60.0, "call"]


def test_a_provider_that_asks_for_an_hour_every_time_gets_four_minutes_in_all(trace):
    """Regression (#195): four hours used to pass before this 503 came back to the caller."""
    four_minutes = ["call", 60.0, "call", 60.0, "call", 60.0, "call", 60.0, "call"]
    last = _resp(503, b"3600")
    script = _Script(trace, *[_resp(503, b"3600") for _ in range(4)], last)
    assert image3d._send_with_retry(script) is last
    assert trace == four_minutes

    # and if it answers on the fifth try, that answer is returned after the same four minutes
    trace.clear()
    ok = _resp(200)
    script = _Script(trace, *[_resp(503, b"3600") for _ in range(4)], ok)
    assert image3d._send_with_retry(script) is ok
    assert trace == four_minutes

    # the cap does not hang on the default budget: with two attempts the one wait is a minute too
    trace.clear()
    script = _Script(trace, _resp(503, b"3600"), ok)
    assert image3d._send_with_retry(script, attempts=2, base_delay=0.5) is ok
    assert trace == ["call", 60.0, "call"]
