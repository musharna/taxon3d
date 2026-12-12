"""`commission.openrouter_complete`, the one call every commissioned model is reached through.

The nightly (#195) left 26 of its mutants alive. Its tests read the URL, the model and the key off
the request, counted attempts and sleeps, and checked that some RuntimeError came out, so the rest
of the request (the message's role and keys, `max_tokens` and its default, the temperature key,
the timeout), the backoff's values, the default sleep, the default retry count, the error that is
re-raised and the refusal of `max_retries < 1` could all change unseen.

Here `post` is a stand-in that records every request whole and answers from a script: a reply,
an HTTP error, or a transport error. Every request is compared with a literal, as is every sleep
and the exact error raised, and each failure sits beside a call that succeeds. No network.
"""

from __future__ import annotations

import pytest

from app import commission

_URL = "https://openrouter.ai/api/v1/chat/completions"


class _Reply:
    def __init__(self, body=None, error=None):
        self.body, self.error = body, error

    def raise_for_status(self):
        if self.error is not None:
            raise self.error

    def json(self):
        return self.body


def _ok(content: str) -> _Reply:
    return _Reply({"choices": [{"message": {"role": "assistant", "content": content}}]})


class _Post:
    """Records each request; answers with the next scripted item (raised if an exception)."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[tuple] = []

    def __call__(self, *args, **kwargs):
        self.requests.append((args, kwargs))
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _request(payload: dict, key: str = "sk-test") -> tuple:
    return (
        (_URL,),
        {"headers": {"Authorization": f"Bearer {key}"}, "json": payload, "timeout": 180},
    )


def test_one_call_sends_the_whole_request_and_returns_the_first_choices_text():
    post = _Post(_ok("import bpy"))
    slept: list = []

    out = commission.openrouter_complete(
        post,
        "anthropic/claude-opus-4.8",
        "make a fly agaric",
        api_key="sk-test",
        sleep_fn=slept.append,
    )

    assert out == "import bpy"
    assert post.requests == [
        _request(
            {
                "model": "anthropic/claude-opus-4.8",
                "messages": [{"role": "user", "content": "make a fly agaric"}],
                "max_tokens": 32000,
            }
        )
    ]
    assert slept == []


def test_the_token_budget_and_a_temperature_are_sent_when_given():
    post = _Post(_ok("x = 1"), _ok("y = 2"))

    assert (
        commission.openrouter_complete(
            post, "m", "p", api_key="k", max_tokens=1234, temperature=0.0
        )
        == "x = 1"
    )
    assert commission.openrouter_complete(post, "m", "p", api_key="k", temperature=0.7) == "y = 2"
    assert [kwargs["json"] for _, kwargs in post.requests] == [
        {
            "model": "m",
            "messages": [{"role": "user", "content": "p"}],
            "max_tokens": 1234,
            "temperature": 0.0,  # zero is a temperature, not "unset"
        },
        {
            "model": "m",
            "messages": [{"role": "user", "content": "p"}],
            "max_tokens": 32000,
            "temperature": 0.7,
        },
    ]


def test_only_the_first_choice_is_read():
    body = {
        "choices": [
            {"message": {"content": "first"}},
            {"message": {"content": "second"}},
        ]
    }

    assert commission.openrouter_complete(_Post(_Reply(body)), "m", "p", api_key="k") == "first"


def test_failures_are_retried_with_doubling_backoff_and_the_answer_returned():
    http_error = RuntimeError("Server error '503 Service Unavailable'")
    post = _Post(
        ConnectionError("reset"), _Reply(error=http_error), _Reply({"no": "choices"}), _ok("ok")
    )
    slept: list = []

    out = commission.openrouter_complete(
        post, "m", "p", api_key="k", max_retries=4, sleep_fn=slept.append
    )

    assert out == "ok"
    assert slept == [1, 2, 4]
    assert (
        post.requests
        == [
            _request(
                {"model": "m", "messages": [{"role": "user", "content": "p"}], "max_tokens": 32000},
                key="k",
            )
        ]
        * 4
    )


def test_when_every_attempt_fails_the_last_error_is_raised_with_no_sleep_after_it():
    last = ConnectionError("third")
    post = _Post(TimeoutError("first"), RuntimeError("second"), last)
    slept: list = []

    with pytest.raises(ConnectionError) as caught:
        commission.openrouter_complete(post, "m", "p", api_key="k", sleep_fn=slept.append)

    assert caught.value is last
    assert len(post.requests) == 3  # the default is three attempts
    assert slept == [1, 2]
    assert commission.openrouter_complete(_Post(_ok("fine")), "m", "p", api_key="k") == "fine"


def test_without_a_sleep_function_the_backoff_sleeps_with_time_sleep(monkeypatch):
    import time

    slept: list = []
    monkeypatch.setattr(time, "sleep", slept.append)
    post = _Post(RuntimeError("a"), RuntimeError("b"), _ok("done"))

    assert commission.openrouter_complete(post, "m", "p", api_key="k") == "done"
    assert slept == [1, 2]


def test_fewer_than_one_attempt_is_refused_without_a_call():
    post = _Post(_ok("never"))

    with pytest.raises(RuntimeError) as caught:
        commission.openrouter_complete(post, "m", "p", api_key="k", max_retries=0)

    assert str(caught.value) == "openrouter_complete: max_retries must be >= 1"
    assert post.requests == []
    assert commission.openrouter_complete(post, "m", "p", api_key="k", max_retries=1) == "never"
