"""Exact-value tests for `agentic.vision_complete` (#195).

The one older test (tests/test_agentic_vision.py) read the reply, the text part, the image
part's type and the URL's prefix, and the Authorization header, and never made `post` fail, so
28 of the function's 66 mutants survived the nightly: the model, role and token-budget keys,
the URL and timeout of the request, the image bytes in the data URL, the default token budget
and retry count, and every line of the retry loop (how many attempts, the backoff, which error
is re-raised, and the refusal of `max_retries < 1`) could change with no test failing.

These compare every request `post` receives, every backoff the loop sleeps, the reply returned
and the exact error raised. `post` is a stand-in returning real `httpx.Response`s (no network),
and `time.sleep` is replaced for every test so a backoff that reached the real clock is seen
rather than slept."""

import httpx
import pytest

from app import agentic

URL = "https://openrouter.ai/api/v1/chat/completions"
PNG = b"\x89PNG\r\n\x1a\nIHDR"
PNG_URL = "data:image/png;base64,iVBORw0KGgpJSERS"  # base64 of PNG, written out by hand


def _request(model="openai/gpt-5.1", prompt="critique this", max_tokens=32000, key="sk-test"):
    """The one request every attempt must send, spelt out in full."""
    return {
        "url": URL,
        "headers": {"Authorization": f"Bearer {key}"},
        "json": {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": PNG_URL}},
                    ],
                }
            ],
            "max_tokens": max_tokens,
        },
        "timeout": 180,
    }


def _ok(text):
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": text}}]},
        request=httpx.Request("POST", URL),
    )


def _status(code):
    return httpx.Response(code, json={"error": "x"}, request=httpx.Request("POST", URL))


class _Post:
    """Stand-in for httpx.post: records each call, then plays its script in order. A script
    entry that is an exception is raised (a transport failure); anything else is returned."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = []

    def __call__(self, url, *, headers, json, timeout):
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


@pytest.fixture(autouse=True)
def real_sleeps(monkeypatch):
    """Every call that reaches time.sleep, recorded instead of slept."""
    seen = []
    monkeypatch.setattr(agentic.time, "sleep", seen.append)
    return seen


def test_the_whole_request_and_the_reply(real_sleeps):
    post = _Post(_ok("IMPROVED SCRIPT"))
    sleeps = []

    out = agentic.vision_complete(
        post, "openai/gpt-5.1", "critique this", PNG, api_key="sk-test", sleep_fn=sleeps.append
    )

    assert out == "IMPROVED SCRIPT"
    assert post.calls == [_request()]
    assert sleeps == []
    assert real_sleeps == []


def test_model_prompt_and_token_budget_are_sent_as_given(real_sleeps):
    post = _Post(_ok("another reply"))

    out = agentic.vision_complete(
        post, "anthropic/claude-x", "look again", PNG, api_key="k2", max_tokens=512
    )

    assert out == "another reply"
    assert post.calls == [
        _request(model="anthropic/claude-x", prompt="look again", max_tokens=512, key="k2")
    ]
    assert real_sleeps == []


def test_a_failed_attempt_is_retried_after_a_doubling_backoff(real_sleeps):
    # A 429, then a transport error, then the reply: three identical requests, a 1 s and a 2 s
    # backoff between them, and the reply returned.
    post = _Post(_status(429), httpx.ConnectError("reset"), _ok("third time"))
    sleeps = []

    out = agentic.vision_complete(
        post, "openai/gpt-5.1", "critique this", PNG, api_key="sk-test", sleep_fn=sleeps.append
    )

    assert out == "third time"
    assert post.calls == [_request()] * 3
    assert sleeps == [1, 2]
    assert real_sleeps == []


def test_the_backoff_doubles_on_every_attempt_but_the_last(real_sleeps):
    post = _Post(*[_status(503)] * 5)
    sleeps = []

    with pytest.raises(httpx.HTTPStatusError) as caught:
        agentic.vision_complete(
            post, "m", "p", PNG, api_key="sk-test", max_retries=5, sleep_fn=sleeps.append
        )

    assert caught.value.response.status_code == 503
    assert len(post.calls) == 5
    assert sleeps == [1, 2, 4, 8]
    assert real_sleeps == []

    # Control: the same budget is enough when the fifth attempt answers.
    post = _Post(*[_status(503)] * 4, _ok("fifth"))
    sleeps = []
    assert (
        agentic.vision_complete(
            post, "m", "p", PNG, api_key="sk-test", max_retries=5, sleep_fn=sleeps.append
        )
        == "fifth"
    )
    assert len(post.calls) == 5
    assert sleeps == [1, 2, 4, 8]


def test_three_attempts_by_default_then_the_last_error_is_raised(real_sleeps):
    first, second, last = (
        httpx.ConnectError("one"),
        httpx.ReadTimeout("two"),
        httpx.ConnectError("three"),
    )
    post = _Post(first, second, last)
    sleeps = []

    with pytest.raises(httpx.ConnectError) as caught:
        agentic.vision_complete(post, "m", "p", PNG, api_key="sk-test", sleep_fn=sleeps.append)

    assert caught.value is last
    assert post.calls == [_request(model="m", prompt="p")] * 3
    assert sleeps == [1, 2]  # no backoff after the last attempt: nothing follows it
    assert real_sleeps == []

    # Control: the third default attempt is made, and its reply is returned.
    post = _Post(httpx.ConnectError("one"), httpx.ConnectError("two"), _ok("made it"))
    sleeps = []
    assert (
        agentic.vision_complete(post, "m", "p", PNG, api_key="sk-test", sleep_fn=sleeps.append)
        == "made it"
    )
    assert len(post.calls) == 3
    assert sleeps == [1, 2]


def test_one_attempt_fails_without_a_backoff(real_sleeps):
    boom = httpx.ConnectError("down")
    post = _Post(boom)
    sleeps = []

    with pytest.raises(httpx.ConnectError) as caught:
        agentic.vision_complete(
            post, "m", "p", PNG, api_key="sk-test", max_retries=1, sleep_fn=sleeps.append
        )

    assert caught.value is boom
    assert len(post.calls) == 1
    assert sleeps == []

    # Control: one attempt that answers returns, again with no backoff.
    post = _Post(_ok("once"))
    assert (
        agentic.vision_complete(
            post, "m", "p", PNG, api_key="sk-test", max_retries=1, sleep_fn=sleeps.append
        )
        == "once"
    )
    assert len(post.calls) == 1
    assert sleeps == []
    assert real_sleeps == []


def test_no_attempts_is_refused_by_name_and_one_is_not(real_sleeps):
    post = _Post()
    sleeps = []

    with pytest.raises(RuntimeError) as caught:
        agentic.vision_complete(
            post, "m", "p", PNG, api_key="sk-test", max_retries=0, sleep_fn=sleeps.append
        )

    assert str(caught.value) == "vision_complete: max_retries must be >= 1"
    assert post.calls == []
    assert sleeps == []

    # Control: the smallest budget it accepts makes its one call.
    post = _Post(_ok("fine"))
    assert (
        agentic.vision_complete(
            post, "m", "p", PNG, api_key="sk-test", max_retries=1, sleep_fn=sleeps.append
        )
        == "fine"
    )
    assert post.calls == [_request(model="m", prompt="p")]
    assert real_sleeps == []


def test_without_a_sleep_fn_the_backoff_uses_time_sleep(real_sleeps):
    post = _Post(_status(500), _ok("after a real wait"))

    out = agentic.vision_complete(post, "m", "p", PNG, api_key="sk-test")

    assert out == "after a real wait"
    assert len(post.calls) == 2
    assert real_sleeps == [1]
