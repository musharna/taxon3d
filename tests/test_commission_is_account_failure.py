"""`commission._is_account_failure`, which tells our account failing (stop the run) from a model's
call failing (count it, record nothing, retry later).

Its tests went through `run_batch` with exceptions that carried a response code, so the fallback
that reads the code out of the message was never what decided, and 3 of its 23 mutants survived
mutmut (#195): either of the fallback's two forms could be lost unseen. Each test here gives one exception and compares the exact verdict, refusals beside
exceptions that are account failures.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app import commission


class _HTTPError(Exception):
    """An exception shaped like httpx's: a message, and maybe a response with a status code."""

    def __init__(self, message: str, response=None):
        super().__init__(message)
        if response is not None:
            self.response = response


@pytest.mark.parametrize("code", [401, 402, 403])
def test_a_response_with_an_account_status_is_an_account_failure(code):
    assert commission._is_account_failure(_HTTPError("no code here", NS(status_code=code))) is True


@pytest.mark.parametrize("code", [400, 404, 429, 500, 503])
def test_a_response_with_any_other_status_is_not_even_if_the_message_names_one(code):
    """The response's code is what counts; the message is read only when there is no code."""
    exc = _HTTPError("Client error '402 Payment Required' for url", NS(status_code=code))

    assert commission._is_account_failure(exc) is False
    assert commission._is_account_failure(_HTTPError("x", NS(status_code=402))) is True


def test_the_code_is_read_from_httpx_style_messages_when_there_is_no_response():
    quoted = "Client error '402 Payment Required' for url 'https://openrouter.ai/x'"
    spaced = "HTTP 401 Unauthorized"

    assert commission._is_account_failure(RuntimeError(quoted)) is True
    assert commission._is_account_failure(RuntimeError(spaced)) is True
    assert commission._is_account_failure(_HTTPError("got 403 back", NS(status_code=None))) is True


def test_a_message_naming_no_account_status_is_not_an_account_failure():
    assert commission._is_account_failure(RuntimeError("Server error '500 Internal'")) is False
    assert commission._is_account_failure(RuntimeError("timed out after 4020 ms")) is False
    assert commission._is_account_failure(RuntimeError("code 402")) is False  # no space after
    assert commission._is_account_failure(_HTTPError("x", NS())) is False  # response, no code
    assert commission._is_account_failure(RuntimeError("got 402 here")) is True
