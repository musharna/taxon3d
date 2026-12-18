"""Correctness review of `app/indexnow.py`: edge inputs to `build_payload` and `batches`.

`build_payload` promises to "raise before spending a request on a rejection". Three inputs
broke that promise: a URL with no scheme or host became a payload with `host: ""` and
`keyLocation: ":///indexnow-key.txt"`; one URL `urlsplit` cannot parse (an unclosed IPv6
bracket) raised a ValueError naming no URL and took the whole batch with it; and a key outside
the documented 8-128 characters of [a-zA-Z0-9-] was posted, to be refused by the API as a 403.

A bad URL is one item in a batch of up to 10,000, so it is left out of the payload and logged
at ERROR by name, and the rest are still submitted. Nothing here touches the network.
"""

from __future__ import annotations

import json
import logging
import math
import re
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import config, indexnow

KEY = "abcdefgh-1234"


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )


# --- URLs the API cannot accept --------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "/relative/path",
        "example.test/a",  # no scheme: urlsplit reads the host as a path
        "ftp://example.test/a",
        "javascript:alert(1)",
        "https://",
        "https://:443/a",  # a port and no host
        "http://[bad/",  # urlsplit raises on this one
    ],
)
def test_a_url_with_no_http_host_is_left_out_and_named(bad, caplog):
    good = ["https://bio3d.test/a", "https://bio3d.test/b"]
    with caplog.at_level(logging.ERROR, logger="app.indexnow"):
        body = indexnow.build_payload([good[0], bad, good[1]], key=KEY)
    assert body == {
        "host": "bio3d.test",
        "key": KEY,
        "keyLocation": "https://bio3d.test/indexnow-key.txt",
        "urlList": good,
    }
    assert [r.levelno for r in caplog.records] == [logging.ERROR]
    assert repr(bad) in caplog.records[0].getMessage()


@pytest.mark.parametrize(
    "bad", ["", "/relative", "example.test/a", "ftp://x.test/a", "http://[bad/"]
)
def test_a_batch_of_only_unsubmittable_urls_is_refused_by_name(bad):
    """Before, a host-less batch became `{"host": "", "keyLocation": ":///indexnow-key.txt"}`
    and the request was spent finding out; an unclosed bracket raised urlsplit's own
    'Invalid IPv6 URL', which names no URL."""
    with pytest.raises(ValueError, match="no submittable URLs") as e:
        indexnow.build_payload([bad], key=KEY)
    assert repr(bad) in str(e.value)


def test_the_valid_path_still_builds_the_same_payload():
    """Positive control: absolute http(s) URLs on one host go through untouched, in order,
    duplicates included, with the key location on the URLs' own scheme."""
    urls = ["http://bio3d.test/a", "http://bio3d.test/b?x=1", "http://bio3d.test/a"]
    assert indexnow.build_payload(urls, key=KEY) == {
        "host": "bio3d.test",
        "key": KEY,
        "keyLocation": "http://bio3d.test/indexnow-key.txt",
        "urlList": urls,
    }


def test_a_port_stays_part_of_the_host_it_is_declared_with():
    body = indexnow.build_payload(["https://bio3d.test:8443/a"], key=KEY)
    assert body["host"] == "bio3d.test:8443"
    assert body["keyLocation"] == "https://bio3d.test:8443/indexnow-key.txt"


def test_an_empty_list_is_still_refused_as_empty():
    with pytest.raises(ValueError, match="no URLs to submit"):
        indexnow.build_payload([], key=KEY)


def test_two_good_hosts_are_still_refused_together():
    """A dropped bad URL must not make a mixed-host batch look single-host, nor the reverse."""
    with pytest.raises(ValueError, match="share a host"):
        indexnow.build_payload(["https://a.test/1", "/rel", "https://b.test/2"], key=KEY)


# --- the key ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "abc",  # too short
        "a" * 7,
        "a" * 129,  # too long
        "abcd efgh",  # space
        "abcdefgh_1",  # underscore
        "ключключключ",  # non-ASCII letters pass str.isalnum()
        "１２３４５６７８",  # fullwidth digits pass str.isdigit()
        "abcdefgh\n",  # `$` would match before this newline
    ],
)
def test_a_key_outside_the_protocol_is_refused_before_the_request(bad):
    """The API answers 403 for such a key, several steps from the cause."""
    with pytest.raises(ValueError, match="8-128"):
        indexnow.build_payload(["https://bio3d.test/a"], key=bad)


def test_a_configured_key_outside_the_protocol_is_refused_too(monkeypatch):
    monkeypatch.setattr(config, "INDEXNOW_KEY", "short")
    with pytest.raises(ValueError, match="8-128"):
        indexnow.build_payload(["https://bio3d.test/a"])


def test_the_refusal_does_not_echo_the_key():
    with pytest.raises(ValueError) as e:
        indexnow.build_payload(["https://bio3d.test/a"], key="not a valid key at all")
    assert "not a valid key" not in str(e.value)


@pytest.mark.parametrize("good", ["a" * 8, "A" * 128, "abc-DEF-0123", "--------"])
def test_keys_at_and_inside_the_bounds_are_accepted(good):
    assert indexnow.build_payload(["https://bio3d.test/a"], key=good)["key"] == good


def test_the_configured_key_is_used_when_none_is_passed(monkeypatch):
    monkeypatch.setattr(config, "INDEXNOW_KEY", KEY)
    assert indexnow.build_payload(["https://bio3d.test/a"])["key"] == KEY


def test_an_explicit_empty_key_is_not_replaced_by_the_configured_one(monkeypatch):
    monkeypatch.setattr(config, "INDEXNOW_KEY", KEY)
    with pytest.raises(ValueError, match="no IndexNow key"):
        indexnow.build_payload(["https://bio3d.test/a"], key="")


# --- batches ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 9_999, 10_000, 10_001, 20_000, 20_001])
def test_batch_boundaries(n):
    urls = [f"https://bio3d.test/{i}" for i in range(n)]
    sizes = [len(b) for b in indexnow.batches(urls)]
    assert sizes == [10_000] * (n // 10_000) + ([n % 10_000] if n % 10_000 else [])


# --- properties ------------------------------------------------------------------------

_KEY_RE = re.compile(r"[A-Za-z0-9-]{8,128}")
_label = st.from_regex(r"[a-z0-9]{1,12}", fullmatch=True)
_host = st.builds(lambda a, b: f"{a}.{b}", _label, st.sampled_from(["test", "org", "example"]))
_path = st.text(alphabet="abcxyz0123456789-_/?=&%é", max_size=20)
_junk = st.one_of(
    st.text(max_size=20).filter(lambda s: "://" not in s),
    st.builds(lambda h, p: f"ftp://{h}/{p}", _host, _path),
    st.just("http://[bad/"),
)


@_settings(200)
@given(st.lists(st.text(max_size=5), max_size=60), st.integers(1, 7))
def test_batches_partition_the_input_in_order(urls, cap):
    with mock.patch.object(indexnow, "MAX_URLS_PER_REQUEST", cap):
        out = list(indexnow.batches(urls))
    assert [u for b in out for u in b] == urls
    assert len(out) == math.ceil(len(urls) / cap)
    assert all(len(b) == cap for b in out[:-1])
    assert all(0 < len(b) <= cap for b in out)


@_settings(200)
@given(st.sampled_from(["http", "https"]), _host, st.lists(_path, min_size=1, max_size=15))
def test_a_single_host_batch_round_trips(scheme, host, paths):
    urls = [f"{scheme}://{host}/{p}" for p in paths]
    body = indexnow.build_payload(urls, key=KEY)
    assert body == {
        "host": host,
        "key": KEY,
        "keyLocation": f"{scheme}://{host}{indexnow.KEY_PATH}",
        "urlList": urls,
    }
    assert json.loads(json.dumps(body)) == body


@_settings(200)
@given(
    _host,
    st.lists(
        st.one_of(st.tuples(st.just(True), _path), st.tuples(st.just(False), _junk)), max_size=20
    ),
)
def test_bad_urls_never_reach_the_payload_and_never_sink_the_good_ones(host, items):
    urls = [f"https://{host}/{x}" if ok else x for ok, x in items]
    good = [u for (ok, _), u in zip(items, urls) if ok]
    if not urls:
        with pytest.raises(ValueError, match="no URLs"):
            indexnow.build_payload(urls, key=KEY)
    elif not good:
        with pytest.raises(ValueError, match="no submittable URLs"):
            indexnow.build_payload(urls, key=KEY)
    else:
        body = indexnow.build_payload(urls, key=KEY)
        assert body["urlList"] == good
        assert body["host"] == host


@_settings(300)
@given(st.one_of(st.text(max_size=140), st.from_regex(_KEY_RE, fullmatch=True)))
def test_a_key_is_accepted_exactly_when_the_protocol_allows_it(key):
    try:
        body = indexnow.build_payload(["https://bio3d.test/a"], key=key)
    except ValueError:
        assert not (key and _KEY_RE.fullmatch(key))
    else:
        assert _KEY_RE.fullmatch(key) and body["key"] == key


def test_generated_keys_are_accepted_and_distinct():
    keys = {indexnow.generate_key() for _ in range(50)}
    assert len(keys) == 50
    for k in keys:
        assert indexnow.build_payload(["https://bio3d.test/a"], key=k)["key"] == k
