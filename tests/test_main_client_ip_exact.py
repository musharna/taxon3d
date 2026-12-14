"""`app.main._client_ip` on a real Starlette request, every edge trusted (#195 sweep).

tests/test_client_ip_trust.py drives `_client_ip` with a stand-in whose `headers.get` brings its
own "" default, so a lookup that lost its default passed there. A real request's headers return
None for a missing header, and the function must still fall through to the next source.
"""

from __future__ import annotations

import pytest
from starlette.requests import Request

from app import config
from app.main import _client_ip

PEER = "10.0.0.1"


def _request(headers: dict[str, str], client=(PEER, 50000)) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
            "client": client,
        }
    )


@pytest.fixture(autouse=True)
def _every_edge_trusted(monkeypatch):
    monkeypatch.setattr(config, "BEHIND_CLOUDFLARE", True, raising=False)
    monkeypatch.setattr(config, "TRUST_FLY_CLIENT_IP", True, raising=False)
    monkeypatch.setattr(config, "TRUST_FORWARDED_FOR", True, raising=False)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        # Each trusted header in turn, the one before it absent (not blank: ABSENT).
        (
            {"CF-Connecting-IP": " 203.0.113.7 ", "Fly-Client-IP": "x", "X-Forwarded-For": "y"},
            "203.0.113.7",
        ),
        ({"Fly-Client-IP": " 203.0.113.8 ", "X-Forwarded-For": "y"}, "203.0.113.8"),
        ({"X-Forwarded-For": " 203.0.113.9,10.9.9.9 "}, "203.0.113.9"),
        # None of them sent: the socket peer, not a placeholder and not a crash.
        ({}, PEER),
    ],
)
def test_each_source_in_order_with_the_earlier_ones_absent(headers, expected):
    assert _client_ip(_request(headers)) == expected


def test_no_header_and_no_peer_is_unknown():
    assert _client_ip(_request({}, client=None)) == "unknown"
    # Positive control: the same request with a peer reports the peer.
    assert _client_ip(_request({})) == PEER
