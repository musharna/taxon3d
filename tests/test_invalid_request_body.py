"""The 422 a malformed request gets must itself be sendable, whatever the request held.

FastAPI's 422 echoes the rejected value, and its request parser accepts values its response encoder
refuses, so a body holding one was answered with a 500. tests/test_audit_boundaries.py pins a NaN
sent to /api/vote; these cover the other values and body models the same echo reached.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)  # serves /api/flag
    return TestClient(app, raise_server_exceptions=False)


UNSENDABLE = ["NaN", "Infinity", "-Infinity", "1e999", '"\\ud800"', '[{"x": NaN}]']


@pytest.mark.parametrize("value", UNSENDABLE)
@pytest.mark.parametrize(
    ("path", "field"),
    [("/api/vote", "comparison_id"), ("/api/kvote", "ballot_id"), ("/api/flag", "output_id")],
)
def test_a_value_json_cannot_carry_back_is_refused_with_a_422(client, path, field, value):
    def post(raw):
        body = f'{{"{field}": {raw}, "winner": "a"}}'
        return client.post(path, content=body, headers={"content-type": "application/json"})

    # positive control: an ordinary wrong value is refused the same way, naming the same field
    for raw in ('"abc"', value):
        r = post(raw)
        assert (r.status_code, [e["loc"] for e in r.json()["detail"]]) == (422, [["body", field]])


def test_the_422_says_which_field_and_why(client):
    r = client.post("/api/vote", json={"comparison_id": "abc", "winner": "z"})
    assert r.status_code == 422
    assert r.json() == {
        "detail": [
            {
                "type": "int_parsing",
                "loc": ["body", "comparison_id"],
                "msg": "Input should be a valid integer, unable to parse string as an integer",
            },
            {
                "type": "string_pattern_mismatch",
                "loc": ["body", "winner"],
                "msg": "String should match pattern '^(a|b|tie|bad)$'",
                "ctx": {"pattern": "^(a|b|tie|bad)$"},
            },
        ]
    }
