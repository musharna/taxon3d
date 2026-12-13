"""Exact values for `recon_service._default_scorer`, the live scorer the batch path calls.

With scoring off (the public instance) it refuses with ScoringDisabled and never reaches the
network; with scoring on it hands the GLB bytes, the slug as a string and the configured scorer
URL to `recon_client.score_output` and returns that card unchanged. `score_output` is a
recorder here: no HTTP request is made.
"""

from __future__ import annotations

import pytest

from app import config, recon_service


@pytest.fixture
def calls(monkeypatch):
    log = []

    def fake_score_output(glb_bytes, species_slug, **kwargs):
        log.append((glb_bytes, species_slug, kwargs))
        return {"card": len(log)}

    monkeypatch.setattr(recon_service, "score_output", fake_score_output)
    monkeypatch.setattr(config, "RECON_SCORER_URL", "http://scorer.test:8800")
    return log


def test_scoring_off_refuses_without_a_call_and_on_passes_bytes_slug_and_url(monkeypatch, calls):
    monkeypatch.setattr(config, "SCORING_ENABLED", False)
    with pytest.raises(recon_service.ScoringDisabled) as exc:
        recon_service._default_scorer(b"glb", "arabidopsis")
    assert str(exc.value) == "scoring disabled on this instance (empty RECON_SCORER_URL)"
    assert isinstance(exc.value, RuntimeError)
    assert calls == []

    # Positive control: the same call with scoring on reaches the scorer.
    monkeypatch.setattr(config, "SCORING_ENABLED", True)
    assert recon_service._default_scorer(b"glb", "arabidopsis") == {"card": 1}
    assert calls == [(b"glb", "arabidopsis", {"base_url": "http://scorer.test:8800"})]


def test_a_none_slug_is_sent_as_the_string_none_so_the_service_404s(monkeypatch, calls):
    # The docstring's fail-loud contract: a missing slug is not swallowed here.
    monkeypatch.setattr(config, "SCORING_ENABLED", True)
    assert recon_service._default_scorer(b"\x00\x01", None) == {"card": 1}
    assert calls == [(b"\x00\x01", "None", {"base_url": "http://scorer.test:8800"})]
