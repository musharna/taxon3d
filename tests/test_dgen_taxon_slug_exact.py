"""Exact values for `dgen._taxon_slug`, which names the round-0 baseline GLB that
`dgen_ab.ab_work` later looks up by the same rule (#195)."""

from __future__ import annotations

from app.dgen import _taxon_slug


def test_lowercases_and_replaces_every_space():
    assert _taxon_slug("Zea mays") == "zea_mays"
    assert _taxon_slug("Solanum Lycopersicum var X") == "solanum_lycopersicum_var_x"
    assert _taxon_slug("Rosa") == "rosa"
