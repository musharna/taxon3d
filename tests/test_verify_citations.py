"""Exact-value tests for `trait_sources.verify_citations` and `_is_wikidata` (issue #195).

The nightly left 2 of `verify_citations`' 23 mutants alive. The one test put the
unresolvable Wikidata citation last, so a `continue` after it turned into `break` dropped
nothing it could see, and it never sent a trait with no citation, so what such a trait is
checked as was never looked at.

The verifier and the resolver are stubs that record every citation they are asked about, so
nothing reaches ghostcite or the network.
"""

from __future__ import annotations

from app import trait_sources

WD_OK = "https://www.wikidata.org/wiki/Q23501"
WD_GONE = "https://www.wikidata.org/wiki/Q0"


def _trait(key: str, citation) -> dict:
    t = {"key": key, "trait_class": "color", "expected": "red", "quote": "q"}
    if citation is not ...:
        t["citation"] = citation
    return t


def _gate(traits, verdicts: dict, resolvable: set):
    """Run the gate with recording stubs. Returns (kept, asked ghostcite, asked resolver)."""
    ghost: list = []
    resolved: list = []

    def ghostcite(cite):
        ghost.append(cite)
        return verdicts.get(cite)

    def resolve(url):
        resolved.append(url)
        return url in resolvable

    kept = trait_sources.verify_citations(traits, ghostcite_fn=ghostcite, resolve_fn=resolve)
    return kept, ghost, resolved


def test_an_unresolvable_wikidata_citation_is_dropped_and_the_traits_after_it_still_checked():
    traits = [
        _trait("a", WD_GONE),
        _trait("b", "10.1/real"),
        _trait("c", WD_OK),
        _trait("d", "10.1/fake"),
    ]
    verdicts = {
        "10.1/real": {"verified": True, "retracted": False},
        "10.1/fake": {"verified": False, "retracted": False},
    }

    kept, ghost, resolved = _gate(traits, verdicts, {WD_OK})

    assert kept == [traits[1], traits[2]]
    assert kept[0] is traits[1] and kept[1] is traits[2]  # the traits themselves, unchanged
    # A Wikidata URL is only resolved and a paper citation only sent to ghostcite.
    assert resolved == [WD_GONE, WD_OK]
    assert ghost == ["10.1/real", "10.1/fake"]


def test_a_trait_with_no_citation_is_checked_as_the_empty_citation_and_dropped():
    traits = [
        _trait("none", None),
        _trait("missing", ...),
        _trait("empty", ""),
        _trait("ok", "10.1/real"),
    ]
    # A verifier that has no verdict for "" (as ghostcite recognises no DOI in it) drops all
    # three; the cited trait after them is still kept.
    kept, ghost, resolved = _gate(traits, {"10.1/real": {"verified": True}}, set())

    assert kept == [traits[3]]
    assert ghost == ["", "", "", "10.1/real"]
    assert resolved == []


def test_a_paper_is_kept_only_when_verified_and_not_retracted():
    cases = {
        "10.1/ok": {"verified": True, "retracted": False},
        "10.1/ok-no-flag": {"verified": True},
        "10.1/retracted": {"verified": True, "retracted": True},
        "10.1/unverified": {"verified": False, "retracted": False},
        "10.1/empty-verdict": {},
        "10.1/no-verdict": None,
    }
    traits = [_trait(c, c) for c in cases]

    kept, ghost, resolved = _gate(traits, cases, set())

    assert [t["citation"] for t in kept] == ["10.1/ok", "10.1/ok-no-flag"]
    assert ghost == list(cases)
    assert resolved == []


def test_is_wikidata_matches_a_wikidata_url_and_nothing_else():
    assert trait_sources._is_wikidata(WD_OK) is True
    assert trait_sources._is_wikidata("http://wikidata.org/entity/Q1") is True
    for other in ("10.1/real", "Paper title", "", None):
        assert trait_sources._is_wikidata(other) is False
