"""Regression tests for four defects in `app/trait_sources.py`, each beside a positive control.

1. A literature-tier trait the rubric build cannot accept stopped the build. The tier emitted
   whatever was quoted, and `scripts/build_trait_rubrics.py` validates every trait it is handed
   and raises on the first one that is not visually judgeable ("unknown", "larger in shade", a
   key naming Arabidopsis): one such extraction cost the taxon every trait the same call had
   quoted correctly, and `main()` stopped the whole run there.
2. A quote, key or expected value of whitespace only passed `parse_extracted`'s "non-empty"
   screen. A quote of " " is "verbatim" in any text that has a space, so the anti-hallucination
   check did not check anything.
3. `literature_grounded_traits` spent an LLM call (and a reading under `max_pubs`) on a source
   text of whitespace only, and took a blank `doi` as the citation instead of the `pmid` after it.
4. `_is_wikidata` matched "wikidata.org" anywhere in the citation, so a paper whose citation
   mentions it was sent to the URL resolver and never to ghostcite.

Every network, subprocess and LLM call is a stub defined here.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

import scripts.build_trait_rubrics as rubrics
from app import trait_sources

TAXON = "Arabidopsis thaliana"
TEXT = (
    "Flowers are white. Leaves are larger in shade. The rosette leaves are spatulate. "
    "Arabidopsis has a basal rosette."
)

WHITE = {
    "key": "flower_color",
    "trait_class": "color",
    "expected": "white",
    "quote": "Flowers are white",
}
SPATULATE = {
    "key": "leaf_shape",
    "trait_class": "organ_shape",
    "expected": "spatulate",
    "quote": "The rosette leaves are spatulate",
}


class _Client:
    """Records each request and answers with the next queued list of extraction entries."""

    def __init__(self, *replies):
        self._replies = list(replies)
        self.requests: list[dict] = []
        self.messages = self

    def create(self, **request):
        self.requests.append(request)
        entries = self._replies.pop(0)
        block = NS(type="tool_use", name="record_extracted_traits", input={"traits": entries})
        return NS(content=[block])


def _lit(pubs, client, **kw):
    return trait_sources.literature_grounded_traits(
        TAXON,
        search_fn=lambda _t: pubs,
        resolve_fn=lambda pub: pub.get("abstractText"),
        llm_client=client,
        **kw,
    )


def _pub(**fields):
    return {"doi": "10.1/a", "abstractText": TEXT, **fields}


def _keys(traits):
    return [(t["key"], t["expected"]) for t in traits]


# --- 1. a trait the rubric build refuses is dropped at the source, not fatal to the taxon -------

NOT_JUDGEABLE = [
    pytest.param(
        {
            "key": "leaf_size",
            "trait_class": "proportion",
            "expected": "larger in shade",
            "quote": "Leaves are larger in shade",
        },
        id="comparative",
    ),
    pytest.param({**WHITE, "key": "flower_color_x", "expected": "unknown"}, id="no-concrete-value"),
    pytest.param(
        {
            "key": "arabidopsis_rosette",
            "trait_class": "habit",
            "expected": "basal rosette",
            "quote": "Arabidopsis has a basal rosette",
        },
        id="off-taxon-token",
    ),
]


@pytest.mark.parametrize("entry", NOT_JUDGEABLE)
def test_one_unjudgeable_extraction_does_not_stop_the_rubric_build(entry):
    def build(entries):
        traits = rubrics.build_rubric_traits(
            TAXON,
            fetch_db=lambda _t: [],
            draft_llm=lambda _t: _lit([_pub()], _Client(entries)),
        )
        return _keys(traits)

    assert build([WHITE, entry, SPATULATE]) == [
        ("flower_color", "white"),
        ("leaf_shape", "spatulate"),
    ]
    # Positive control: the judgeable entries alone build the same rubric.
    assert build([WHITE, SPATULATE]) == [("flower_color", "white"), ("leaf_shape", "spatulate")]


def test_a_dropped_extraction_is_logged_with_its_key_citation_and_reason(caplog):
    """The drop is not silent: the operator sees which trait went and why."""
    bad = {**WHITE, "key": "flower_color_x", "expected": "unknown"}
    with caplog.at_level("WARNING", logger="app.trait_sources"):
        out = _lit([_pub(doi="10.1/a")], _Client([bad, WHITE]))
    assert _keys(out) == [("flower_color", "white")]
    assert [r.getMessage() for r in caplog.records if r.name == "app.trait_sources"] == [
        "dropped extracted trait 'flower_color_x' from 10.1/a: not visually judgeable "
        "(no concrete value)"
    ]
    # Positive control: a usable extraction logs nothing.
    caplog.clear()
    with caplog.at_level("WARNING", logger="app.trait_sources"):
        _lit([_pub(doi="10.1/a")], _Client([WHITE]))
    assert [r for r in caplog.records if r.name == "app.trait_sources"] == []


def test_a_dropped_extraction_does_not_claim_its_key_from_a_later_publication():
    """The judgeability screen runs before the key de-duplication: a refused trait in the first
    publication must not shadow a usable trait with the same key in the second."""
    bad = {**WHITE, "expected": "unknown"}
    client = _Client([bad], [WHITE])
    out = _lit([_pub(doi="10.1/a"), _pub(doi="10.1/b")], client)
    assert [(t["key"], t["expected"], t["citation"]) for t in out] == [
        ("flower_color", "white", "10.1/b")
    ]
    # Positive control: a usable first trait keeps the key, and the second is the duplicate.
    out = _lit([_pub(doi="10.1/a"), _pub(doi="10.1/b")], _Client([WHITE], [WHITE]))
    assert [t["citation"] for t in out] == ["10.1/a"]


# --- 2. whitespace is not a stated key, value or quote -------------------------------------------


def _parse(entries, text=TEXT):
    resp = NS(
        content=[NS(type="tool_use", name="record_extracted_traits", input={"traits": entries})]
    )
    return trait_sources.parse_extracted(resp, text, citation="10.1/a", source_detail="10.1/a")


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param({**SPATULATE, "quote": " "}, id="quote-space"),
        pytest.param({**SPATULATE, "quote": "\n"}, id="quote-newline"),
        pytest.param({**SPATULATE, "key": "  "}, id="key-blank"),
        pytest.param({**SPATULATE, "expected": " \t"}, id="expected-blank"),
    ],
)
def test_a_blank_quote_key_or_value_is_dropped_like_an_empty_one(entry):
    text = TEXT + "\n"
    assert _keys(_parse([WHITE, entry], text)) == [("flower_color", "white")]
    # Positive control: the entry it was made from is kept in the same place.
    assert _keys(_parse([WHITE, SPATULATE], text)) == [
        ("flower_color", "white"),
        ("leaf_shape", "spatulate"),
    ]


# --- 3. blank source text costs no call; a blank doi falls through to the pmid --------------------


def test_a_blank_source_text_costs_no_llm_call_and_no_reading():
    client = _Client([WHITE])
    out = _lit(
        [_pub(doi="10.1/blank", abstractText="  \n "), _pub(doi="10.1/b")], client, max_pubs=1
    )
    assert len(client.requests) == 1
    assert [t["citation"] for t in out] == ["10.1/b"]


@pytest.mark.parametrize("blank", ["", "   ", None])
def test_a_blank_doi_falls_through_to_the_pmid(blank):
    out = _lit([_pub(doi=blank, pmid="31234567")], _Client([WHITE]))
    assert [(t["citation"], t["source_detail"]) for t in out] == [("31234567", "31234567")]
    # Positive control: a stated doi is the citation.
    out = _lit([_pub(doi="10.1/a", pmid="31234567")], _Client([WHITE]))
    assert [t["citation"] for t in out] == ["10.1/a"]


def test_a_publication_whose_every_citation_field_is_blank_costs_no_call():
    client = _Client([WHITE])
    out = _lit([_pub(doi=" ", pmid="", title="\t"), _pub(doi="10.1/b")], client)
    assert len(client.requests) == 1
    assert [t["citation"] for t in out] == ["10.1/b"]


# --- 4. only a Wikidata host is a Wikidata citation -----------------------------------------------


@pytest.mark.parametrize(
    "cite,expected",
    [
        ("https://www.wikidata.org/wiki/Q1", True),
        ("http://wikidata.org/entity/Q1", True),
        ("https://m.wikidata.org/wiki/Q1", True),
        ("https://WWW.WIKIDATA.ORG/wiki/Q1", True),
        ("Mapping plant traits from wikidata.org to rubrics", False),
        ("https://example.com/?ref=wikidata.org", False),
        ("https://notwikidata.org/wiki/Q1", False),
        ("https://wikidata.org.example.com/wiki/Q1", False),
        ("http://[bad", False),
        ("", False),
        (None, False),
    ],
)
def test_is_wikidata_reads_the_host(cite, expected):
    assert trait_sources._is_wikidata(cite) is expected


def test_a_paper_that_mentions_wikidata_org_goes_to_ghostcite():
    asked_ghost: list = []
    asked_resolve: list = []
    title = "Mapping plant traits from wikidata.org to rubrics"
    traits = [
        {"key": "a", "citation": title},
        {"key": "b", "citation": "https://www.wikidata.org/wiki/Q1"},
    ]

    def ghost(c):
        asked_ghost.append(c)
        return {"verified": False}

    def resolve(c):
        asked_resolve.append(c)
        return True

    kept = trait_sources.verify_citations(traits, ghostcite_fn=ghost, resolve_fn=resolve)
    assert asked_ghost == [title]
    assert asked_resolve == ["https://www.wikidata.org/wiki/Q1"]
    assert kept == [traits[1]]
