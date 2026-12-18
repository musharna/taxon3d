"""Property-based tests for `app/trait_sources.py`'s invariants (hypothesis, derandomized).

- parse_extracted: every trait it returns quotes the source text verbatim, has a scored class,
  a stated key and value, and the citation it was given; the traits are the usable entries, in
  the order the call lists them.
- literature_grounded_traits: one LLM call per publication read, never more than max_pubs; keys
  are unique; and whatever the model extracts, the rubric build accepts every trait (it used
  to stop on the first one it could not judge).
- wikidata_traits: only mapped properties, each once, each cited to the item's Wikidata page,
  and that page is routed to the URL resolver by the citation gate.
- verify_citations: keeps an order-preserving subset of the very trait objects it is given and
  asks exactly one checker about each, by host.

Every LLM, network and subprocess call is a stub defined here.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import scripts.build_trait_rubrics as rubrics
from app import trait_sources
from app.traits import SCORED_CLASSES

SETTINGS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

TEXT = (
    "Flowers are white. Leaves are larger in shade. The rosette leaves are spatulate. "
    "Arabidopsis has a basal rosette. Fruit is a silique."
)

_any_scalar = st.one_of(st.none(), st.booleans(), st.integers(-5, 5), st.text(max_size=8))
_substring = st.integers(0, len(TEXT)).flatmap(
    lambda i: st.integers(i, len(TEXT)).map(lambda j: TEXT[i:j])
)
_quote = st.one_of(_substring, st.sampled_from([" ", "\n", "flowers are white"]), _any_scalar)
_key = st.one_of(st.sampled_from(["flower_color", "leaf_shape", "arabidopsis_x", " "]), _any_scalar)
_class = st.one_of(st.sampled_from(sorted(SCORED_CLASSES) + ["height", "Color"]), _any_scalar)
_expected = st.one_of(
    st.sampled_from(
        ["white", "spatulate", "unknown", "larger in shade", "complex", "  ", "silique", "n/a"]
    ),
    _any_scalar,
)
_entry = st.one_of(
    st.fixed_dictionaries(
        {"key": _key, "trait_class": _class, "expected": _expected, "quote": _quote}
    ),
    _any_scalar,
)
_entries = st.lists(_entry, max_size=6)


def _resp(entries):
    return NS(
        content=[NS(type="tool_use", name="record_extracted_traits", input={"traits": entries})]
    )


def _usable(e) -> bool:
    def stated(v):
        return isinstance(v, str) and v.strip() != ""

    return (
        isinstance(e, dict)
        and isinstance(e.get("trait_class"), str)
        and e["trait_class"] in SCORED_CLASSES
        and stated(e.get("quote"))
        and e["quote"] in TEXT
        and stated(e.get("key"))
        and stated(e.get("expected"))
    )


@SETTINGS
@given(_entries)
def test_parse_extracted_returns_exactly_the_usable_entries_in_order(entries):
    out = trait_sources.parse_extracted(_resp(entries), TEXT, citation="10.1/c", source_detail="d")
    want = [e for e in entries if _usable(e)]
    assert [(t["key"], t["trait_class"], t["expected"], t["quote"]) for t in out] == [
        (e["key"], e["trait_class"], e["expected"], e["quote"]) for e in want
    ]
    for t in out:
        assert t["quote"].strip() and t["quote"] in TEXT
        assert t["key"].strip() and t["expected"].strip()
        assert (t["citation"], t["source_detail"], t["type"], t["visual"]) == (
            "10.1/c",
            "d",
            "categorical",
            True,
        )


_cite_field = st.one_of(
    st.none(), st.sampled_from(["", " ", "10.1/a", "PMC1", "A title"]), st.integers(0, 9)
)
_pub = st.fixed_dictionaries(
    {
        "doi": _cite_field,
        "pmid": _cite_field,
        "title": _cite_field,
        "abstractText": st.one_of(st.none(), st.sampled_from(["", "  \n", TEXT])),
    }
)


class _Client:
    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = 0
        self.messages = self

    def create(self, **_request):
        self.calls += 1
        return _resp(self._replies.pop(0) if self._replies else [])


@SETTINGS
@given(st.lists(_pub, max_size=6), st.lists(_entries, max_size=6), st.integers(0, 4))
def test_literature_tier_calls_are_capped_and_the_rubric_build_accepts_every_trait(
    pubs, replies, max_pubs
):
    client = _Client(replies)
    out = trait_sources.literature_grounded_traits(
        "Arabidopsis thaliana",
        search_fn=lambda _t: pubs,
        resolve_fn=lambda pub: pub.get("abstractText"),
        llm_client=client,
        max_pubs=max_pubs,
    )

    def readable(p):
        has_text = isinstance(p["abstractText"], str) and p["abstractText"].strip()
        has_cite = any(p[f] and str(p[f]).strip() for f in ("doi", "pmid", "title"))
        return bool(has_text and has_cite)

    assert client.calls == min(max_pubs, sum(1 for p in pubs if readable(p)))
    keys = [t["key"] for t in out]
    assert len(keys) == len(set(keys))
    for t in out:
        assert t["citation"] == t["citation"].strip() and t["citation"]
    # The rubric build validates every trait and raises on the first it refuses.
    built = rubrics.build_rubric_traits(
        "Arabidopsis thaliana", fetch_db=lambda _t: [], draft_llm=lambda _t: out
    )
    assert len(built) <= len(out)


@SETTINGS
@given(
    st.integers(1, 10**9),
    st.dictionaries(
        st.one_of(
            st.sampled_from(sorted(trait_sources.WIKIDATA_PROPERTY_MAP)), st.text(max_size=6)
        ),
        st.one_of(st.none(), st.text(max_size=10)),
        max_size=8,
    ),
)
def test_wikidata_traits_cite_the_item_and_are_routed_to_the_resolver(qnum, props):
    qid = f"Q{qnum}"
    out = trait_sources.wikidata_traits("T", sparql_fn=lambda _t: {"qid": qid, "props": props})
    want = [
        (trait_sources.WIKIDATA_PROPERTY_MAP[p][1], v)
        for p, v in props.items()
        if p in trait_sources.WIKIDATA_PROPERTY_MAP and v
    ]
    assert [(t["key"], t["expected"]) for t in out] == want
    for t in out:
        assert t["citation"] == f"https://www.wikidata.org/wiki/{qid}"
        assert t["source_detail"] == qid
        assert trait_sources._is_wikidata(t["citation"]) is True


_citation = st.one_of(
    st.none(),
    st.text(max_size=20),
    st.sampled_from(
        [
            "https://www.wikidata.org/wiki/Q1",
            "http://wikidata.org/entity/Q2",
            "https://example.com/wikidata.org",
            "wikidata.org paper",
            "10.1/x",
        ]
    ),
)


@SETTINGS
@given(st.lists(_citation, max_size=8), st.data())
def test_verify_citations_keeps_an_ordered_subset_and_asks_one_checker_per_trait(cites, data):
    traits = [{"key": str(i), "citation": c} for i, c in enumerate(cites)]
    verdicts = [data.draw(st.booleans()) for _ in traits]
    asked: list[tuple[str, object]] = []

    def ghost(c):
        asked.append(("ghostcite", c))
        return {"verified": verdicts[len(asked) - 1]}

    def resolve(c):
        asked.append(("resolve", c))
        return verdicts[len(asked) - 1]

    kept = trait_sources.verify_citations(traits, ghostcite_fn=ghost, resolve_fn=resolve)
    # One question per trait, in order, to the resolver only for a Wikidata host.
    assert asked == [
        ("resolve", c) if trait_sources._is_wikidata(c) else ("ghostcite", c or "") for c in cites
    ]
    assert kept == [t for t, ok in zip(traits, verdicts) if ok]
    assert all(k is t for k, t in zip(kept, [t for t, ok in zip(traits, verdicts) if ok]))


@SETTINGS
@given(st.text(max_size=40))
def test_is_wikidata_never_raises_and_needs_the_name(text):
    if trait_sources._is_wikidata(text):
        assert "wikidata.org" in text.lower()


@SETTINGS
@given(
    st.from_regex(r"[a-z0-9]{1,8}", fullmatch=True),
    st.from_regex(r"[a-z]{1,8}\.(com|org|net)", fullmatch=True),
)
def test_is_wikidata_reads_the_host_not_the_path(label, other_host):
    assert trait_sources._is_wikidata(f"https://{label}.wikidata.org/wiki/Q1") is True
    assert trait_sources._is_wikidata(f"https://{other_host}/{label}/wikidata.org") is (
        other_host == "wikidata.org"
    )
