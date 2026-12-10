"""Exact-value tests for `trait_sources.literature_grounded_traits` (issue #195).

The nightly left 37 of the function's 65 mutants alive. Its two tests sent one publication
through stubs that ignored their arguments and then read four fields of the one trait that
came back, so the request (model, token budget, forced tool, prompt), what the injected search
and resolve functions are called with, a citation taken from the pmid or the title,
`source_detail`, the key de-duplication, the cap, and what happens to the publications after
one that is passed over could all change with no test failing.

Each test here compares whole values: the list of requests the client received and the list
of traits returned. The client is a stub that records every `messages.create` call, so
nothing reaches the network or the Anthropic API. A test that shows a publication being
passed over also shows, in the same test, one that is read.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

from app import trait_sources
from app.judge import JUDGE_MODEL

TAXON = "Testus planta"


class _Client:
    """Anthropic-like stub. Records each `messages.create` request and answers it with the
    next queued `record_extracted_traits` call. A request no reply was queued for is an
    error: no test here expects a call it has not accounted for."""

    def __init__(self, *replies: list[dict]):
        self._replies = list(replies)
        self.requests: list[dict] = []
        self.messages = self

    def create(self, **request):
        self.requests.append(request)
        if not self._replies:
            raise AssertionError(f"LLM request {len(self.requests)} was not expected")
        entries = self._replies.pop(0)
        block = NS(type="tool_use", name="record_extracted_traits", input={"traits": entries})
        return NS(content=[block])


def _run(pubs, client, **kwargs):
    """Call the function on what a search for TAXON returns. The source text of a publication
    is its `abstractText`, as in the live resolver. Returns the traits, the taxa searched for
    and the publications handed to the resolver."""
    searched: list = []
    resolved: list = []

    def search(taxon):
        searched.append(taxon)
        return pubs

    def resolve(pub):
        resolved.append(pub)
        return pub.get("abstractText")

    out = trait_sources.literature_grounded_traits(
        TAXON, search_fn=search, resolve_fn=resolve, llm_client=client, **kwargs
    )
    return out, searched, resolved


def _request(text: str) -> dict:
    """The one request a publication whose source text is `text` is read with."""
    return {
        "model": JUDGE_MODEL,
        "max_tokens": 1500,
        "tools": [trait_sources.EXTRACT_TOOL],
        "tool_choice": {"type": "tool", "name": "record_extracted_traits"},
        "messages": trait_sources.build_extract_messages(TAXON, text),
    }


def _entry(key: str, quote: str, expected: str = "red") -> dict:
    """One trait as the model reports it in a `record_extracted_traits` call."""
    return {"key": key, "trait_class": "color", "expected": expected, "quote": quote}


def _trait(key: str, quote: str, cited: str, expected: str = "red") -> dict:
    """The trait returned for `_entry(key, quote, expected)` read from the publication cited
    as `cited`."""
    return {
        "key": key,
        "trait_class": "color",
        "type": "categorical",
        "expected": expected,
        "visual": True,
        "citation": cited,
        "source_detail": cited,
        "quote": quote,
    }


def _pub(n: int) -> dict:
    """Publication `n`: a DOI and a one-sentence abstract of its own."""
    return {"doi": f"10.1000/p{n}", "abstractText": f"Organ {n} is red."}


def _reply(n: int) -> list[dict]:
    """The model's call for `_pub(n)`: one trait, quoted from that abstract."""
    return [_entry(f"organ_{n}", f"Organ {n} is red")]


def _read(n: int) -> dict:
    """The trait `_reply(n)` becomes."""
    return _trait(f"organ_{n}", f"Organ {n} is red", f"10.1000/p{n}")


def test_one_publication_is_one_forced_extraction_request_and_its_quoted_traits():
    text = "The corolla is bright red. Leaves are pinnately compound."
    pub = {"doi": "10.1000/flora.7", "pmid": "31234567", "title": "A flora", "abstractText": text}
    client = _Client(
        [
            {
                "key": "corolla_color",
                "trait_class": "color",
                "expected": "red",
                "quote": "The corolla is bright red",
            },
            {
                "key": "leaf_form",
                "trait_class": "organ_shape",
                "expected": "pinnately compound",
                "quote": "Leaves are pinnately compound",
            },
            {
                "key": "habit",
                "trait_class": "habit",
                "expected": "shrub",
                "quote": "It grows as a shrub",  # not in the text, so not a trait of it
            },
        ]
    )

    out, searched, resolved = _run([pub], client)

    assert searched == [TAXON]
    assert len(resolved) == 1 and resolved[0] is pub
    assert client.requests == [
        {
            "model": JUDGE_MODEL,
            "max_tokens": 1500,
            "tools": [trait_sources.EXTRACT_TOOL],
            "tool_choice": {"type": "tool", "name": "record_extracted_traits"},
            "messages": trait_sources.build_extract_messages(TAXON, text),
        }
    ]
    # The tool it forces is the one it offers, and the prompt is about this taxon and ends
    # with this publication's text (the expected `messages` above is built by the function's
    # own prompt builder, so say where the two values land without going through it).
    request = client.requests[0]
    assert request["tool_choice"]["name"] == request["tools"][0]["name"]
    prompt = request["messages"][0]["content"][0]["text"]
    assert prompt.count(TAXON) == 1 and prompt.endswith(text)
    assert out == [
        {
            "key": "corolla_color",
            "trait_class": "color",
            "type": "categorical",
            "expected": "red",
            "visual": True,
            "citation": "10.1000/flora.7",
            "source_detail": "10.1000/flora.7",
            "quote": "The corolla is bright red",
        },
        {
            "key": "leaf_form",
            "trait_class": "organ_shape",
            "type": "categorical",
            "expected": "pinnately compound",
            "visual": True,
            "citation": "10.1000/flora.7",
            "source_detail": "10.1000/flora.7",
            "quote": "Leaves are pinnately compound",
        },
    ]


def test_each_publication_is_read_from_its_own_text_and_cited_by_doi_then_pmid_then_title():
    pubs = [
        {
            "doi": "10.1000/a",
            "pmid": "11111111",
            "title": "Paper A",
            "abstractText": "Petals are red.",
        },
        # No DOI: the pmid, which is cited as text even when it arrives as a number.
        {"pmid": 22222222, "title": "Paper B", "abstractText": "Sepals are green."},
        {"doi": "", "pmid": None, "title": "Paper C", "abstractText": "Anthers are yellow."},
    ]
    client = _Client(
        [_entry("petal_color", "Petals are red")],
        [_entry("sepal_color", "Sepals are green", "green")],
        [_entry("anther_color", "Anthers are yellow", "yellow")],
    )

    out, searched, resolved = _run(pubs, client)

    assert searched == [TAXON]
    assert resolved == pubs
    assert client.requests == [
        _request("Petals are red."),
        _request("Sepals are green."),
        _request("Anthers are yellow."),
    ]
    assert out == [
        _trait("petal_color", "Petals are red", "10.1000/a"),
        _trait("sepal_color", "Sepals are green", "22222222", "green"),
        _trait("anther_color", "Anthers are yellow", "Paper C", "yellow"),
    ]


def test_a_publication_with_no_text_is_passed_over_and_the_next_one_is_still_read():
    no_abstract = {"doi": "10.1000/none", "title": "No abstract"}
    empty_abstract = {"doi": "10.1000/empty", "title": "Empty abstract", "abstractText": ""}
    pubs = [no_abstract, empty_abstract, _pub(1)]
    client = _Client(_reply(1))

    out, _searched, resolved = _run(pubs, client)

    assert resolved == pubs
    # One request, for the publication that has text: neither of the others cost a call.
    assert client.requests == [_request("Organ 1 is red.")]
    assert out == [_read(1)]


def test_a_publication_with_nothing_to_cite_is_passed_over_and_the_next_one_is_still_read():
    no_ids = {"abstractText": "Organ 8 is red."}
    empty_ids = {"doi": "", "pmid": "", "title": "", "abstractText": "Organ 9 is red."}
    pubs = [no_ids, empty_ids, _pub(1)]
    client = _Client(_reply(1))

    out, _searched, resolved = _run(pubs, client)

    assert resolved == pubs
    # Text alone is not enough: a trait needs a citation, so neither was sent to the model.
    assert client.requests == [_request("Organ 1 is red.")]
    assert out == [_read(1)]


def test_a_key_is_kept_once_and_the_first_publication_to_state_it_keeps_it():
    pubs = [
        {"doi": "10.1000/a", "abstractText": "Petals are red. Petals are large. Leaves are green."},
        {"doi": "10.1000/b", "abstractText": "Petals are pink. Stems are brown. Leaves are dark."},
    ]
    client = _Client(
        [
            _entry("petal_color", "Petals are red"),
            _entry("petal_color", "Petals are large", "large"),  # same key, same paper
            _entry("leaf_color", "Leaves are green", "green"),  # a new key after a repeat
        ],
        [
            _entry("petal_color", "Petals are pink", "pink"),  # same key, later paper
            _entry("stem_color", "Stems are brown", "brown"),  # a new key after a repeat
            _entry("leaf_color", "Leaves are dark", "dark"),  # same key, later paper
        ],
    )

    out, _searched, _resolved = _run(pubs, client)

    assert client.requests == [_request(pub["abstractText"]) for pub in pubs]
    assert out == [
        _trait("petal_color", "Petals are red", "10.1000/a"),
        _trait("leaf_color", "Leaves are green", "10.1000/a", "green"),
        _trait("stem_color", "Stems are brown", "10.1000/b", "brown"),
    ]


def test_five_publications_are_read_by_default_and_a_sixth_is_left_alone():
    pubs = [_pub(n) for n in range(1, 7)]
    client = _Client(*[_reply(n) for n in range(1, 6)])

    out, _searched, resolved = _run(pubs, client)

    assert client.requests == [_request(f"Organ {n} is red.") for n in range(1, 6)]
    assert out == [_read(n) for n in range(1, 6)]
    assert resolved == pubs[:5]  # the sixth is not even resolved


def test_max_pubs_sets_how_many_publications_are_read():
    pubs = [_pub(n) for n in range(1, 4)]

    client = _Client(_reply(1), _reply(2))
    out, _searched, resolved = _run(pubs, client, max_pubs=2)
    assert client.requests == [_request("Organ 1 is red."), _request("Organ 2 is red.")]
    assert out == [_read(1), _read(2)]
    assert resolved == pubs[:2]

    # A cap of zero reads nothing; the same search with a cap of three reads all three.
    client = _Client()
    assert _run(pubs, client, max_pubs=0) == ([], [TAXON], [])
    assert client.requests == []

    client = _Client(_reply(1), _reply(2), _reply(3))
    out, _searched, resolved = _run(pubs, client, max_pubs=3)
    assert client.requests == [_request(f"Organ {n} is red.") for n in range(1, 4)]
    assert out == [_read(1), _read(2), _read(3)]
    assert resolved == pubs


def test_a_search_that_finds_nothing_gives_no_traits_and_makes_no_request():
    for found in (None, []):
        client = _Client()
        assert _run(found, client) == ([], [TAXON], [])
        assert client.requests == []

    # The same call with one publication found reads it.
    client = _Client(_reply(1))
    assert _run([_pub(1)], client) == ([_read(1)], [TAXON], [_pub(1)])
    assert client.requests == [_request("Organ 1 is red.")]


def test_a_publication_that_cannot_be_read_does_not_use_up_the_cap():
    """Regression (#195). The cap was cut from the front of the search results before the
    publications with no text or nothing to cite were passed over, so each of those among
    the first five cost the taxon one of its five readings."""
    no_abstract = {"doi": "10.1000/none", "title": "No abstract"}
    empty_abstract = {"doi": "10.1000/empty", "title": "Empty abstract", "abstractText": ""}
    no_ids = {"abstractText": "Organ 9 is red."}
    requests = [_request(f"Organ {n} is red.") for n in range(1, 6)]
    traits = [_read(n) for n in range(1, 6)]

    # Six readable publications: the first five are read. This held before the fix too.
    readable = [_pub(n) for n in range(1, 7)]
    client = _Client(*[_reply(n) for n in range(1, 6)])
    out, _searched, resolved = _run(readable, client)
    assert [t["citation"] for t in out] == [f"10.1000/p{n}" for n in range(1, 6)]
    assert (client.requests, out) == (requests, traits)
    assert resolved == readable[:5]

    # The same six, with three that cannot be read among the first five: still those five.
    found = [no_abstract, _pub(1), empty_abstract, _pub(2), _pub(3), no_ids, *readable[3:]]
    client = _Client(*[_reply(n) for n in range(1, 6)])
    out, _searched, resolved = _run(found, client)
    assert [t["citation"] for t in out] == [f"10.1000/p{n}" for n in range(1, 6)]
    assert (client.requests, out) == (requests, traits)
    assert resolved == found[:8]  # the looking stops with the fifth reading; the sixth is left


def test_a_live_run_reads_as_many_publications_as_its_dry_run_estimates(capsys, monkeypatch):
    """Regression (#195), as the operator of scripts/build_trait_rubrics.py meets it. The dry
    run counts the search results that have an abstract and prints `est. LLM calls` as that
    count capped at five; the live run made fewer calls whenever a result without an abstract
    sat among the first five, and never read results six to eight at all."""
    import app.llm
    import scripts.build_trait_rubrics as rubrics

    def dry_then_live(found):
        """What `--dry-run` prints for `found`, then the requests and traits of the live
        literature tier on the same results."""
        client = _Client(*[_reply(n) for n in range(1, 6)])
        # No network and no API: the two lookups and the client factory are stand-ins, and with
        # the key unset the real factory would raise rather than build a client.
        monkeypatch.setattr(rubrics, "_live_wikidata_sparql", lambda taxon: None)
        monkeypatch.setattr(rubrics, "_live_lit_search", lambda taxon: found)
        monkeypatch.setattr(app.llm, "anthropic_client", lambda: client)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        assert rubrics.dry_run_report([TAXON]) == 0
        printed = capsys.readouterr().out
        traits = rubrics.draft_llm_traits(TAXON)
        return printed, client.requests, traits

    five_requests = [_request(f"Organ {n} is red.") for n in range(1, 6)]
    five_traits = [_read(n) for n in range(1, 6)]

    # Eight results, the page the live search asks for, all with an abstract: five calls
    # estimated and five made. This held before the fix too.
    printed, requests, traits = dry_then_live([_pub(n) for n in range(1, 9)])
    assert printed == (
        f"[dry-run] {TAXON}: db traits=0 candidate pubs=8 OA-resolvable=8 est. LLM calls=5\n"
    )
    assert len(requests) == 5
    assert (requests, traits) == (five_requests, five_traits)

    # The first two results have no abstract and six do: five calls estimated, five made.
    without_abstract = [{"doi": f"10.1000/q{n}", "title": f"Q{n}"} for n in (1, 2)]
    printed, requests, traits = dry_then_live(without_abstract + [_pub(n) for n in range(1, 7)])
    assert printed == (
        f"[dry-run] {TAXON}: db traits=0 candidate pubs=8 OA-resolvable=6 est. LLM calls=5\n"
    )
    assert len(requests) == 5
    assert (requests, traits) == (five_requests, five_traits)
