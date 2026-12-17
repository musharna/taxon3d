"""Regression tests from a correctness review of scripts/build_trait_rubrics.py.

Every network, subprocess and API call is a stand-in: `_http_json`, `subprocess.run`,
`urlopen` and the Anthropic client are replaced per test, so nothing leaves the process. Each
test that shows something refused or dropped shows, in the same test, the valid case kept.
"""

from __future__ import annotations

import json
import subprocess
import types
import urllib.error
import urllib.parse

import pytest

import scripts.build_trait_rubrics as b
from app.database import SessionLocal, init_db
from app.models import TraitRubric


def setup_module(_m):
    init_db()


def _trait(**over):
    base = {
        "key": "flower_color",
        "trait_class": "color",
        "type": "categorical",
        "expected": "red",
        "visual": True,
        "source_tier": "llm",
        "citation": "10.1000/a",
    }
    base.update(over)
    return base


# --- Wikidata (db tier) -----------------------------------------------------------------------


def _capture_sparql(monkeypatch, bindings):
    """Answer every WDQS request with `bindings`; return the list of queries sent."""
    sent: list[str] = []

    def fake_http_json(url, timeout=40):
        sent.append(urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["query"][0])
        return {"results": {"bindings": bindings}}

    monkeypatch.setattr(b, "_http_json", fake_http_json)
    return sent


def _binding(qid, pid, label):
    return {
        "taxon": {"value": f"http://www.wikidata.org/entity/{qid}"},
        "p": {"value": f"http://www.wikidata.org/prop/direct/{pid}"},
        "vLabel": {"value": label},
    }


def test_taxon_name_is_matched_as_the_plain_string_wikidata_stores(monkeypatch):
    """P225 (taxon name) is a String-datatype property: Wikidata stores `"Zea mays"`, a plain
    literal. The query asked for `'Zea mays'@en`, a language-tagged literal, which is a
    different RDF term, so the pattern matched no item and every live run got an empty db
    tier through the "no item" path, which prints nothing. Checked against rdflib's SPARQL
    engine on a one-triple graph: `'Zea mays'@en` matches 0 rows, `"Zea mays"` matches 1."""
    sent = _capture_sparql(monkeypatch, [_binding("Q11575", "P2827", "yellow")])
    assert b._live_wikidata_sparql("Zea mays") == {"qid": "Q11575", "props": {"P2827": "yellow"}}
    (query,) = sent
    assert '?taxon wdt:P225 "Zea mays" .' in query
    assert "@en ." not in query.split("SERVICE")[0]  # no language tag on the name


def test_taxon_name_with_quotes_is_escaped_not_spliced(monkeypatch):
    """The name is data: a quote in it is escaped inside the literal, never closes it."""
    sent = _capture_sparql(monkeypatch, [])
    assert b._live_wikidata_sparql('Ro"sa\\ x') is None
    assert '?taxon wdt:P225 "Ro\\"sa\\\\ x" .' in sent[0]


def test_props_come_only_from_the_item_the_citation_names(monkeypatch, capsys):
    """Two Wikidata items can carry the same taxon name (homonyms). The function cited the
    first row's item but took properties from every row, so a flower colour stated on the
    second item was published as a claim of the first, under the first item's URL."""
    _capture_sparql(
        monkeypatch,
        [
            _binding("Q1", "P4000", "hip"),
            _binding("Q2", "P2827", "blue"),  # another item named the same
            _binding("Q1", "P2827", "pink"),
        ],
    )
    assert b._live_wikidata_sparql("Rosa") == {
        "qid": "Q1",
        "props": {"P4000": "hip", "P2827": "pink"},
    }
    assert "2 Wikidata items" in capsys.readouterr().err  # the ambiguity is not silent
    # Positive control: one item, every row of it is read, nothing is printed.
    _capture_sparql(monkeypatch, [_binding("Q1", "P4000", "hip"), _binding("Q1", "P2827", "pink")])
    assert b._live_wikidata_sparql("Rosa") == {
        "qid": "Q1",
        "props": {"P4000": "hip", "P2827": "pink"},
    }
    assert capsys.readouterr().err == ""


def test_unreachable_wikidata_degrades_to_an_empty_db_tier(monkeypatch, capsys):
    def down(_url, timeout=40):
        raise urllib.error.URLError("name resolution failed")

    monkeypatch.setattr(b, "_http_json", down)
    assert b._live_wikidata_sparql("Zea mays") is None
    assert "Wikidata unreachable for 'Zea mays' (name resolution failed)" in capsys.readouterr().err


def test_a_label_less_or_property_less_row_is_skipped(monkeypatch):
    row_without_label = _binding("Q1", "P4000", "hip")
    del row_without_label["vLabel"]
    _capture_sparql(monkeypatch, [row_without_label, _binding("Q1", "P2827", "pink")])
    assert b._live_wikidata_sparql("Rosa") == {"qid": "Q1", "props": {"P2827": "pink"}}


# --- ghostcite ------------------------------------------------------------------------------


def _ghostcite(monkeypatch, stdout, returncode=0):
    calls = []

    def run(argv, **kw):
        calls.append((argv, kw))
        return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")

    monkeypatch.setattr(b._subprocess, "run", run)
    return calls


@pytest.mark.parametrize(
    "payload",
    [
        # No findings list at all is not "no problems found": it was read as clean.
        pytest.param({"summary": {"with_doi": 1}, "findings": None}, id="findings-null"),
        pytest.param({"summary": {"with_doi": 1}, "findings": {}}, id="findings-empty-object"),
        # `bool("0")` is True: a with_doi the tool sent as text read as a recognised DOI.
        pytest.param({"summary": {"with_doi": "0"}, "findings": []}, id="with_doi-text"),
        pytest.param({"summary": {"with_doi": True}, "findings": []}, id="with_doi-bool"),
        pytest.param({"summary": [1], "findings": []}, id="summary-list"),
    ],
)
def test_ghostcite_output_of_the_wrong_shape_is_a_tool_error_not_a_verification(
    monkeypatch, capsys, payload
):
    _ghostcite(monkeypatch, json.dumps(payload))
    res = b._ghostcite_verify("10.1038/nature11119")
    assert res["verified"] is False and res["retracted"] is False
    assert res["error"].startswith("ghostcite exit 0, unexpected output: ")
    assert "ghostcite error on '10.1038/nature11119'" in capsys.readouterr().err
    # Positive control: the probed clean shape verifies.
    _ghostcite(monkeypatch, json.dumps({"summary": {"with_doi": 1}, "findings": []}))
    assert b._ghostcite_verify("10.1038/nature11119") == {"verified": True, "retracted": False}


_TOOL_ERROR = {"verified": False, "retracted": False, "error": "x"}


@pytest.mark.parametrize(
    ("findings", "expected"),
    [
        pytest.param(["DOI does not resolve"], _TOOL_ERROR, id="finding-text"),
        pytest.param("DOI does not resolve", _TOOL_ERROR, id="findings-text"),
        # A finding is a problem whatever its message holds: unverified, and a tool verdict.
        pytest.param(
            [{"tier": "U", "message": ["not", "text"]}],
            {"verified": False, "retracted": False},
            id="message-list",
        ),
        pytest.param(
            [{"tier": "R", "message": None}],
            {"verified": False, "retracted": True},
            id="retracted-no-message",
        ),
    ],
)
def test_ghostcite_findings_of_the_wrong_shape_do_not_crash(monkeypatch, findings, expected):
    """These raised AttributeError (`str.get`, `list.upper`) out of the verification pass,
    which ran every citation of every taxon, so one odd reply stopped the whole run."""
    _ghostcite(monkeypatch, json.dumps({"summary": {"with_doi": 1}, "findings": findings}))
    res = b._ghostcite_verify("10.1/x")
    if "error" in expected:
        assert res["error"].startswith("ghostcite exit 0, unexpected output: ")
        res = {**res, "error": "x"}
    assert res == expected


def test_a_ghostcite_timeout_fails_that_citation_closed_instead_of_the_run(monkeypatch, capsys):
    """`subprocess.TimeoutExpired` was not caught: one slow DOI stopped verification of every
    citation of every taxon after it."""

    def slow(argv, **kw):
        raise subprocess.TimeoutExpired(argv, kw["timeout"])

    monkeypatch.setattr(b._subprocess, "run", slow)
    res = b._ghostcite_verify("10.1/slow")
    assert res == {
        "verified": False,
        "retracted": False,
        "error": "ghostcite timed out after 60s",
    }
    assert (
        "ghostcite error on '10.1/slow': ghostcite timed out after 60s" in capsys.readouterr().err
    )


def test_ghostcite_is_called_with_the_citation_on_stdin_and_no_shell(monkeypatch):
    calls = _ghostcite(monkeypatch, json.dumps({"summary": {"with_doi": 1}, "findings": []}))
    b._ghostcite_verify("10.1/$(rm -rf ~)")
    assert calls == [
        (
            ["ghostcite", "--format", "doi", "--json", "-"],
            {
                "input": "10.1/$(rm -rf ~)",
                "capture_output": True,
                "text": True,
                "timeout": 60,
            },
        )
    ]


def test_ghostcite_retraction_is_read_from_the_message_when_the_tier_is_other(monkeypatch):
    _ghostcite(
        monkeypatch,
        json.dumps(
            {"summary": {"with_doi": 1}, "findings": [{"tier": "W", "message": "Retracted"}]}
        ),
        returncode=1,
    )
    assert b._ghostcite_verify("10.1/r") == {"verified": False, "retracted": True}


def test_ghostcite_missing_with_doi_is_unverified_without_error(monkeypatch):
    _ghostcite(monkeypatch, json.dumps({"summary": {}, "findings": []}))
    assert b._ghostcite_verify("A title") == {"verified": False, "retracted": False}
    _ghostcite(monkeypatch, json.dumps({"findings": []}))
    assert b._ghostcite_verify("A title") == {"verified": False, "retracted": False}


# --- citation URL probe ---------------------------------------------------------------------


class _Resp:
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_url_that_cannot_be_probed_is_reported_not_silently_false(monkeypatch, capsys):
    """Every exception read as a dead link with no word, so a DNS outage dropped every
    Wikidata citation from the rubric silently."""

    def down(req, timeout):
        raise urllib.error.URLError("name resolution failed")

    monkeypatch.setattr(b._urlrequest, "urlopen", down)
    assert b._resolve_url("https://www.wikidata.org/wiki/Q1") is False
    assert capsys.readouterr().err == (
        "citation URL 'https://www.wikidata.org/wiki/Q1' did not resolve: "
        "URLError: <urlopen error name resolution failed>\n"
    )
    # Positive control: a URL that answers is resolved, and nothing is printed.
    monkeypatch.setattr(b._urlrequest, "urlopen", lambda req, timeout: _Resp(200))
    assert b._resolve_url("https://www.wikidata.org/wiki/Q1") is True
    assert capsys.readouterr().err == ""


def test_resolve_url_sends_a_head_request_and_reads_the_status(monkeypatch):
    seen = []

    def urlopen(req, timeout):
        seen.append((req.get_method(), req.full_url, timeout))
        return _Resp(399)

    monkeypatch.setattr(b._urlrequest, "urlopen", urlopen)
    assert b._resolve_url("HTTPS://example.org/x") is True
    assert seen == [("HEAD", "HTTPS://example.org/x", 20)]
    monkeypatch.setattr(b._urlrequest, "urlopen", lambda req, timeout: _Resp(400))
    assert b._resolve_url("https://example.org/x") is False


# --- validate_trait -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        # Each of these raised AttributeError or TypeError, not the ValueError the docstring
        # and every caller's `except ValueError` expect.
        (_trait(citation=12345), "trait citation is int, not a string"),
        (_trait(expected=["red", "white"]), "trait expected value is list, not a string"),
        (_trait(trait_class=["color"]), "trait_class ['color'] not scoreable"),
        (["not", "a", "dict"], "trait is list, not an object"),
        # A key the judge cannot echo: parse_traits drops every verdict whose trait_key is not
        # a string, so the trait was in the rubric and never scored.
        (_trait(key=None), "trait key None is not a non-empty string"),
        (_trait(key=""), "trait key '' is not a non-empty string"),
        (_trait(key=7), "trait key 7 is not a non-empty string"),
    ],
)
def test_validate_trait_raises_value_error_on_wrong_types(bad, message):
    with pytest.raises(ValueError) as e:
        b.validate_trait(bad)
    assert str(e.value) == message
    b.validate_trait(_trait())  # positive control


def test_validate_trait_accepts_the_ref_tier_its_docstring_omitted():
    b.validate_trait(_trait(source_tier="ref"))
    with pytest.raises(ValueError, match=r"^bad source_tier 'guess'$"):
        b.validate_trait(_trait(source_tier="guess"))


def test_a_taxon_may_name_itself_in_its_own_rubric():
    """judgeable_reason allows an "off-taxon" token such as "arabidopsis" only when it names
    the rubric's own taxon, and reads the taxon off the trait. validate_trait never passed
    one, so upsert_rubric and the rubric build refused an Arabidopsis thaliana trait that
    build_morphology_rubric had just accepted for that taxon."""
    t = _trait(key="arabidopsis_rosette", trait_class="habit", expected="basal rosette")
    b.validate_trait(t, taxon="Arabidopsis thaliana")
    # Control: for any other taxon the token still marks the trait as off-taxon.
    with pytest.raises(ValueError, match="wrong-taxon/domain token"):
        b.validate_trait(t, taxon="Zea mays")
    with pytest.raises(ValueError, match="wrong-taxon/domain token"):
        b.validate_trait(t)


# --- build_rubric_traits --------------------------------------------------------------------


def test_one_unjudgeable_llm_trait_does_not_cost_the_taxon_its_rubric(capsys):
    """The literature tier passes on whatever the model quotes, and judgeability is checked
    only here, so a quoted "glandular trichomes" (microscopic) raised out of the build and,
    in main(), stopped the run with every later taxon unwritten. The bad trait is dropped,
    by name, and the rest of the rubric is kept."""
    good = _trait(key="leaf_shape", trait_class="organ_shape", expected="compound")
    bad = _trait(key="hairs", trait_class="presence", expected="glandular trichomes")
    out = b.build_rubric_traits("X", fetch_db=lambda _t: [], draft_llm=lambda _t: [bad, good])
    assert [t["key"] for t in out] == ["leaf_shape"]
    err = capsys.readouterr().err
    assert err == (
        "dropped a llm-tier trait for 'X': trait not visually judgeable "
        "(microscopic/internal/instrument): hairs\n"
    )
    # Control: without the bad trait the build is the same, and prints nothing.
    assert b.build_rubric_traits("X", fetch_db=lambda _t: [], draft_llm=lambda _t: [good]) == out
    assert capsys.readouterr().err == ""


def test_an_invalid_db_trait_does_not_shadow_a_valid_llm_trait():
    """De-duplication prefers the db tier, and ran before validation: an invalid db trait won
    the (class, expected) slot and then raised, taking the valid llm trait with it."""
    db_bad = _trait(key="wd_flower_color", source_tier="db", citation="")
    llm_ok = _trait(key="petal_color")
    out = b.build_rubric_traits("X", fetch_db=lambda _t: [db_bad], draft_llm=lambda _t: [llm_ok])
    assert [(t["key"], t["source_tier"]) for t in out] == [("petal_color", "llm")]


def test_a_malformed_source_trait_is_dropped_not_a_key_error(capsys):
    """A trait with no trait_class raised a bare KeyError in the de-duplication."""
    out = b.build_rubric_traits(
        "X",
        fetch_db=lambda _t: [],
        draft_llm=lambda _t: [{"key": "k", "expected": "red"}, _trait()],
    )
    assert [t["key"] for t in out] == ["flower_color"]
    assert "trait missing field 'trait_class'" in capsys.readouterr().err


def test_build_passes_the_taxon_to_the_judgeability_screen():
    t = _trait(key="arabidopsis_rosette", trait_class="habit", expected="basal rosette")
    out = b.build_rubric_traits(
        "Arabidopsis thaliana", fetch_db=lambda _t: [], draft_llm=lambda _t: [t]
    )
    assert [x["key"] for x in out] == ["arabidopsis_rosette"]
    assert b.build_rubric_traits("Zea mays", fetch_db=lambda _t: [], draft_llm=lambda _t: [t]) == []


def test_a_verify_fn_that_breaks_a_trait_still_fails_loud():
    """The screen drops bad SOURCE traits; a verify_fn must only drop, so one that hands back
    an invalid trait is a bug in the pipeline and still raises."""

    def breaks(traits):
        return [{**t, "citation": ""} for t in traits]

    with pytest.raises(ValueError, match="^trait has empty citation$"):
        b.build_rubric_traits(
            "X", fetch_db=lambda _t: [], draft_llm=lambda _t: [_trait()], verify_fn=breaks
        )


# --- upsert_rubric --------------------------------------------------------------------------


def _clear(taxon):
    with SessionLocal() as db:
        db.query(TraitRubric).filter_by(taxon=taxon).delete(False)
        db.commit()


def test_upsert_refuses_a_rubric_that_repeats_a_trait_key():
    """TraitVerdict is unique on (output_id, trait_key, judge_model), and parse_traits maps
    verdicts back by key: a rubric with two traits under one key could be stored, and then
    either one verdict stood for both or the second insert raised IntegrityError."""
    taxon = "Review taxon duplicate"
    _clear(taxon)
    twice = [_trait(), _trait(trait_class="organ_shape", expected="cup-shaped")]
    with SessionLocal() as db:
        with pytest.raises(ValueError) as e:
            b.upsert_rubric(db, taxon, None, twice)
        assert str(e.value) == (
            "rubric for 'Review taxon duplicate' repeats trait key(s) ['flower_color']"
        )
        assert db.query(TraitRubric).filter_by(taxon=taxon).count() == 0
        # Positive control: with distinct keys the same traits are stored.
        twice[1]["key"] = "flower_shape"
        row = b.upsert_rubric(db, taxon, None, twice)
        assert [t["key"] for t in json.loads(row.traits_json)] == ["flower_color", "flower_shape"]


def test_upsert_passes_the_taxon_to_the_judgeability_screen():
    taxon = "Arabidopsis thaliana (review)"
    _clear(taxon)
    t = _trait(key="arabidopsis_rosette", trait_class="habit", expected="basal rosette")
    with SessionLocal() as db:
        row = b.upsert_rubric(db, taxon, None, [t])
        assert json.loads(row.traits_json) == [t]
        with pytest.raises(ValueError, match="wrong-taxon/domain token"):
            b.upsert_rubric(db, "Zea mays (review)", None, [t])


def test_upsert_updates_the_existing_row_in_place():
    taxon = "Review taxon update"
    _clear(taxon)
    with SessionLocal() as db:
        first = b.upsert_rubric(db, taxon, None, [_trait()])
        second = b.upsert_rubric(db, taxon, None, [_trait(expected="white")])
        assert first.id == second.id
        assert db.query(TraitRubric).filter_by(taxon=taxon).count() == 1
        assert json.loads(second.traits_json)[0]["expected"] == "white"


# --- dry run ---------------------------------------------------------------------------------


def test_dry_run_estimate_counts_only_publications_the_live_run_can_cite(capsys, monkeypatch):
    """The live tier passes over a result with an abstract but no doi, pmid or title (nothing
    to cite) without an LLM call; the dry run counted it, so for these two results it printed
    "est. LLM calls=2" where the live run makes 1."""
    import app.llm

    pubs = [
        {"abstractText": "Petals are red."},  # nothing to cite
        {"doi": "10.1000/p1", "abstractText": "Petals are red."},
    ]
    monkeypatch.setattr(b, "_live_wikidata_sparql", lambda taxon: None)
    monkeypatch.setattr(b, "_live_lit_search", lambda taxon: pubs)
    assert b.dry_run_report(["Testus planta"]) == 0
    assert capsys.readouterr().out == (
        "[dry-run] Testus planta: db traits=0 candidate pubs=2 OA-resolvable=2 est. LLM calls=1\n"
    )

    requests = []

    class Client:
        def __init__(self):
            self.messages = self

        def create(self, **request):
            requests.append(request)
            return types.SimpleNamespace(content=[])

    monkeypatch.setattr(app.llm, "anthropic_client", Client)
    assert b.draft_llm_traits("Testus planta") == []
    assert len(requests) == 1  # what the dry run estimated


def test_dry_run_spends_nothing(monkeypatch, capsys):
    """The estimate runs the literature tier against a client that only counts: the real
    client factory is never called."""
    import app.llm

    def no_client():
        raise AssertionError("the dry run built an API client")

    monkeypatch.setattr(app.llm, "anthropic_client", no_client)
    monkeypatch.setattr(b, "_live_wikidata_sparql", lambda taxon: None)
    monkeypatch.setattr(
        b,
        "_live_lit_search",
        lambda taxon: [{"doi": f"10.1/{n}", "abstractText": "x"} for n in range(7)],
    )
    assert b.dry_run_report(["A b", "C d"]) == 0
    assert capsys.readouterr().out == (
        "[dry-run] A b: db traits=0 candidate pubs=7 OA-resolvable=7 est. LLM calls=5\n"
        "[dry-run] C d: db traits=0 candidate pubs=7 OA-resolvable=7 est. LLM calls=5\n"
    )


# --- live helpers, task lookup and main(), every network call stubbed -------------------------


class _Body:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_http_json_sends_the_user_agent_and_decodes_utf8(monkeypatch):
    seen = []

    def urlopen(req, timeout):
        seen.append((req.full_url, req.get_header("User-agent"), req.get_header("Accept"), timeout))
        return _Body('{"name": "Rosa × alba"}'.encode())

    monkeypatch.setattr(b._urlrequest, "urlopen", urlopen)
    assert b._http_json("https://example.org/q") == {"name": "Rosa × alba"}
    assert seen == [("https://example.org/q", b._UA, "application/json", 40)]


def test_lit_search_builds_the_europe_pmc_query_and_reads_its_results(monkeypatch):
    urls = []

    def http_json(url, timeout=40):
        urls.append(url)
        return {"resultList": {"result": [{"doi": "10.1/a"}]}}

    monkeypatch.setattr(b, "_http_json", http_json)
    assert b._live_lit_search("Zea mays", page_size=3) == [{"doi": "10.1/a"}]
    assert urls == [
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query="
        "%22Zea%20mays%22%20AND%20%28morphology%20OR%20description%20OR%20floral%29"
        "&format=json&resultType=core&pageSize=3"
    ]
    monkeypatch.setattr(b, "_http_json", lambda url, timeout=40: {})
    assert b._live_lit_search("Zea mays") == []


def test_lit_resolve_reads_only_a_non_blank_abstract():
    assert b._live_lit_resolve({"abstractText": "Red petals."}) == "Red petals."
    assert b._live_lit_resolve({"abstractText": "  "}) is None
    assert b._live_lit_resolve({}) is None


def test_fetch_db_traits_maps_the_live_wikidata_record(monkeypatch):
    monkeypatch.setattr(
        b, "_live_wikidata_sparql", lambda taxon: {"qid": "Q7", "props": {"P2827": "red"}}
    )
    assert b.fetch_db_traits("Rosa") == [
        {
            "key": "wd_flower_color",
            "trait_class": "color",
            "type": "categorical",
            "expected": "red",
            "visual": True,
            "citation": "https://www.wikidata.org/wiki/Q7",
            "source_detail": "Q7",
            "quote": "P2827=red",
        }
    ]


def test_live_verify_fn_routes_wikidata_to_the_probe_and_papers_to_ghostcite(monkeypatch):
    probed, cited = [], []
    monkeypatch.setattr(b, "_resolve_url", lambda url: probed.append(url) or True)
    monkeypatch.setattr(
        b,
        "_ghostcite_verify",
        lambda c: cited.append(c) or {"verified": c == "10.1/ok", "retracted": False},
    )
    wd = _trait(citation="https://www.wikidata.org/wiki/Q1")
    ok, bad = _trait(citation="10.1/ok"), _trait(citation="10.1/bad")
    assert b._live_verify_fn([wd, ok, bad]) == [wd, ok]
    assert (probed, cited) == (["https://www.wikidata.org/wiki/Q1"], ["10.1/ok", "10.1/bad"])


@pytest.fixture
def private_db(monkeypatch):
    """A private in-memory database, also handed to main() as its SessionLocal."""
    from tests._service_db import cat, close_db, new_db, task

    db = new_db()
    category = cat(db, "plants")
    tomato = task(db, category, "Solanum lycopersicum, fruiting")
    maize = task(db, category, "A cereal")  # found by its prompt, not its title
    maize.prompt = "Model a Zea mays plant."
    db.commit()

    class _Factory:
        def __call__(self):
            return db

    monkeypatch.setattr("app.database.SessionLocal", _Factory())
    yield types.SimpleNamespace(db=db, tomato=tomato.id, maize=maize.id)
    close_db(db)


def test_resolve_task_ids_matches_title_or_prompt_and_keeps_given_ids(private_db):
    got = b._resolve_task_ids(
        private_db.db,
        {"solanum LYCOPERSICUM": None, "Zea mays": None, "Rosa": None, "Pinus": 99},
    )
    assert got == {
        "solanum LYCOPERSICUM": private_db.tomato,  # case-insensitive
        "Zea mays": private_db.maize,  # found in the prompt
        "Rosa": None,
        "Pinus": 99,  # an id already given is kept, not looked up
    }


def _argv(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["build_trait_rubrics.py", *args])


def test_main_refuses_to_source_without_live_or_dry_run(monkeypatch, capsys):
    _argv(monkeypatch)
    assert b.main() == 2
    assert "refusing to run real sourcing without --live" in capsys.readouterr().err


def test_main_dry_run_reports_the_listed_taxa_trimmed(monkeypatch):
    seen = []
    monkeypatch.setattr(b, "dry_run_report", lambda taxa: seen.append(taxa) or 0)
    _argv(monkeypatch, "--dry-run", "--live", "--taxa", " Zea mays ,, Rosa ")
    assert b.main() == 0
    assert seen == [["Zea mays", "Rosa"]]


def test_main_live_writes_one_rubric_per_taxon(monkeypatch, private_db, capsys):
    built = []

    def build(taxon, *, verify_fn):
        built.append((taxon, verify_fn))
        return [_trait(expected=f"red ({taxon})")]

    monkeypatch.setattr(b, "build_rubric_traits", build)
    _argv(monkeypatch, "--live", "--taxa", "Solanum lycopersicum,Rosa")
    assert b.main() == 0
    assert built == [("Solanum lycopersicum", b._live_verify_fn), ("Rosa", b._live_verify_fn)]
    rows = {r.taxon: r for r in private_db.db.query(TraitRubric)}
    assert rows["Solanum lycopersicum"].task_id == private_db.tomato
    assert rows["Rosa"].task_id is None
    assert json.loads(rows["Rosa"].traits_json)[0]["expected"] == "red (Rosa)"
    assert capsys.readouterr().out == (
        f"wrote rubric for Solanum lycopersicum (task={private_db.tomato}): 1 traits\n"
        "wrote rubric for Rosa (task=None): 1 traits\n"
        "{'rubrics': 2}\n"
    )


def test_main_live_refuses_to_write_an_empty_rubric(monkeypatch, private_db):
    monkeypatch.setattr(b, "build_rubric_traits", lambda taxon, *, verify_fn: [])
    _argv(monkeypatch, "--live", "--taxa", "Rosa")
    with pytest.raises(RuntimeError, match="^no usable traits for 'Rosa' after sourcing"):
        b.main()
    assert private_db.db.query(TraitRubric).count() == 0


def test_the_default_taxa_are_the_six_recon_species(monkeypatch):
    seen = []
    monkeypatch.setattr(b, "dry_run_report", lambda taxa: seen.append(taxa) or 0)
    _argv(monkeypatch, "--dry-run")
    assert b.main() == 0
    assert seen == [list(b.RECON_TAXA)]
    assert len(b.RECON_TAXA) == 6
