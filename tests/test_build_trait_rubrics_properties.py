"""Property tests for scripts/build_trait_rubrics.py's invariants.

Derandomized like tests/test_property_fuzz.py, so a run is reproducible and a failure is the
same failure on every machine. No network, subprocess or API: ghostcite's output, the
literature search and the LLM client are generated or stubbed.
"""

from __future__ import annotations

import json
import types

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import scripts.build_trait_rubrics as b
from app.traits import SCORED_CLASSES

SETTINGS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

_json_scalars = st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text()
_json = st.recursive(
    _json_scalars,
    lambda inner: (
        st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=8), inner, max_size=4)
    ),
    max_leaves=12,
)

# Values a real trait carries, plus the ones the judgeability screen rejects ("unknown",
# "glandular"), so generated traits fall on both sides of every check.
_word = st.sampled_from(
    ["red", "Red ", "white", "compound", "alternate", "herb", "unknown", "glandular", "arabidopsis"]
)
_valid_trait = st.fixed_dictionaries(
    {
        "key": st.sampled_from(["k", "k_2", "flower_color", "leaf"]),
        "trait_class": st.sampled_from(sorted(SCORED_CLASSES)),
        "type": st.just("categorical"),
        "expected": _word,
        "visual": st.just(True),
        "citation": st.sampled_from(["10.1/a", "https://www.wikidata.org/wiki/Q1", "Flora"]),
    }
)
_REPLACEABLE = ["key", "trait_class", "expected", "citation", "type"]
# A source trait: mostly well-formed, sometimes a field replaced by anything JSON can hold or
# left out, sometimes not a dict at all.
_source_trait = st.one_of(
    _valid_trait,
    st.tuples(_valid_trait, st.sampled_from(_REPLACEABLE), _json).map(
        lambda x: {**x[0], x[1]: x[2]}
    ),
    st.tuples(_valid_trait, st.sampled_from(_REPLACEABLE)).map(
        lambda x: {k: v for k, v in x[0].items() if k != x[1]}
    ),
    _json,
)


def _is_valid(t, taxon):
    try:
        b.validate_trait(t, taxon=taxon)
    except ValueError:
        return False
    return True


def _decode_sparql_string2(lit: str) -> str:
    """Inverse of a STRING_LITERAL2: strip the quotes and undo the ECHAR escapes."""
    assert lit[0] == lit[-1] == '"'
    body, out, i = lit[1:-1], [], 0
    echar = {"t": "\t", "b": "\b", "n": "\n", "r": "\r", "f": "\f", '"': '"', "'": "'", "\\": "\\"}
    while i < len(body):
        c = body[i]
        assert c not in '"\n\r', f"unescaped {c!r} inside the literal"
        if c == "\\":
            out.append(echar[body[i + 1]])
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


@SETTINGS
@given(st.text())
def test_sparql_string_is_a_literal_that_decodes_to_the_name(name):
    """Any name, quotes, backslashes, newlines and non-ASCII included, becomes one SPARQL
    string literal that reads back as that name: it cannot close early and splice query text."""
    assert _decode_sparql_string2(b._sparql_string(name)) == name


@SETTINGS
@given(_json)
def test_validate_trait_raises_only_value_error(t):
    """Whatever a source hands over, validation answers with a ValueError or not at all, so
    the per-trait screen in build_rubric_traits can catch it."""
    try:
        b.validate_trait(t)
    except ValueError:
        pass


@SETTINGS
@given(
    st.lists(_source_trait, max_size=6),
    st.lists(_source_trait, max_size=6),
    st.sampled_from(["Zea mays", "Arabidopsis thaliana"]),
)
def test_rubric_build_keeps_exactly_the_valid_traits_deduped(db_traits, llm_traits, taxon):
    """The build never raises on source data; every trait it returns validates; keys are
    unique; no two traits share (class, expected); and the result is the build of the valid
    source traits alone, so an invalid trait never changes what happens to the others."""
    out = b.build_rubric_traits(
        taxon, fetch_db=lambda _t: db_traits, draft_llm=lambda _t: llm_traits
    )
    for t in out:
        b.validate_trait(t, taxon=taxon)
    keys = [t["key"] for t in out]
    assert len(keys) == len(set(keys))
    sigs = [(t["trait_class"], t["expected"].strip().lower()) for t in out]
    assert len(sigs) == len(set(sigs))

    def stamped(traits, tier):
        return [
            {**t, "source_tier": t.get("source_tier", tier)} for t in traits if isinstance(t, dict)
        ]

    valid_db = [t for t in stamped(db_traits, "db") if _is_valid(t, taxon)]
    valid_llm = [t for t in stamped(llm_traits, "llm") if _is_valid(t, taxon)]
    alone = b.build_rubric_traits(
        taxon, fetch_db=lambda _t: valid_db, draft_llm=lambda _t: valid_llm
    )
    assert out == alone
    # Every valid signature is represented, and by a db trait whenever one carried it.
    for t in valid_db + valid_llm:
        sig = (t["trait_class"], t["expected"].strip().lower())
        assert sig in sigs
    for t in valid_db:
        if t["source_tier"] == "db":
            sig = (t["trait_class"], t["expected"].strip().lower())
            assert out[sigs.index(sig)]["source_tier"] == "db"


@SETTINGS
@given(st.lists(_valid_trait, max_size=8))
def test_merge_dedup_is_a_fixpoint(traits):
    once = b._merge_dedup([dict(t, source_tier="llm") for t in traits])
    assert b._merge_dedup([dict(t) for t in once]) == once


# ghostcite's own shape with any JSON in its slots, beside arbitrary JSON: random dicts almost
# never carry a `findings` key, so without the first branch the reader's shape checks go untried.
_finding = st.fixed_dictionaries(
    {}, optional={"tier": _json | st.sampled_from(["R", "U"]), "message": _json}
)
_ghostcite_json = st.one_of(
    st.fixed_dictionaries(
        {"findings": _json | st.lists(_finding | _json, max_size=3)},
        optional={
            "summary": _json
            | st.fixed_dictionaries({}, optional={"with_doi": _json | st.integers(-2, 3)})
        },
    ),
    _json,
)


@SETTINGS
@given(_ghostcite_json, st.integers(min_value=-1, max_value=3))
def test_ghostcite_verdict_never_raises_and_only_verifies_a_clean_doi(payload, returncode):
    """For any JSON ghostcite might print: no exception; verified and retracted never both;
    verified only for an empty findings list with a DOI counted; a verdict that is neither a
    finding nor a clean DOI carries an error."""
    import pytest

    mp = pytest.MonkeyPatch()
    try:
        proc = types.SimpleNamespace(returncode=returncode, stdout=json.dumps(payload), stderr="")
        mp.setattr(b._subprocess, "run", lambda *a, **kw: proc)
        res = b._ghostcite_verify("10.1/x")
    finally:
        mp.undo()
    assert set(res) <= {"verified", "retracted", "error"}
    assert not (res["verified"] and res["retracted"])
    if res["verified"]:
        assert payload["findings"] == []
        with_doi = payload.get("summary", {}).get("with_doi")
        assert type(with_doi) is int and with_doi >= 1
    findings = payload.get("findings") if isinstance(payload, dict) else None
    if not (isinstance(findings, list) and all(isinstance(f, dict) for f in findings)):
        assert "error" in res


_pub = st.fixed_dictionaries(
    {},
    optional={
        "doi": st.sampled_from(["10.1/a", ""]),
        "pmid": st.sampled_from(["123", None]),
        "title": st.sampled_from(["T", ""]),
        "abstractText": st.sampled_from(["Petals are red.", "  ", None]),
    },
)


@SETTINGS
@given(st.lists(_pub, max_size=9))
def test_dry_run_estimate_equals_the_live_calls(pubs):
    """The `est. LLM calls` the dry run prints is the number of requests the live literature
    tier makes on the same search results, for any mix of results."""
    import pytest

    import app.llm

    calls = []

    class Client:
        def __init__(self):
            self.messages = self

        def create(self, **request):
            calls.append(request)
            return types.SimpleNamespace(content=[])

    mp = pytest.MonkeyPatch()
    printed = []
    try:
        mp.setattr(b, "_live_wikidata_sparql", lambda taxon: None)
        mp.setattr(b, "_live_lit_search", lambda taxon: pubs)
        mp.setattr(app.llm, "anthropic_client", Client)
        mp.setattr("builtins.print", lambda *a, **kw: printed.append(" ".join(map(str, a))))
        assert b.dry_run_report(["T"]) == 0
        b.draft_llm_traits("T")
    finally:
        mp.undo()
    (line,) = printed
    assert line.endswith(f"est. LLM calls={len(calls)}")
