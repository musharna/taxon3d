"""app.trait_morphology: db-tier judgeability, refusal types and rubric invariants.

`build_morphology_rubric` promises that every trait it returns is validated as visually
judgeable, but only the authored ref tier was checked. A Wikidata value such as "variable"
came back in the rubric, and `scripts/author_morphology_rubrics.py --commit` then raised in
`upsert_rubric` partway through its per-taxon loop, after earlier taxa were already written.
A Wikidata value is external data, not an author bug, so the fix drops that one trait (and
logs it) and keeps the rest of the taxon's rubric.

Wikidata is always a stand-in here; nothing reaches the network.
"""

from __future__ import annotations

import logging

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import trait_morphology as tm
from app.trait_sources import WIKIDATA_PROPERTY_MAP
from app.traits import SCORED_CLASSES, judgeable_reason

TAXON = "Testus plantus"
CITE = "https://species.wikimedia.org/wiki/Testus_plantus"


def _ref(key, cls, expected, visual="x"):
    return {
        "key": key,
        "trait_class": cls,
        "type": "qualitative",
        "expected": expected,
        "visual": visual,
    }


def _stamped(trait, cite=CITE):
    return {**trait, "source_tier": "ref", "citation": cite}


def _wd(props, qid="Q1"):
    return lambda taxon: {"qid": qid, "props": props}


@pytest.fixture
def registry(monkeypatch):
    reg: dict[str, list[dict]] = {}
    monkeypatch.setattr(tm, "MORPHOLOGY_TRAITS", reg)
    return reg


# --- db-tier traits are held to the same judgeability bar --------------------------------


def test_a_non_judgeable_wikidata_value_is_dropped_and_the_rest_kept(registry, caplog):
    registry[TAXON] = [_ref("habit", "habit", "erect herb")]
    wd = _wd({"P2827": "variable", "P4000": "berry"})

    with caplog.at_level(logging.ERROR, logger="app.trait_morphology"):
        rubric = tm.build_morphology_rubric(TAXON, sparql_fn=wd)

    assert [(t["key"], t["expected"], t["source_tier"]) for t in rubric] == [
        ("wd_fruit_type", "berry", "db"),
        ("habit", "erect herb", "ref"),
    ]
    # the drop is not silent: it names the trait, the value and why
    assert any(
        "wd_flower_color" in r.getMessage()
        and "'variable'" in r.getMessage()
        and "no concrete value" in r.getMessage()
        for r in caplog.records
    )


def test_every_returned_trait_passes_the_judgeability_check(registry):
    """What the docstring promises, and what upsert_rubric's validate_trait enforces."""
    registry[TAXON] = [_ref("habit", "habit", "erect herb")]
    wd = _wd(
        {
            "P2827": "unknown",  # empty-value word
            "P4000": "malformed berry",  # comparative without baseline
            "P12616": "  ",  # blank
            "P3739": "raceme",  # fine
        }
    )
    rubric = tm.build_morphology_rubric(TAXON, sparql_fn=wd)
    assert [t["key"] for t in rubric] == ["wd_inflorescence", "habit"]
    assert all(judgeable_reason({**t, "taxon": TAXON}) is None for t in rubric)


def test_every_shipped_rubric_passes_the_loaders_validation_with_a_bad_wikidata_value():
    """`author_morphology_rubrics --commit` writes taxa one at a time and `upsert_rubric`
    runs `validate_trait` on each trait, so one unjudgeable Wikidata value used to stop the
    run after the earlier taxa were already written. Every taxon must now validate."""
    from scripts.build_trait_rubrics import validate_trait

    wd = _wd({"P2827": "variable", "P4000": "berry"})
    for taxon in tm.MORPHOLOGY_TRAITS:
        rubric = tm.build_morphology_rubric(taxon, sparql_fn=wd)
        assert rubric[0]["key"] == "wd_fruit_type"
        for t in rubric:
            validate_trait({**t, "taxon": taxon})


def test_the_db_judgeability_check_sees_the_rubric_taxon(registry):
    """'arabidopsis' is an off-taxon token everywhere but in an Arabidopsis rubric, for the
    db tier as for the ref tier."""
    own = "Arabidopsis testensis"
    registry[own] = [_ref("habit", "habit", "erect herb")]
    registry[TAXON] = [_ref("habit", "habit", "erect herb")]
    wd = _wd({"P12616": "arabidopsis-like leaf"})

    assert [t["key"] for t in tm.build_morphology_rubric(own, sparql_fn=wd)] == [
        "wd_leaf_morphology",
        "habit",
    ]
    assert [t["key"] for t in tm.build_morphology_rubric(TAXON, sparql_fn=wd)] == ["habit"]


def test_a_dropped_db_value_does_not_shadow_the_authored_trait(registry):
    """A db value too blank to judge must not claim the dedup slot, so an authored trait
    with the same (class, value) is judged on its own and refused by name."""
    registry[TAXON] = [_ref("fruit", "organ_shape", None), _ref("habit", "habit", "erect herb")]
    with pytest.raises(ValueError) as e:
        tm.build_morphology_rubric(TAXON, sparql_fn=_wd({"P4000": " "}))
    assert str(e.value) == "authored trait 'fruit' not judgeable: no concrete value"


def test_a_null_authored_value_is_a_value_error_not_an_attribute_error(registry):
    registry[TAXON] = [_ref("fruit", "organ_shape", None)]
    with pytest.raises(ValueError, match="'fruit' not judgeable: no concrete value"):
        tm.build_morphology_rubric(TAXON, sparql_fn=lambda taxon: None)

    registry[TAXON] = [_ref("fruit", "organ_shape", "berry")]
    assert tm.build_morphology_rubric(TAXON, sparql_fn=lambda taxon: None) == [
        _stamped(_ref("fruit", "organ_shape", "berry"))
    ]


def test_the_real_rubrics_still_build_with_and_without_wikidata():
    """Positive control on the shipped data: a plausible Wikidata record adds db traits and
    every authored trait survives."""
    wd = _wd({"P4000": "berry", "P2827": "yellow", "P3739": "cyme", "P12616": "pinnate"})
    for taxon, authored in tm.MORPHOLOGY_TRAITS.items():
        bare = tm.build_morphology_rubric(taxon, sparql_fn=lambda t: None)
        assert [t["key"] for t in bare] == [t["key"] for t in authored]
        rich = tm.build_morphology_rubric(taxon, sparql_fn=wd)
        assert [t["key"] for t in rich][:4] == [
            "wd_fruit_type",
            "wd_flower_color",
            "wd_inflorescence",
            "wd_leaf_morphology",
        ]


# --- the shipped authored data -----------------------------------------------------------


@pytest.mark.parametrize("taxon", sorted(tm.MORPHOLOGY_TRAITS))
def test_authored_keys_are_unique_and_distinct_from_db_keys(taxon):
    """The judge returns verdicts by trait_key, so two traits sharing a key in one rubric
    would collapse into one verdict."""
    keys = [t["key"] for t in tm.MORPHOLOGY_TRAITS[taxon]]
    assert len(keys) == len(set(keys))
    assert not set(keys) & {key for _cls, key in WIKIDATA_PROPERTY_MAP.values()}


@pytest.mark.parametrize("taxon", sorted(tm.MORPHOLOGY_TRAITS))
def test_authored_traits_are_whole_and_plain(taxon):
    for t in tm.MORPHOLOGY_TRAITS[taxon]:
        assert set(t) == {"key", "trait_class", "type", "expected", "visual"}
        assert t["type"] == "qualitative"
        assert t["trait_class"] in SCORED_CLASSES
        assert t["expected"] == t["expected"].strip() and t["expected"]
        assert t["visual"].strip()


@pytest.mark.parametrize(
    "taxon, url",
    [
        ("Rosa", "https://species.wikimedia.org/wiki/Rosa"),
        ("Zea mays", "https://species.wikimedia.org/wiki/Zea_mays"),
        ("a  b", "https://species.wikimedia.org/wiki/a__b"),
        ("", "https://species.wikimedia.org/wiki/"),
        ("Rosa × alba", "https://species.wikimedia.org/wiki/Rosa_×_alba"),
    ],
)
def test_wikispecies_url_table(taxon, url):
    assert tm.WIKISPECIES_URL(taxon) == url


@pytest.mark.parametrize("taxon", ["", "rosa", " Rosa", "Rosa ", "ROSA"])
def test_a_near_miss_taxon_is_refused_before_wikidata_is_asked(taxon):
    asked = []
    with pytest.raises(ValueError, match="no authored morphology for"):
        tm.build_morphology_rubric(taxon, sparql_fn=asked.append)
    assert asked == []


# --- property-based invariants -----------------------------------------------------------

_CLASSES = sorted(SCORED_CLASSES)
_WORDS = st.sampled_from(
    [
        "berry",
        "Berry",
        " berry ",
        "raceme",
        "white flower",
        "WHITE FLOWER",
        "pinnate",
        "variable",
        "unknown",
        "",
        "  ",
        "malformed leaf",
        "arabidopsis leaf",
        "ß",
        "ss",
        "é",
    ]
)
_REF = st.builds(
    _ref,
    key=st.text(alphabet="abcdefgh_", min_size=1, max_size=6),
    cls=st.sampled_from(_CLASSES),
    expected=_WORDS,
)
_PROPS = st.dictionaries(
    st.sampled_from(sorted(WIKIDATA_PROPERTY_MAP) + ["P9999"]), _WORDS, max_size=5
)
_SETTINGS = settings(
    max_examples=200, derandomize=True, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _dedup_key(t):
    return (t["trait_class"], (t["expected"] or "").strip().lower())


def _build(registry, refs, props, taxon=TAXON):
    registry.clear()
    registry[taxon] = refs
    asked = []

    def wd(t):
        asked.append(t)
        return {"qid": "Q1", "props": props}

    try:
        return tm.build_morphology_rubric(taxon, sparql_fn=wd), asked
    except ValueError as e:
        assert str(e).startswith("authored trait ")
        return None, asked


@_SETTINGS
@given(refs=st.lists(_REF, max_size=8), props=_PROPS)
def test_property_rubric_invariants(registry, refs, props):
    snapshot = [dict(r) for r in refs]
    rubric, asked = _build(registry, refs, props)
    assert asked == [TAXON]
    assert refs == snapshot  # the authored registry is never stamped in place
    if rubric is None:
        return
    # no two traits share a dedup key
    keys = [_dedup_key(t) for t in rubric]
    assert len(keys) == len(set(keys))
    # every trait is judgeable, tiered and cited
    for t in rubric:
        assert judgeable_reason({**t, "taxon": TAXON}) is None
        assert t["source_tier"] in ("db", "ref")
        assert t["citation"] == (
            CITE if t["source_tier"] == "ref" else "https://www.wikidata.org/wiki/Q1"
        )
    # db traits come first
    tiers = [t["source_tier"] for t in rubric]
    assert tiers == sorted(tiers)  # "db" < "ref"
    # ref traits are the authored ones, in authored order, each stamped
    stamped = [t for t in rubric if t["source_tier"] == "ref"]
    for t in stamped:
        assert {k: v for k, v in t.items() if k not in ("source_tier", "citation")} in snapshot
    idx = [
        snapshot.index({k: v for k, v in t.items() if k not in ("source_tier", "citation")})
        for t in stamped
    ]
    assert idx == sorted(idx)


@_SETTINGS
@given(refs=st.lists(_REF, max_size=8), props=_PROPS)
def test_property_an_authored_trait_is_dropped_only_as_a_duplicate(registry, refs, props):
    """Every judgeable authored trait is in the rubric unless an earlier kept trait already
    has its (class, value) key; a non-judgeable one that is not such a duplicate refuses the
    whole rubric (an author bug)."""
    rubric, _ = _build(registry, refs, props)
    seen = {_dedup_key(t) for t in rubric or [] if t["source_tier"] == "db"}
    kept, refused = [], False
    for r in refs:
        k = _dedup_key(r)
        if k in seen:
            continue
        if judgeable_reason({**r, "taxon": TAXON}) is not None:
            refused = True
            break
        seen.add(k)
        kept.append(_stamped(r))
    if refused:
        assert rubric is None
    else:
        assert [t for t in rubric if t["source_tier"] == "ref"] == kept


@_SETTINGS
@given(refs=st.lists(_REF, max_size=6), props=_PROPS)
def test_property_build_is_deterministic(registry, refs, props):
    first, _ = _build(registry, [dict(r) for r in refs], props)
    second, _ = _build(registry, [dict(r) for r in refs], props)
    assert first == second
