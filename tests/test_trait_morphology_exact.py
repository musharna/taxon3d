"""app.trait_morphology, pinned to the exact values it returns (#195).

The older tests in test_trait_morphology.py asked whether some trait was db-tier, whether
every trait had a citation and whether the (trait_class, expected) keys were unique, so a
mutmut run found 13 of `build_morphology_rubric`'s 53 mutants and all 12 of `_t`'s alive:
the taxon handed to the Wikidata lookup, whether a duplicate stops the scan or only skips
itself, the ref tier's record of what it has kept, the null-value fallback in the dedup key,
the judgeability check itself, the taxon it is handed and the text of both refusals could
all change unseen. `_t` is called only when the module is imported, before any test, so no
test ran against its mutants at all.

Each test here builds its own registry of authored traits (monkeypatched over
MORPHOLOGY_TRAITS) and a Wikidata stand-in that records what it was asked, and compares the
whole rubric with a literal. Each refusal sits beside a call that succeeds.
"""

from __future__ import annotations

import pytest

from app import trait_morphology as tm

TAXON = "Testus plantus"
CITE = "https://species.wikimedia.org/wiki/Testus_plantus"
WD = "https://www.wikidata.org/wiki/Q1"


def _ref(key, cls, expected, visual):
    return {
        "key": key,
        "trait_class": cls,
        "type": "qualitative",
        "expected": expected,
        "visual": visual,
    }


def _db(pid, cls, key, value, qid="Q1"):
    return {
        "key": key,
        "trait_class": cls,
        "type": "categorical",
        "expected": value,
        "visual": True,
        "citation": f"https://www.wikidata.org/wiki/{qid}",
        "source_detail": qid,
        "quote": f"{pid}={value}",
        "source_tier": "db",
    }


class _Wikidata:
    """A sparql_fn stand-in that records each taxon it is asked about."""

    def __init__(self, rec):
        self.rec = rec
        self.calls: list = []

    def __call__(self, taxon):
        self.calls.append(taxon)
        return self.rec


@pytest.fixture
def registry(monkeypatch):
    reg: dict[str, list[dict]] = {}
    monkeypatch.setattr(tm, "MORPHOLOGY_TRAITS", reg)
    return reg


def test_wikispecies_url_joins_every_word_with_an_underscore():
    assert tm.WIKISPECIES_URL("Solanum lycopersicum") == (
        "https://species.wikimedia.org/wiki/Solanum_lycopersicum"
    )
    assert tm.WIKISPECIES_URL("Rosa") == "https://species.wikimedia.org/wiki/Rosa"
    assert tm.WIKISPECIES_URL("Rosa rugosa var. alba") == (
        "https://species.wikimedia.org/wiki/Rosa_rugosa_var._alba"
    )


def test_t_builds_the_whole_authored_trait():
    assert tm._t("fruit_form", "organ_shape", "globose berry", "round fleshy fruit") == {
        "key": "fruit_form",
        "trait_class": "organ_shape",
        "type": "qualitative",
        "expected": "globose berry",
        "visual": "round fleshy fruit",
    }
    # every argument lands under its own key, none under another's
    assert tm._t("a", "b", "c", "d") == {
        "key": "a",
        "trait_class": "b",
        "type": "qualitative",
        "expected": "c",
        "visual": "d",
    }


def test_db_traits_come_first_then_ref_traits_stamped_with_tier_and_citation(registry):
    registry[TAXON] = [
        _ref("habit", "habit", "erect herb", "upright plant"),
        _ref("flower_color", "color", "white flower", "small white flowers"),
    ]
    wd = _Wikidata({"qid": "Q1", "props": {"P4000": "berry", "P3739": "raceme"}})

    rubric = tm.build_morphology_rubric(TAXON, sparql_fn=wd)

    assert wd.calls == [TAXON]
    assert rubric == [
        _db("P4000", "organ_shape", "wd_fruit_type", "berry"),
        _db("P3739", "inflorescence", "wd_inflorescence", "raceme"),
        {
            **_ref("habit", "habit", "erect herb", "upright plant"),
            "source_tier": "ref",
            "citation": CITE,
        },
        {
            **_ref("flower_color", "color", "white flower", "small white flowers"),
            "source_tier": "ref",
            "citation": CITE,
        },
    ]
    # the authored registry is not stamped in place
    assert registry[TAXON][0] == _ref("habit", "habit", "erect herb", "upright plant")


def test_no_wikidata_item_gives_the_ref_traits_alone(registry):
    registry[TAXON] = [_ref("habit", "habit", "erect herb", "upright plant")]
    wd = _Wikidata(None)

    assert tm.build_morphology_rubric(TAXON, sparql_fn=wd) == [
        {
            **_ref("habit", "habit", "erect herb", "upright plant"),
            "source_tier": "ref",
            "citation": CITE,
        }
    ]
    assert wd.calls == [TAXON]


def test_a_db_trait_wins_a_collision_whatever_its_case_and_spacing(registry):
    """The dedup key folds surrounding whitespace and case, and the scan goes on past a
    duplicate: the ref trait after the dropped one is kept."""
    registry[TAXON] = [
        _ref("flower_color", "color", "  White Flower ", "small white flowers"),
        _ref("habit", "habit", "erect herb", "upright plant"),
    ]
    wd = _Wikidata({"qid": "Q1", "props": {"P2827": "white flower"}})

    assert tm.build_morphology_rubric(TAXON, sparql_fn=wd) == [
        _db("P2827", "color", "wd_flower_color", "white flower"),
        {
            **_ref("habit", "habit", "erect herb", "upright plant"),
            "source_tier": "ref",
            "citation": CITE,
        },
    ]


def test_a_db_duplicate_is_dropped_and_the_scan_goes_on(registry):
    """Two Wikidata properties map to organ_shape; equal values are one trait, a different
    value in the same class is its own, and a later property is still read."""
    registry[TAXON] = []
    wd = _Wikidata(
        {
            "qid": "Q1",
            "props": {
                "P4000": "Berry",
                "P12616": " berry ",
                "P3739": "raceme",
            },
        }
    )
    assert tm.build_morphology_rubric(TAXON, sparql_fn=wd) == [
        _db("P4000", "organ_shape", "wd_fruit_type", "Berry"),
        _db("P3739", "inflorescence", "wd_inflorescence", "raceme"),
    ]

    wd = _Wikidata({"qid": "Q1", "props": {"P4000": "berry", "P12616": "pinnate"}})
    assert tm.build_morphology_rubric(TAXON, sparql_fn=wd) == [
        _db("P4000", "organ_shape", "wd_fruit_type", "berry"),
        _db("P12616", "organ_shape", "wd_leaf_morphology", "pinnate"),
    ]


def test_the_dedup_key_is_lower_cased_not_upper_cased(registry):
    """ "ß" upper-cases to "SS", so an upper-cased key would merge "ß" with "ss"; lower-cased
    they stay two traits (in both tiers)."""
    registry[TAXON] = [
        _ref("a", "color", "ß", "x"),
        _ref("b", "color", "ss", "y"),
    ]
    wd = _Wikidata({"qid": "Q1", "props": {"P4000": "ß", "P12616": "SS"}})

    assert tm.build_morphology_rubric(TAXON, sparql_fn=wd) == [
        _db("P4000", "organ_shape", "wd_fruit_type", "ß"),
        _db("P12616", "organ_shape", "wd_leaf_morphology", "SS"),
        {**_ref("a", "color", "ß", "x"), "source_tier": "ref", "citation": CITE},
        {**_ref("b", "color", "ss", "y"), "source_tier": "ref", "citation": CITE},
    ]


def test_ref_duplicates_are_dropped_and_the_scan_goes_on(registry):
    registry[TAXON] = [
        _ref("leaf_1", "organ_shape", "compound leaf", "first"),
        _ref("leaf_2", "organ_shape", "Compound Leaf", "second"),
        _ref("habit", "habit", "erect herb", "upright plant"),
    ]
    assert tm.build_morphology_rubric(TAXON, sparql_fn=_Wikidata(None)) == [
        {
            **_ref("leaf_1", "organ_shape", "compound leaf", "first"),
            "source_tier": "ref",
            "citation": CITE,
        },
        {
            **_ref("habit", "habit", "erect herb", "upright plant"),
            "source_tier": "ref",
            "citation": CITE,
        },
    ]


def test_a_null_authored_value_is_refused_even_beside_a_blank_db_value(registry):
    """A null `expected` keys as "", the same as a blank db value, but a blank db value is
    not judgeable and is dropped without claiming that key, so the null authored value is
    judged on its own and refused by name (it used to be skipped as a duplicate of a db
    trait that was itself unjudgeable)."""
    registry[TAXON] = [
        _ref("fruit", "organ_shape", None, "x"),
        _ref("habit", "habit", "erect herb", "upright plant"),
    ]
    wd = _Wikidata({"qid": "Q1", "props": {"P4000": " "}})

    with pytest.raises(ValueError) as e:
        tm.build_morphology_rubric(TAXON, sparql_fn=wd)
    assert str(e.value) == "authored trait 'fruit' not judgeable: no concrete value"

    registry[TAXON] = registry[TAXON][1:]
    assert tm.build_morphology_rubric(TAXON, sparql_fn=wd) == [
        {
            **_ref("habit", "habit", "erect herb", "upright plant"),
            "source_tier": "ref",
            "citation": CITE,
        },
    ]


def test_the_judgeability_check_sees_the_rubric_taxon(registry):
    """ "arabidopsis" is an off-taxon token everywhere but in an Arabidopsis rubric."""
    own = "Arabidopsis testensis"
    trait = _ref("habit", "habit", "arabidopsis-like rosette", "low rosette")
    registry[own] = [trait]
    registry[TAXON] = [trait]

    assert tm.build_morphology_rubric(own, sparql_fn=_Wikidata(None)) == [
        {
            **trait,
            "source_tier": "ref",
            "citation": "https://species.wikimedia.org/wiki/Arabidopsis_testensis",
        }
    ]
    with pytest.raises(ValueError) as e:
        tm.build_morphology_rubric(TAXON, sparql_fn=_Wikidata(None))
    assert str(e.value) == "authored trait 'habit' not judgeable: wrong-taxon/domain token"


def test_a_non_judgeable_authored_trait_is_refused_by_name(registry):
    registry[TAXON] = [
        _ref("habit", "habit", "erect herb", "upright plant"),
        _ref("fruit_timing", "presence", "fruit onset", "x"),
    ]
    with pytest.raises(ValueError) as e:
        tm.build_morphology_rubric(TAXON, sparql_fn=_Wikidata(None))
    assert str(e.value) == "authored trait 'fruit_timing' not judgeable: temporal/process"

    registry[TAXON] = registry[TAXON][:1]
    assert tm.build_morphology_rubric(TAXON, sparql_fn=_Wikidata(None)) == [
        {
            **_ref("habit", "habit", "erect herb", "upright plant"),
            "source_tier": "ref",
            "citation": CITE,
        }
    ]


def test_an_unknown_taxon_is_refused_before_wikidata_is_asked(registry):
    registry[TAXON] = [_ref("habit", "habit", "erect herb", "upright plant")]
    wd = _Wikidata({"qid": "Q1", "props": {"P4000": "berry"}})

    with pytest.raises(ValueError) as e:
        tm.build_morphology_rubric("Quercus robur", sparql_fn=wd)
    assert str(e.value) == "no authored morphology for 'Quercus robur'"
    assert wd.calls == []

    assert tm.build_morphology_rubric(TAXON, sparql_fn=wd) == [
        _db("P4000", "organ_shape", "wd_fruit_type", "berry"),
        {
            **_ref("habit", "habit", "erect herb", "upright plant"),
            "source_tier": "ref",
            "citation": CITE,
        },
    ]
    assert wd.calls == [TAXON]
