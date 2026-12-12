"""Exact-value tests for `trait_sources.wikidata_traits` (issue #195).

The nightly left 12 of the function's 46 mutants alive. Its two tests read a few fields of
two traits and never looked at `type`, `visual` or `quote`, never checked what the injected
SPARQL function is asked for, and never put a property that is skipped ahead of one that is
kept, so a `continue` turned into `break` went unseen.

Every test here compares the whole list of traits returned. The SPARQL function is a stub
that records its argument, so nothing reaches Wikidata.
"""

from __future__ import annotations

from app import trait_sources

TAXON = "Solanum lycopersicum"
QID = "Q23501"
CITATION = f"https://www.wikidata.org/wiki/{QID}"


def _sparql(record):
    """A stand-in for the live SPARQL lookup: answers `record` and keeps each taxon asked."""
    asked: list = []

    def fn(taxon):
        asked.append(taxon)
        return record

    return fn, asked


def _trait(key: str, trait_class: str, pid: str, value: str) -> dict:
    """The trait a mapped Wikidata property `pid` with value `value` becomes."""
    return {
        "key": key,
        "trait_class": trait_class,
        "type": "categorical",
        "expected": value,
        "visual": True,
        "citation": CITATION,
        "source_detail": QID,
        "quote": f"{pid}={value}",
    }


def test_every_mapped_property_becomes_one_whole_trait_in_the_order_given():
    fn, asked = _sparql(
        {
            "qid": QID,
            "props": {
                "P2827": "yellow",
                "P4000": "berry",
                "P12616": "pinnate",
                "P3739": "cyme",
            },
        }
    )

    out = trait_sources.wikidata_traits(TAXON, sparql_fn=fn)

    assert asked == [TAXON]
    assert out == [
        _trait("wd_flower_color", "color", "P2827", "yellow"),
        _trait("wd_fruit_type", "organ_shape", "P4000", "berry"),
        _trait("wd_leaf_morphology", "organ_shape", "P12616", "pinnate"),
        _trait("wd_inflorescence", "inflorescence", "P3739", "cyme"),
    ]


def test_an_unmapped_or_empty_property_is_skipped_and_the_ones_after_it_are_still_read():
    fn, asked = _sparql(
        {
            "qid": QID,
            "props": {
                "P9999": "unmapped",  # not in the map
                "P4000": "",  # mapped, but no value
                "P2827": None,  # mapped, but no value
                "P3739": "raceme",
                "P31": "taxon",  # not in the map, after a kept one
                "P12616": "simple",
            },
        }
    )

    out = trait_sources.wikidata_traits(TAXON, sparql_fn=fn)

    assert asked == [TAXON]
    assert out == [
        _trait("wd_inflorescence", "inflorescence", "P3739", "raceme"),
        _trait("wd_leaf_morphology", "organ_shape", "P12616", "simple"),
    ]


def test_a_map_entry_naming_an_unscored_class_is_skipped_and_the_rest_still_read(monkeypatch):
    # The map is checked against the scored classes on every call; an entry that has drifted
    # out of them yields nothing, and does not stop the properties after it being read.
    monkeypatch.setattr(
        trait_sources,
        "WIKIDATA_PROPERTY_MAP",
        {
            "P2048": ("height", "wd_height"),  # "height" is not a scored class
            "P2827": ("color", "wd_flower_color"),
        },
    )
    fn, _asked = _sparql({"qid": QID, "props": {"P2048": "2 m", "P2827": "white"}})

    out = trait_sources.wikidata_traits(TAXON, sparql_fn=fn)

    assert out == [_trait("wd_flower_color", "color", "P2827", "white")]


def test_no_item_or_no_qid_gives_no_traits_and_an_item_with_a_qid_does():
    for record in (None, {}, {"qid": "", "props": {"P4000": "berry"}}, {"props": {"P4000": "x"}}):
        fn, asked = _sparql(record)
        assert trait_sources.wikidata_traits(TAXON, sparql_fn=fn) == []
        assert asked == [TAXON]

    # An item with a QID and no properties is an item with no traits.
    for props in (None, {}):
        fn, _asked = _sparql({"qid": QID, "props": props})
        assert trait_sources.wikidata_traits(TAXON, sparql_fn=fn) == []

    # The same item with one mapped property gives that trait.
    fn, asked = _sparql({"qid": QID, "props": {"P4000": "berry"}})
    assert trait_sources.wikidata_traits(TAXON, sparql_fn=fn) == [
        _trait("wd_fruit_type", "organ_shape", "P4000", "berry")
    ]
    assert asked == [TAXON]
