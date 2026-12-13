"""traits.judgeable_reason, pinned to the exact reason it returns (#195).

The older tests in test_visually_judgeable.py only asked whether a trait was judgeable,
so 16 of the function's 42 mutants survived the nightly: the "no concrete value" text,
every part of the taxon exemption for an off-taxon token, and whether that exemption
stops the scan or only skips its own pattern could all change with no test failing.
Every refusal here sits beside a trait the same call accepts."""

from __future__ import annotations

from app.traits import is_visually_judgeable, judgeable_reason

_OK = {"key": "fruit_color", "expected": "red berry", "taxon": "Solanum lycopersicum"}


def _t(expected, key="k", taxon="Solanum lycopersicum"):
    return {"key": key, "trait_class": "organ_shape", "expected": expected, "taxon": taxon}


def test_an_empty_or_placeholder_expected_value_is_no_concrete_value():
    for expected in (
        "",
        "   ",
        "Not explicitly stated",
        " UNKNOWN ",
        "n/a",
        "NA",
        "None",
        "variable",
    ):
        assert judgeable_reason(_t(expected)) == "no concrete value", expected
    # a missing or null expected value is the same as an empty one
    assert judgeable_reason({"key": "k"}) == "no concrete value"
    assert judgeable_reason({"key": "k", "expected": None}) == "no concrete value"
    # a placeholder is matched whole, not as a word inside a real value
    assert judgeable_reason(_t("variable red")) is None
    assert judgeable_reason(_OK) is None


def test_each_reject_pattern_returns_its_own_reason():
    cases = {
        "accelerated floral transition": "temporal/process",
        "altered leaf morphology": "comparative without baseline",
        "glandular trichomes": "microscopic/internal/instrument",
        "flake circularity": "wrong-taxon/domain token",
        "diversified inflorescence architecture": "vague/population",
    }
    for expected, reason in cases.items():
        assert judgeable_reason(_t(expected)) == reason, expected
    # the key is part of what is matched, not just the expected value
    assert judgeable_reason(_t("high", key="stomatal_density")) == (
        "microscopic/internal/instrument"
    )
    assert judgeable_reason(_t("high", key="plant_height")) is None
    # matching ignores case in the key and the value
    assert judgeable_reason(_t("ROSETTE", key="Arabidopsis_Leaf")) == "wrong-taxon/domain token"
    assert judgeable_reason(_OK) is None


def test_an_off_taxon_token_is_allowed_only_on_that_taxon():
    trait = {"key": "arabidopsis_leaf", "expected": "basal rosette"}
    assert judgeable_reason({**trait, "taxon": "Arabidopsis thaliana"}) is None
    # the taxon is compared lower-cased, however the caller wrote it
    assert judgeable_reason({**trait, "taxon": "ARABIDOPSIS THALIANA"}) is None
    assert judgeable_reason({**trait, "taxon": "Zea mays"}) == "wrong-taxon/domain token"
    # no taxon, or a null one, exempts nothing
    assert judgeable_reason(trait) == "wrong-taxon/domain token"
    assert judgeable_reason({**trait, "taxon": None}) == "wrong-taxon/domain token"
    assert is_visually_judgeable({**trait, "taxon": "Arabidopsis thaliana"}) is True
    assert is_visually_judgeable({**trait, "taxon": "Zea mays"}) is False


def test_the_taxon_exemption_is_only_for_the_wrong_taxon_pattern():
    # Stomatium is a real genus: its name holds "stomat", which the microscopic pattern
    # matches, and that is still a microscopic trait on a Stomatium
    trait = {"key": "stomatal_density", "expected": "high", "taxon": "Stomatium mustellinum"}
    assert judgeable_reason(trait) == "microscopic/internal/instrument"
    assert judgeable_reason({**trait, "key": "leaf_shape", "expected": "triangular"}) is None


def test_an_exempted_token_skips_its_pattern_and_the_scan_goes_on():
    # the vague pattern comes after the wrong-taxon one, so an exempted taxon token must
    # not end the scan before it
    trait = {"key": "arabidopsis_flower", "taxon": "Arabidopsis thaliana"}
    assert judgeable_reason({**trait, "expected": "complex architecture"}) == "vague/population"
    assert judgeable_reason({**trait, "expected": "white cruciform petals"}) is None
