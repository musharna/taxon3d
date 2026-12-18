"""Regression tests for two wrong answers in `app.sourcing`, each beside a positive control.

1. `public_safe` read NC/ND only as the bare tokens `nc`/`nd`, so a label in Creative Commons'
   own long form ("Attribution-NonCommercial", "NoDerivatives", "non-commercial") or with the
   version glued on ("CC-BY-NC4.0") came back public-safe, against its docstring. The maize
   Objaverse pull (`scripts/source_objaverse.py`) filters on it.
2. `label_depiction` excluded every name containing the letters "can" from `fruit` (meant for a
   tomato can), so "Cherry tomato 3D scan", "American tomato" and "Mexican tomato" read `other`.
"""

from __future__ import annotations

import pytest

from app.sourcing import classify_license, label_depiction, public_safe

# --- 1. public_safe and the long / glued spellings of NC and ND ---------------------------------

NOT_PUBLIC_SAFE = [
    "Creative Commons Attribution-NonCommercial 4.0",
    "Creative Commons Attribution-NoDerivatives 4.0",
    "Creative Commons Attribution-NoDerivs 3.0",
    "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International",
    "cc-by-non-commercial",
    "CC BY non commercial",
    "creative commons no derivatives",
    "CC-BY-NC4.0",
    "CC BY-ND4.0",
    "cc-by-nc-sa4",
]


@pytest.mark.parametrize("lic", NOT_PUBLIC_SAFE)
def test_public_safe_refuses_noncommercial_and_noderivatives_in_any_spelling(lic):
    assert classify_license(lic) == "host"  # still hosted internally
    assert public_safe(lic) is False


@pytest.mark.parametrize(
    "lic",
    [
        "CC0",
        "CC0 1.0",
        "CC-BY 4.0",
        "CC-BY-SA 4.0",
        "Creative Commons Attribution 4.0 International",
        "Creative Commons Attribution-ShareAlike 4.0",
        "Public Domain",
        "by",
        "by-sa",
        "cc0",
        "CC-BY 4.0 2nd edition",  # an ordinal is not the ND token
        "CC BY 4.0 (Sketchfab, andy)",  # 'andy' is not ND either
    ],
)
def test_public_safe_still_passes_cc0_by_and_by_sa(lic):
    assert public_safe(lic) is True


# --- 2. label_depiction and the "can" exclusion -------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "Cherry tomato 3D scan",
        "Tomato (photogrammetry scan)",
        "TomatoScan",
        "American tomato",
        "Mexican cherry tomato",
        "Pecan fruit",
        "Canon EOS tomato capture",
        "Candied fruit",
    ],
)
def test_label_depiction_reads_a_fruit_whose_name_merely_contains_can(name):
    assert label_depiction(name) == "fruit"


@pytest.mark.parametrize(
    "name",
    [
        "tomato soup can",
        "Tomato can",
        "tomato cans",
        "canned tomatoes",
        "Tomato_Can_01",
        "TomatoCan",
        "TOMATO CAN",
        "home canning tomato jar",
        "Tomato soup",
        "tomatosoupcan",
    ],
)
def test_label_depiction_still_excludes_a_canned_product(name):
    assert label_depiction(name) == "other"
