"""Invariants of app/organ_inventory.py, table-driven over every registered taxon and
property-tested (Hypothesis) over the three inventory builders and the lookup.

The registry is read by several modules that each assume something about its shape:
`completeness.derive` indexes the VLM's checklist by organ key (so a key repeated within one
inventory would be counted twice), the VLM prompt lists one `- key: visual` line per organ and the
model echoes `key` back, `scripts/qa_reference_gallery.py` maps a gallery slug
(`taxon.lower().replace(" ", "_")`) back to its taxon, and `reference_qa.composition_applies`
detects an animal by a complement above 1. A registry edit that breaks one of those fails here,
by name, instead of in a scoring run.

Nothing here calls a VLM, a subprocess or the network. Hypothesis runs derandomized with no
example database, like tests/test_property_fuzz.py.
"""

from __future__ import annotations

import dataclasses
import re

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.completeness import derive
from app.organ_inventory import (
    ORGAN_INVENTORY,
    Organ,
    TaxonInventory,
    _animal_inv,
    _body_inv,
    _inv,
    inventory_for,
)

PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

TAXA = sorted(ORGAN_INVENTORY)
_KEY = re.compile(r"[a-z][a-z0-9_]*")

# ---------------------------------------------------------------------------------------------
# Table-driven: every registered inventory
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("taxon", TAXA)
def test_registry_key_is_the_inventorys_own_taxon(taxon):
    # The key is typed twice per entry; the scorer looks up by key and reports `inv.taxon`.
    assert ORGAN_INVENTORY[taxon].taxon == taxon
    assert taxon == taxon.strip() and "  " not in taxon


@pytest.mark.parametrize("taxon", TAXA)
def test_organ_keys_are_unique_identifiers(taxon):
    keys = [o.key for o in ORGAN_INVENTORY[taxon].organs]
    assert len(keys) == len(set(keys)), keys  # derive() reads the checklist by key
    for k in keys:
        assert _KEY.fullmatch(k), k  # the VLM echoes the key back verbatim


@pytest.mark.parametrize("taxon", TAXA)
def test_organ_fields_have_the_declared_types(taxon):
    inv = ORGAN_INVENTORY[taxon]
    assert type(inv.organs) is tuple and inv.organs
    for o in inv.organs:
        assert type(o) is Organ
        assert type(o.required) is bool, o
        assert type(o.complement) is int and o.complement >= 1, o
        # one prompt line per organ: a visual must be non-empty and on a single line
        assert o.visual and o.visual == o.visual.strip() and "\n" not in o.visual, o


@pytest.mark.parametrize("taxon", TAXA)
def test_every_inventory_can_be_complete_and_can_be_a_fragment(taxon):
    # At least one required organ, so derive()'s score is a real ratio, and the two ends of the
    # scale are reachable for every registered taxon.
    inv = ORGAN_INVENTORY[taxon]
    assert any(o.required for o in inv.organs)
    all_present = [{"key": o.key, "status": "present"} for o in inv.organs]
    none_present = [{"key": o.key, "status": "absent"} for o in inv.organs]
    assert derive(inv, all_present) == ("complete", 1.0)
    assert derive(inv, none_present) == ("fragment", 0.0)


def test_gallery_slugs_are_unique_across_the_registry():
    # qa_reference_gallery builds {slug: taxon}; two taxa on one slug would drop one silently.
    slugs = [t.lower().replace(" ", "_") for t in TAXA]
    assert len(slugs) == len(set(slugs))


def test_only_animals_carry_a_complement_above_one():
    # reference_qa.composition_applies tells an animal by a complement > 1; every animal in the
    # registry is all-required (_animal_inv), and no plant or fungus may trip the check.
    paired = {t for t, inv in ORGAN_INVENTORY.items() if any(o.complement > 1 for o in inv.organs)}
    all_required = {t for t, inv in ORGAN_INVENTORY.items() if all(o.required for o in inv.organs)}
    assert paired == {
        "Canis lupus familiaris",
        "Anas platyrhynchos",
        "Danaus plexippus",
        "Carassius auratus",
    }
    assert paired <= all_required


# ---------------------------------------------------------------------------------------------
# Property-based: the lookup and the builders
# ---------------------------------------------------------------------------------------------

_text = st.text(max_size=40)
_key = st.from_regex(_KEY, fullmatch=True).filter(lambda s: len(s) <= 24)


@PROPS
@given(st.one_of(_text, st.sampled_from(TAXA)))
def test_inventory_for_is_an_exact_lookup_that_never_raises_on_text(name):
    assert inventory_for(name) is ORGAN_INVENTORY.get(name)


@PROPS
@given(st.sampled_from(TAXA), st.sampled_from([str.lower, str.upper, " {}".format, "{} ".format]))
def test_inventory_for_does_not_fold_case_or_whitespace(taxon, variant):
    # Documented as exact: TraitRubric.taxon and task-title binomials are stored stripped.
    other = variant(taxon)
    if other != taxon:
        assert inventory_for(other) is None


@PROPS
@given(_text, _text, _text, _key, _text, st.booleans())
def test_inv_is_axis_foliage_repro_in_order(taxon, axis, foliage, repro_key, repro, req):
    inv = _inv(taxon, axis, foliage, repro_key, repro, repro_required=req)
    assert inv == TaxonInventory(
        taxon,
        (
            Organ("vegetative_axis", axis, True),
            Organ("foliage", foliage, True),
            Organ(repro_key, repro, req),
        ),
    )
    assert [o.required for o in inv.organs] == [True, True, req]
    assert all(o.complement == 1 for o in inv.organs)


@PROPS
@given(_text, _key, _text, st.lists(st.tuples(_key, _text), max_size=6))
def test_body_inv_is_the_body_then_each_feature_optional(taxon, body_key, body, features):
    inv = _body_inv(taxon, body_key, body, *features)
    assert type(inv.organs) is tuple
    assert inv.taxon == taxon
    assert inv.organs[0] == Organ(body_key, body, True)
    assert [(o.key, o.visual) for o in inv.organs[1:]] == features
    assert [o.required for o in inv.organs] == [True] + [False] * len(features)
    assert all(o.complement == 1 for o in inv.organs)


@PROPS
@given(_text, st.lists(st.tuples(_key, _text, st.integers(1, 12)), max_size=8))
def test_animal_inv_requires_every_part_and_keeps_its_complement(taxon, parts):
    inv = _animal_inv(taxon, *parts)
    assert type(inv.organs) is tuple
    assert [(o.key, o.visual, o.complement) for o in inv.organs] == parts
    assert all(o.required is True for o in inv.organs)


@PROPS
@given(st.sampled_from(TAXA), st.data())
def test_a_registered_inventory_is_complete_exactly_when_every_required_organ_is_present(
    taxon, data
):
    inv = ORGAN_INVENTORY[taxon]
    statuses = data.draw(
        st.lists(
            st.sampled_from(["present", "absent", "uncertain"]),
            min_size=len(inv.organs),
            max_size=len(inv.organs),
        )
    )
    checklist = [{"key": o.key, "status": s} for o, s in zip(inv.organs, statuses)]
    category, score = derive(inv, checklist)
    required_present = [s == "present" for o, s in zip(inv.organs, statuses) if o.required]
    assert 0.0 <= score <= 1.0
    assert (category == "complete") == all(required_present)
    assert score == sum(required_present) / len(required_present)


def test_organ_and_inventory_are_frozen_and_hashable():
    # inventory_for hands every caller the one shared registry object, so it must not be
    # mutable through what it returns.
    inv = inventory_for("Zea mays")
    with pytest.raises(dataclasses.FrozenInstanceError):
        inv.taxon = "Oryza sativa"
    with pytest.raises(dataclasses.FrozenInstanceError):
        inv.organs[0].required = False
    assert hash(inv) == hash(_inv(*_zea_args()))
    assert inv == _inv(*_zea_args())


def _zea_args():
    return (
        "Zea mays",
        "a tall single vertical stalk",
        "leaf blades along the stalk",
        "reproductive_inflorescence",
        "a terminal tassel and/or a lateral ear",
    )
