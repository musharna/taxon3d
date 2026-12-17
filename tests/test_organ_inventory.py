# tests/test_organ_inventory.py
from app.organ_inventory import (
    ORGAN_INVENTORY,
    Organ,
    TaxonInventory,
    _animal_inv,
    _body_inv,
    _inv,
    inventory_for,
)

PLANT_TAXA = {
    "Solanum lycopersicum",
    "Zea mays",
    "Pinus sylvestris",
    "Rosa",
    "Glycine max",
    "Arabidopsis thaliana",
}
# Single-body-plan organisms — fungal fruiting bodies ONLY (see _body_inv). A fungus's whole
# macro-organism IS its fruiting body; a PLANT's organism is the whole plant, so no plant taxon
# may be single-body. Cucurbita pepo (a pumpkin fruit = one organ of the vine) was wrongly listed
# here and removed — a plant fruit is not a complete organism.
FUNGI_TAXA = {
    "Lycoperdon perlatum",
    "Hericium erinaceus",
    "Boletus edulis",
    "Amanita muscaria",
    "Morchella esculenta",
    "Trametes versicolor",
}
# Bilaterian animal body plans (see _animal_inv): several required parts, each with an expected
# complement. Every part is required, so — like Rosa — an animal inventory has no optional organ.
ANIMAL_TAXA = {
    "Canis lupus familiaris",
    "Anas platyrhynchos",
    "Danaus plexippus",
    "Carassius auratus",
}
# Inventories whose body plan is wholly required, so the "has an optional organ" invariant below
# does not apply: Rosa (flower-defining) plus every animal (all body parts required).
ALL_REQUIRED_TAXA = {"Rosa"} | ANIMAL_TAXA


def test_expected_taxa_present():
    assert set(ORGAN_INVENTORY) == PLANT_TAXA | FUNGI_TAXA | ANIMAL_TAXA


def test_every_taxon_has_required_and_optional_organs_with_visuals():
    # Body-plan-agnostic invariants that must hold for every inventory.
    for taxon, inv in ORGAN_INVENTORY.items():
        req = {o.key for o in inv.organs if o.required}
        assert req, taxon  # at least one required organ
        # Most inventories keep the reproductive organ optional; the exceptions are Rosa
        # (flower-defining → all three organs required) and the animals (every body part
        # required), which by design have no optional organ.
        if taxon not in ALL_REQUIRED_TAXA:
            assert any(not o.required for o in inv.organs), taxon
        assert all(o.visual.strip() for o in inv.organs), taxon  # visual descriptors (VLM read)


def test_plant_taxa_require_vegetative_axis_and_foliage():
    for taxon in PLANT_TAXA:
        req = {o.key for o in ORGAN_INVENTORY[taxon].organs if o.required}
        # Every plant requires the vegetative body (axis + foliage)...
        assert {"vegetative_axis", "foliage"} <= req, taxon
        # ...and only Rosa additionally requires its reproductive organ (the bloom).
        if taxon == "Rosa":
            assert req == {"vegetative_axis", "foliage", "reproductive_flower_hip"}
        else:
            assert req == {"vegetative_axis", "foliage"}, taxon


def test_fungi_have_single_required_body_organ():
    # The fruiting body is the SOLE required organ; features are optional.
    for taxon in FUNGI_TAXA:
        req = [o.key for o in ORGAN_INVENTORY[taxon].organs if o.required]
        assert len(req) == 1, taxon


def test_single_body_scope_is_fungi_only():
    """A plant's organism is the whole plant (axis + foliage), so a plant fruit must never be
    scored 'complete' as a lone body — only a fungus (its fruiting body) is a single-required-body
    organism. Guards the Cucurbita-pepo-as-fruit regression: a pumpkin fruit is one organ of the
    vine, not a complete organism, and must not re-enter the inventory as a body plan."""
    single_body = {
        t for t, inv in ORGAN_INVENTORY.items() if sum(o.required for o in inv.organs) == 1
    }
    assert single_body == FUNGI_TAXA, (
        f"non-fungi with single-body scope: {single_body - FUNGI_TAXA}"
    )
    assert inventory_for("Cucurbita pepo") is None  # plant-fruit-as-body entry removed


def test_inventory_for_unknown_taxon_is_none():
    assert inventory_for("Homo sapiens") is None
    assert inventory_for("Zea mays").taxon == "Zea mays"


# _inv is the plant inventory builder. It runs at import to fill ORGAN_INVENTORY, so the tests
# below call it in their own bodies: a call made only at import is credited by mutmut to whichever
# test happens to run first, and no test here would be run against its mutants (#195).
def test_inv_builds_axis_and_foliage_required_and_the_reproductive_organ_optional():
    inv = _inv("Taxon one", "a green stem", "flat leaves", "reproductive_berry", "red berries")

    assert inv == TaxonInventory(
        taxon="Taxon one",
        organs=(
            Organ("vegetative_axis", "a green stem", True, 1),
            Organ("foliage", "flat leaves", True, 1),
            Organ("reproductive_berry", "red berries", False, 1),
        ),
    )
    # == alone takes 1 for True and 0 for False; the flags must be the bools themselves.
    assert [o.required for o in inv.organs] == [True, True, False]
    assert all(type(o.required) is bool for o in inv.organs)


def test_inv_makes_the_reproductive_organ_required_when_asked():
    inv = _inv(
        "Taxon two",
        "a woody stem",
        "needles",
        "reproductive_cone",
        "woody cones",
        repro_required=True,
    )

    assert inv == TaxonInventory(
        taxon="Taxon two",
        organs=(
            Organ("vegetative_axis", "a woody stem", True, 1),
            Organ("foliage", "needles", True, 1),
            Organ("reproductive_cone", "woody cones", True, 1),
        ),
    )
    assert all(o.required is True for o in inv.organs)
    # The same call without the flag keeps that organ optional, and nothing else moves.
    default = _inv("Taxon two", "a woody stem", "needles", "reproductive_cone", "woody cones")
    assert default.organs[:2] == inv.organs[:2]
    assert default.organs[2] == Organ("reproductive_cone", "woody cones", False, 1)
    assert default.organs[2].required is False


# _body_inv and _animal_inv build the fungus and animal inventories, also only at import, so the
# same rule applies: call them here and compare whole inventories (#195).
def test_body_inv_makes_the_body_the_sole_required_organ_and_each_feature_optional():
    inv = _body_inv(
        "Fungus one",
        "fruiting_body",
        "a pale globe",
        ("stalk", "a short stalk"),
        ("warts", "fine warts"),
    )

    assert inv == TaxonInventory(
        taxon="Fungus one",
        organs=(
            Organ("fruiting_body", "a pale globe", True, 1),
            Organ("stalk", "a short stalk", False, 1),
            Organ("warts", "fine warts", False, 1),
        ),
    )
    assert type(inv.organs) is tuple
    # == alone takes 1 for True and 0 for False; the flags must be the bools themselves.
    assert [o.required for o in inv.organs] == [True, False, False]
    assert all(type(o.required) is bool for o in inv.organs)


def test_body_inv_without_features_is_the_body_alone():
    inv = _body_inv("Fungus two", "fruiting_body", "a bracket")

    assert inv == TaxonInventory(
        taxon="Fungus two", organs=(Organ("fruiting_body", "a bracket", True, 1),)
    )
    assert inv.organs[0].required is True


def test_animal_inv_requires_every_part_with_its_complement():
    inv = _animal_inv(
        "Animal one",
        ("head", "a head", 1),
        ("leg", "a leg", 4),
        ("wing", "a wing", 2),
    )

    assert inv == TaxonInventory(
        taxon="Animal one",
        organs=(
            Organ("head", "a head", True, 1),
            Organ("leg", "a leg", True, 4),
            Organ("wing", "a wing", True, 2),
        ),
    )
    assert type(inv.organs) is tuple
    assert all(o.required is True for o in inv.organs)
    assert [o.complement for o in inv.organs] == [1, 4, 2]


def test_inventory_for_returns_the_registered_inventory_itself():
    assert inventory_for("Zea mays") is ORGAN_INVENTORY["Zea mays"]
    assert inventory_for("Canis lupus familiaris") is ORGAN_INVENTORY["Canis lupus familiaris"]
    assert inventory_for("zea mays") is None  # exact key: the lookup does not fold case
    assert inventory_for("") is None


def test_body_inv_doc_names_the_category_derive_gives_a_body_without_its_features():
    """`_body_inv`'s docstring said a missing optional feature "makes an output 'partial', not
    incomplete". `completeness.derive` (and docs/paper/results.md) score a fungus whose body is
    present and every feature absent as 'complete': the body is the only required organ. The
    docstring must name the category the scorer gives, not one it never gives."""
    from app.completeness import derive

    inv = _body_inv("Fungus three", "fruiting_body", "a cap", ("stipe", "a stalk"))
    body_only = [
        {"key": "fruiting_body", "status": "present"},
        {"key": "stipe", "status": "absent"},
    ]

    assert derive(inv, body_only) == ("complete", 1.0)
    doc = " ".join(_body_inv.__doc__.split())
    assert "'partial'" not in doc
    assert "still 'complete'" in doc


def test_body_inv_a_lone_feature_without_the_body_is_not_complete():
    # Positive control for the other half of the model: the body is required, so a render that
    # shows only a feature is an isolated organ, scored 0.
    from app.completeness import derive

    inv = _body_inv("Fungus four", "fruiting_body", "a cap", ("stipe", "a stalk"))
    stipe_only = [
        {"key": "fruiting_body", "status": "absent"},
        {"key": "stipe", "status": "present"},
    ]

    assert derive(inv, stipe_only) == ("isolated-organ", 0.0)
