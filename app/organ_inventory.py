# app/organ_inventory.py
"""Authored per-taxon expected-organ inventories for the organism-level completeness metric.

For plants, required organs = the vegetative body (an axis + foliage), with the reproductive
organ OPTIONAL so a lone fruit/cone/pod registers as an isolated organ, not a complete plant.
For single-body-plan organisms (fungi ONLY) the body is the sole required organ (see _body_inv);
a plant's organism is the whole plant, so a plant fruit is never scored as a lone body. Visual
descriptors are image-judgeable phrases for the VLM checklist.
Taxon keys equal TraitRubric.taxon (the completeness scorer gates on a TraitRubric existing +
inventory_for(taxon); it does NOT require the taxon to be in MORPHOLOGY_TRAITS — the fungi are
completeness-scored but carry no Mode-C morphology rubric).

FOLIAGE descriptors ask leaf PRESENCE, not leaf morphology: an earlier version baked in leaf
shape ("trifoliate", "strap-like", "pinnate serrated"), which made the VLM hedge "uncertain" on
obviously-present leaves it couldn't confirm the exact shape of, demoting complete plants. AXIS
and reproductive descriptors stay specific — loosening the axis let a lone fruit's pedicel count
as a stem, wrecking isolated-organ detection (leaf-shape is the trait rubric's job, not ours)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Organ:
    key: str
    visual: str
    required: bool
    complement: int = 1  # expected count of this part (legs=4, wings=2); 1 = a singular part


@dataclass(frozen=True)
class TaxonInventory:
    taxon: str
    organs: tuple[Organ, ...]


def _inv(
    taxon: str,
    axis: str,
    foliage: str,
    repro_key: str,
    repro: str,
    repro_required: bool = False,
) -> TaxonInventory:
    """repro_required=True for taxa whose reproductive organ is DEFINING, so a leaves+stem
    body without it is incomplete (e.g. Rosa — "rose" evokes the flower). Default False keeps
    the reproductive organ optional (a lone fruit/pod reads as isolated-organ, not complete),
    which fits taxa recognizable from vegetative parts alone (soybean = trifoliate leaves)."""
    return TaxonInventory(
        taxon=taxon,
        organs=(
            Organ("vegetative_axis", axis, True),
            Organ("foliage", foliage, True),
            Organ(repro_key, repro, repro_required),
        ),
    )


def _body_inv(taxon: str, body_key: str, body: str, *optional: tuple[str, str]) -> TaxonInventory:
    """Body-plan inventory for organisms whose whole macro-organism IS a single body — the fungal
    fruiting body. FUNGI ONLY: a plant's organism is the whole plant, so a plant fruit (one organ)
    must never be scored here — it belongs in _inv, which requires a vegetative axis + foliage (a
    lone fruit then reads as isolated-organ, not complete). See test_single_body_scope_is_fungi_only.
    The body is the SOLE required organ (approved 'body required, features optional' completeness
    model, 2026-07-04); diagnostic surface features and basal attachment are optional, so a render
    that shows the body without them is still 'complete' (completeness.derive), and one that shows
    a feature without the body is an isolated organ. This is an UNCALIBRATED cross-kingdom
    extension of the plant-calibrated (κ=0.64) completeness metric."""
    organs = [Organ(body_key, body, True)]
    organs += [Organ(k, v, False) for k, v in optional]
    return TaxonInventory(taxon=taxon, organs=tuple(organs))


def _animal_inv(taxon: str, *parts: tuple[str, str, int]) -> TaxonInventory:
    """Bilaterian animal body plan: several required parts, each with an expected complement
    (leg x4, wing x2). The complement is the generation target and is recorded as an advisory note,
    but does NOT gate the completeness category — a VLM cannot reliably count thin paired limbs
    from a turntable sheet (see completeness.derive). Category keys on required part-TYPE presence,
    identically for all kingdoms. UNCALIBRATED cross-kingdom extension of the completeness metric."""
    return TaxonInventory(taxon=taxon, organs=tuple(Organ(k, v, True, c) for k, v, c in parts))


ORGAN_INVENTORY: dict[str, TaxonInventory] = {
    "Solanum lycopersicum": _inv(
        "Solanum lycopersicum",
        "an upright central green stem",
        "green leaves along the stem",
        "reproductive_fruit",
        "round red/green fleshy berries",
    ),
    "Zea mays": _inv(
        "Zea mays",
        "a tall single vertical stalk",
        "leaf blades along the stalk",
        "reproductive_inflorescence",
        "a terminal tassel and/or a lateral ear",
    ),
    "Pinus sylvestris": _inv(
        "Pinus sylvestris",
        "a woody trunk with branches",
        "needles on the branches",
        "reproductive_cone",
        "egg/cone-shaped woody cones",
    ),
    "Rosa": _inv(
        "Rosa",
        "a thorny woody stem",
        "green leaves on the stem",
        "reproductive_flower_hip",
        "a flower and/or a rounded fleshy rose hip",
        repro_required=True,  # a rose is flower-defining: leaves+stem without the bloom is incomplete
    ),
    "Glycine max": _inv(
        "Glycine max",
        "an erect branching stem",
        "green leaves on the stem",
        "reproductive_pod",
        "narrow fuzzy seed pods",
    ),
    "Arabidopsis thaliana": _inv(
        "Arabidopsis thaliana",
        "a slender upright flowering bolt/stalk",
        "green leaves (a rosette or leaves on the stem)",
        "reproductive_silique",
        "thin elongated upright siliques along the stem",
    ),
    # Kingdom Fungi — single-body-plan organisms (see _body_inv). Fungi ONLY: a plant's organism
    # is the whole plant, so a plant fruit is never a body plan here (a pumpkin/gourd was wrongly
    # listed and removed — see test_single_body_scope_is_fungi_only).
    "Lycoperdon perlatum": _body_inv(
        "Lycoperdon perlatum",
        "fruiting_body",
        "a rounded pear-/globe-shaped pale fungal fruiting body",
        ("sterile_base", "a short tapered stalk-like base beneath the body"),
        ("surface_ornament", "fine conical warts or granular spines on the surface"),
    ),
    "Hericium erinaceus": _body_inv(
        "Hericium erinaceus",
        "fruiting_body",
        "a rounded compact whitish fungal mass",
        ("spines", "dense cascading icicle-like spines/teeth hanging from the mass"),
        ("substrate", "attachment to a piece of wood or bark"),
    ),
    # Fungi expansion wave-2 — classic cap-and-stalk + bracket body plans.
    "Boletus edulis": _body_inv(
        "Boletus edulis",
        "fruiting_body",
        "a rounded brown convex cap on a thick swollen pale stalk",
        ("stipe", "a thick bulbous pale stalk beneath the cap"),
        ("pore_surface", "a spongy pale pore layer on the cap underside"),
    ),
    "Amanita muscaria": _body_inv(
        "Amanita muscaria",
        "fruiting_body",
        "a red/orange convex-to-flat cap on a white stalk",
        ("warts", "white wart flecks scattered across the red cap"),
        ("stipe_ring", "a white stalk with a skirt-like ring and a bulbous base"),
    ),
    "Morchella esculenta": _body_inv(
        "Morchella esculenta",
        "fruiting_body",
        "a conical cap covered in a honeycomb of ridges and pits, on a pale stalk",
        ("stipe", "a pale hollow stalk beneath the cap"),
        ("pitting", "a network of ridges and deep pits over the cap surface"),
    ),
    "Trametes versicolor": _body_inv(
        "Trametes versicolor",
        "fruiting_body",
        "a fan- or shelf-shaped bracket, or a rosette of overlapping brackets",
        ("zonation", "concentric coloured bands across the bracket surface"),
        ("substrate", "attachment to wood, a log, or a stump"),
    ),
    "Canis lupus familiaris": _animal_inv(
        "Canis lupus familiaris",
        ("head", "a head with muzzle, eyes, and ears", 1),
        ("trunk", "a four-legged body/torso", 1),
        ("leg", "a leg", 4),
        ("tail", "a tail", 1),
    ),
    "Anas platyrhynchos": _animal_inv(
        "Anas platyrhynchos",
        ("head", "a head with a flat bill and eyes", 1),
        ("body", "a plump body/torso", 1),
        ("wing", "a wing", 2),
        ("leg", "a webbed leg/foot", 2),
        ("tail", "a short tail", 1),
    ),
    "Danaus plexippus": _animal_inv(
        "Danaus plexippus",
        ("head", "a head with two antennae", 1),
        ("thorax", "the thorax (mid-body segment)", 1),
        ("abdomen", "the abdomen (rear body segment)", 1),
        ("wing", "a wing", 4),
        ("leg", "a leg", 6),
    ),
    "Carassius auratus": _animal_inv(
        "Carassius auratus",
        ("head", "a head with eyes and mouth", 1),
        ("body", "a streamlined fish body", 1),
        ("caudal_fin", "the tail/caudal fin", 1),
        ("pectoral_fin", "a side (pectoral) fin", 2),
        ("dorsal_fin", "the top (dorsal) fin", 1),
    ),
}


def inventory_for(taxon: str) -> TaxonInventory | None:
    return ORGAN_INVENTORY.get(taxon)
