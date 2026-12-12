"""`reference_qa.composition_applies`, pinned for every kind of inventory (#195).

Its tests in `test_reference_qa.py` passed the inventories of real taxa, never None, so the
mutant that answers True for a taxon with no inventory survived the nightly. The gallery QA
then asks the plant-and-fungus composition question about a taxon it knows nothing of.
"""

from __future__ import annotations

from app.organ_inventory import Organ, TaxonInventory
from app.reference_qa import composition_applies

_PLANT = TaxonInventory("P", (Organ("stem", "s", True), Organ("leaf", "l", True)))


def test_no_inventory_means_composition_does_not_apply():
    assert composition_applies(None) is False
    # positive control: a plant inventory does
    assert composition_applies(_PLANT) is True


def test_a_paired_part_marks_an_animal():
    legs = TaxonInventory("A", (Organ("torso", "t", True), Organ("leg", "l", True, complement=4)))
    assert composition_applies(legs) is False
    wings = TaxonInventory("B", (Organ("wing", "w", False, complement=2),))
    assert composition_applies(wings) is False


def test_singular_parts_only_is_a_plant_or_fungus():
    assert composition_applies(_PLANT) is True
    assert (
        composition_applies(TaxonInventory("F", (Organ("cap", "c", True, complement=1),))) is True
    )
    assert composition_applies(TaxonInventory("E", ())) is True
