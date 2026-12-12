"""`commission._body_plan`, the "what must this organism have" block of every commission prompt.

Its tests looked for a word or two in a whole prompt ("cap", "pectoral", "2"), so 20 of its 30
mutants survived mutmut (#195): the line for a taxon with no inventory, the letter case of every
line, the "exactly N" count and the optional-organs line could change unseen. Here the inventory is one the test writes, handed
in through `inventory_for`, and each test compares the whole block with a literal. One test also
reads a real registered taxon, so the block is pinned for the registry the metric scores against.
"""

from __future__ import annotations

from app import commission
from app.organ_inventory import Organ, TaxonInventory


def _given(monkeypatch, inventory):
    """Make `inventory_for` return `inventory` and record every taxon it is asked about."""
    asked: list[str] = []

    def inventory_for(taxon):
        asked.append(taxon)
        return inventory

    monkeypatch.setattr(commission, "inventory_for", inventory_for)
    return asked


def test_a_taxon_with_no_inventory_is_asked_for_the_whole_organism(monkeypatch):
    asked = _given(monkeypatch, None)

    assert commission._body_plan("Taxon incognitum") == (
        "- Build real geometry for the whole organism: every structure a specimen visibly has."
    )
    assert asked == ["Taxon incognitum"]


def test_required_organs_are_listed_with_a_count_only_above_one_then_the_optional_ones(
    monkeypatch,
):
    inventory = TaxonInventory(
        taxon="Testus exemplaris",
        organs=(
            Organ("body", "a body", True),
            Organ("crest", "a crest", False),
            Organ("wing", "a wing", True, complement=2),
            Organ("leg", "a leg", True, complement=6),
            Organ("spot", "a spot", False, complement=3),
        ),
    )
    asked = _given(monkeypatch, inventory)

    assert commission._body_plan("Testus exemplaris") == (
        "- Build real geometry for the whole organism. A specimen must show:\n"
        "    - a body\n"
        "    - a wing (exactly 2 of them)\n"
        "    - a leg (exactly 6 of them)\n"
        "  Where this specimen has them, also include: a crest; a spot."
    )
    assert asked == ["Testus exemplaris"]


def test_with_no_optional_organs_there_is_no_optional_line(monkeypatch):
    inventory = TaxonInventory(taxon="Testus", organs=(Organ("body", "a body", True),))
    _given(monkeypatch, inventory)

    assert commission._body_plan("Testus") == (
        "- Build real geometry for the whole organism. A specimen must show:\n    - a body"
    )


def test_one_optional_organ_is_listed_alone(monkeypatch):
    inventory = TaxonInventory(
        taxon="Testus",
        organs=(Organ("body", "a body", True), Organ("crest", "a crest", False)),
    )
    _given(monkeypatch, inventory)

    assert commission._body_plan("Testus") == (
        "- Build real geometry for the whole organism. A specimen must show:\n"
        "    - a body\n"
        "  Where this specimen has them, also include: a crest."
    )


def test_the_registered_goldfish_is_asked_for_its_paired_fins():
    assert commission._body_plan("Carassius auratus") == (
        "- Build real geometry for the whole organism. A specimen must show:\n"
        "    - a head with eyes and mouth\n"
        "    - a streamlined fish body\n"
        "    - the tail/caudal fin\n"
        "    - a side (pectoral) fin (exactly 2 of them)\n"
        "    - the top (dorsal) fin"
    )
