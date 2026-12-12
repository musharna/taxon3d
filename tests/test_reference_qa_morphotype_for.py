"""`reference_qa.morphotype_for`, pinned for a taxon in the table and one outside it (#195).

Its tests in `test_reference_qa.py` looked up only taxa that are in `MORPHOTYPE`, so the nightly
left 3 of the function's 5 mutants alive, all on the default for a taxon that is not: None, no
default at all, or "XXXX". "XXXX" would be sent to the subject judge as the form the reference
should show. None reads like "" to `assess_subject` (`morphotype or ...`), so only a test of
this function's own return value sees it, against its documented `str`.
"""

from __future__ import annotations

import pytest

from app.reference_qa import MORPHOTYPE, morphotype_for


@pytest.mark.parametrize("taxon", ["Zea mays", "rosa", "", "Canis familiaris"])
def test_a_taxon_outside_the_table_has_the_empty_morphotype(taxon):
    """Lookup is exact: a lower-case or retired spelling is outside the table too."""
    assert morphotype_for(taxon) == ""
    # positive control: a taxon in the table returns its entry, word for word
    assert morphotype_for("Trametes versicolor") == (
        "turkey tail: thin concentrically-banded brackets in overlapping tiers"
    )


def test_every_entry_is_returned_as_written():
    assert {t: morphotype_for(t) for t in MORPHOTYPE} == MORPHOTYPE
