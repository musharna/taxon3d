"""`commission.common_name`, the name every commission prompt calls the organism by.

Its only refusal test matched the taxon in the message, so 3 of its 4 mutants survived mutmut
(#195): the rest of the message, which tells whoever hits it where the fix goes, could be changed
unseen. Here the whole message is compared, beside names that resolve.
"""

from __future__ import annotations

import pytest

from app import commission


def test_a_registered_taxon_gets_its_common_name():
    assert commission.common_name("Danaus plexippus") == "monarch butterfly"
    assert commission.common_name("Zea mays") == "maize (corn)"


def test_an_unnamed_taxon_is_a_key_error_that_says_where_to_add_it():
    with pytest.raises(KeyError) as caught:
        commission.common_name("Nonexistent species")

    assert caught.value.args == (
        "no common name for 'Nonexistent species' — add it to SPECIES_COMMON; every taxon in "
        "ORGAN_INVENTORY must be nameable",
    )
    # `from None`: the lookup's own KeyError is not chained onto the one raised.
    assert caught.value.__cause__ is None and caught.value.__suppress_context__ is True
    assert commission.common_name("Carassius auratus") == "goldfish"
