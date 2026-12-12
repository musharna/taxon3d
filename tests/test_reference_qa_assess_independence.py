"""`reference_qa.assess_independence`, pinned to whole results (nightly mutation survivors, #195).

Its tests in `test_reference_independence.py` read `ok` alone, so the nightly left 5 of the
function's 31 mutants alive: the `abstained` flag of a judged photo (renamed or set to True)
and the guard that keeps a missing or blank `photo_id` out of the candidates could change with
no test failing. Each test here compares the whole returned dict.
"""

from __future__ import annotations

import pytest

from app.reference_qa import assess_independence

_INAT = "https://inaturalist-open-data.s3.amazonaws.com/photos/{}/medium.jpg"
_COMMONS = "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6f/A.jpg/800px-A.jpg"
_INPUTS = {"inat:27005174", "wikimedia:A.jpg"}

_CLEAN = {"ok": True, "identity": None, "abstained": False}


@pytest.mark.parametrize("inputs", [None, set()])
def test_with_no_inputs_on_record_it_abstains(inputs):
    assert assess_independence(
        photo_id=27005174, url=_INAT.format(27005174), input_photo_ids=inputs
    ) == {"ok": True, "identity": None, "abstained": True}


@pytest.mark.parametrize(
    "kw, identity",
    [
        ({"url": _INAT.format(27005174)}, "inat:27005174"),
        ({"photo_id": 27005174}, "inat:27005174"),
        ({"photo_id": "27005174", "url": "https://example.com/x.jpg"}, "inat:27005174"),
        ({"url": _COMMONS}, "wikimedia:A.jpg"),
    ],
)
def test_a_photo_that_is_a_recon_input_fails_and_names_the_input(kw, identity):
    assert assess_independence(input_photo_ids=_INPUTS, **kw) == {
        "ok": False,
        "identity": identity,
        "abstained": False,
    }
    # positive control in the same test: a different photo is independent
    assert assess_independence(photo_id=1, url=_INAT.format(1), input_photo_ids=_INPUTS) == _CLEAN


@pytest.mark.parametrize("photo_id", [None, "", "   "])
def test_a_missing_or_blank_photo_id_is_not_a_candidate(photo_id):
    """A missing id is not read as the id "None", nor a blank one as "" or "   ": the input set
    below holds each identity those would spell, and none of them is matched."""
    spelled = {"inat:None", "inat:", "inat:   "}
    assert assess_independence(photo_id=photo_id, input_photo_ids=spelled) == _CLEAN
    # positive control: an id that is there is a candidate against the same set
    assert assess_independence(photo_id="None", input_photo_ids=spelled) == {
        "ok": False,
        "identity": "inat:None",
        "abstained": False,
    }


def test_an_independent_photo_passes_without_abstaining():
    assert (
        assess_independence(photo_id=99999999, url=_INAT.format(99999999), input_photo_ids=_INPUTS)
        == _CLEAN
    )
    assert assess_independence(input_photo_ids=_INPUTS) == _CLEAN
