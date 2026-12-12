"""`reference_qa.assess_organ_coverage`, pinned to the whole request and result (#195).

Its tests in `test_reference_qa.py` read `fruit_only` and `category` from a client that ignored
what it was sent, so the nightly left 17 of the function's 58 mutants alive: the model, the
token budget, the tool list and the forced tool choice it sends, and the `score`,
`organs_present` and `note` it returns, could change with no test failing. Each test here
records the request and compares the whole returned dict.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app.completeness import COMPLETENESS_TOOL
from app.judge import JUDGE_MODEL
from app.organ_inventory import Organ, TaxonInventory
from app.reference_qa import _photo_messages, assess_organ_coverage

_JPEG = b"\xff\xd8\xff jpeg"

# Two required organs: organ coverage can tell a fruit-only photo from a whole plant.
_PLANT = TaxonInventory(
    taxon="Solanum lycopersicum",
    organs=(
        Organ("vegetative_axis", "stem", True),
        Organ("foliage", "leaves", True),
        Organ("reproductive_fruit", "fruit", False),
    ),
)
# One required organ: the body IS the organism, so organ coverage cannot tell.
_BODY = TaxonInventory(
    taxon="Boletus edulis",
    organs=(Organ("fruiting_body", "cap and stipe", True), Organ("substrate", "soil", False)),
)


class _Client:
    """Anthropic-like client: records every request, answers with one record_completeness call."""

    def __init__(self, payload):
        self.payload = payload
        self.requests: list[dict] = []
        self.messages = self

    def create(self, **kw):
        self.requests.append(kw)
        return NS(content=[NS(type="tool_use", name="record_completeness", input=self.payload)])


def _checklist(inv, present):
    return [
        {"key": o.key, "status": "present" if o.key in present else "absent"} for o in inv.organs
    ]


def test_the_request_is_one_forced_record_completeness_call_on_the_photo_turn():
    client = _Client({"organs_present": _checklist(_PLANT, {"foliage"}), "note": "n"})
    assess_organ_coverage(client, _JPEG, inventory=_PLANT)
    assert client.requests == [
        {
            "model": JUDGE_MODEL,
            "max_tokens": 500,
            "tools": [COMPLETENESS_TOOL],
            "tool_choice": {"type": "tool", "name": "record_completeness"},
            "messages": _photo_messages(_JPEG, _PLANT),
        }
    ]


@pytest.mark.parametrize(
    "present, category, score, fruit_only",
    [
        ({"reproductive_fruit"}, "isolated-organ", 0.0, True),
        ({"vegetative_axis", "foliage", "reproductive_fruit"}, "complete", 1.0, False),
        ({"foliage", "reproductive_fruit"}, "partial-organism", 0.5, False),
        (set(), "fragment", 0.0, False),
    ],
)
def test_a_plant_photo_returns_its_whole_coverage(present, category, score, fruit_only):
    organs = _checklist(_PLANT, present)
    client = _Client({"organs_present": organs, "note": "what the judge saw"})
    assert assess_organ_coverage(client, _JPEG, inventory=_PLANT) == {
        "category": category,
        "score": score,
        "organs_present": organs,
        "note": "what the judge saw",
        "fruit_only": fruit_only,
    }


@pytest.mark.parametrize(
    "present, category, score",
    [
        ({"substrate"}, "isolated-organ", 0.0),
        ({"fruiting_body"}, "complete", 1.0),
        (set(), "fragment", 0.0),
    ],
)
def test_a_one_required_organ_body_plan_defers_fruit_only(present, category, score):
    """Even an 'isolated-organ' reading leaves the question to composition (`None`), since a
    lone fruiting body and the whole fungus are the same photo to organ coverage."""
    organs = _checklist(_BODY, present)
    client = _Client({"organs_present": organs, "note": ""})
    assert assess_organ_coverage(client, _JPEG, inventory=_BODY) == {
        "category": category,
        "score": score,
        "organs_present": organs,
        "note": "",
        "fruit_only": None,
    }


def test_a_call_without_a_note_returns_an_empty_note():
    organs = _checklist(_PLANT, {"reproductive_fruit"})
    client = _Client({"organs_present": organs})
    assert assess_organ_coverage(client, _JPEG, inventory=_PLANT) == {
        "category": "isolated-organ",
        "score": 0.0,
        "organs_present": organs,
        "note": "",
        "fruit_only": True,
    }
