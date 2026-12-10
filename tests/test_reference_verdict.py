"""`reference_qa.qa_reference_image`, pinned to exact values (nightly mutation survivors, #195).

`qa_reference_image` is the last step of reference-gallery QA. It turns the checks' results into
the `passed` and `reasons` that `scripts/qa_reference_gallery.py` writes into a gallery manifest
as `passed_qa` and `qa_reasons`. Only a photo recorded `passed_qa: true` is shown to a voter, and
`qa_reasons` is the only record of why one was hidden.

The tests elsewhere (test_reference_qa.py, test_reference_independence.py) check `passed` and
that a few letters of a reason appear somewhere in the list ("fruit", "species mismatch",
"isolated part", "subject", "input"), and none of them sends an organ result of category
`fragment`. The nightly mutation run left 36 of this function's 83 mutants alive under them: the
wording of every reason, the field each reason quotes (the species read, the subject and its
verdict, the photo's identity), and the whole `fragment` check could change with no test failing.
Every test here compares a whole value, so a change to any of those fails one of them.

The nine mutants those tests still left alive all changed the `True` in `.get("ok", True)`,
which only a check result with no `ok` reaches, and which passed it. The function no longer has
that default; the last section of this file holds its regression test.

Two of the tests go through the function's one caller, the gallery script, so the result is also
read where it lands: in the manifest. No test here reaches the network or a GPU. The model client
is a stub that answers each forced tool call from a table, and the BioCLIP classifier is replaced
by a function that returns a fixed ranking.
"""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace as NS

import pytest

from app import reference_qa
from app.organ_inventory import inventory_for
from scripts import qa_reference_gallery as gallery_qa

qa = reference_qa.qa_reference_image

_PASS = {"passed": True, "reasons": []}

# The reasons, written out in full. `qa_reasons` is what a person reads to learn why a photo was
# hidden, so an edit to this wording should arrive as a change to this text.
_FRUIT_ONLY = "fruit-only / isolated-organ reference (organ-coverage)"
_FRAGMENT = "fragment — no expected organ visible"
_ISOLATED = "isolated part, not the whole organism (VLM composition)"
_SPECIES_MAIZE = "species mismatch — reads as 'Zea mays', not the claimed taxon"
_SUBJECT_HERON = (
    "subject is 'Ardea herodias' (different_organism), not the claimed organism in the expected "
    "form"
)
_INPUT_27005174 = (
    "this photo IS a reconstruction input (inat:27005174) — showing it as the reference is circular"
)

# Each check's result, in the shape that check returns it, once approving and once objecting.
# `test_organ_coverage_results_...` and `test_a_scored_gallery_...` below run the checks
# themselves, so these shapes are not only this file's belief about them.
_ORGAN_COMPLETE = {
    "category": "complete",
    "score": 1.0,
    "organs_present": [],
    "note": "whole plant",
    "fruit_only": False,
}
_ORGAN_FRUIT_ONLY = {
    **_ORGAN_COMPLETE,
    "category": "isolated-organ",
    "score": 0.0,
    "fruit_only": True,
}
_ORGAN_FRAGMENT = {**_ORGAN_COMPLETE, "category": "fragment", "score": 0.0}
_COMPOSITION_WHOLE = {"isolated": False, "note": "growing on its substrate"}
_COMPOSITION_ISOLATED = {"isolated": True, "note": "a lone cut cap"}
_SPECIES_MATCH = {"ok": True, "top": "Solanum lycopersicum", "prob": 0.9, "margin": 0.8}
_SPECIES_MISMATCH = {"ok": False, "top": "Zea mays", "prob": 0.9, "margin": 0.8}
_SUBJECT_MATCH = {"ok": True, "subject": "Carassius auratus", "verdict": "match", "note": ""}
_SUBJECT_OTHER = {
    "ok": False,
    "subject": "Ardea herodias",
    "verdict": "different_organism",
    "note": "a heron holding the fish",
}
_INDEPENDENT = {"ok": True, "identity": None, "abstained": False}
_IS_AN_INPUT = {"ok": False, "identity": "inat:27005174", "abstained": False}


@pytest.mark.parametrize(
    ("check", "objecting", "approving", "reason"),
    [
        ("organ", _ORGAN_FRUIT_ONLY, _ORGAN_COMPLETE, _FRUIT_ONLY),
        ("organ", _ORGAN_FRAGMENT, _ORGAN_COMPLETE, _FRAGMENT),
        ("composition", _COMPOSITION_ISOLATED, _COMPOSITION_WHOLE, _ISOLATED),
        ("species", _SPECIES_MISMATCH, _SPECIES_MATCH, _SPECIES_MAIZE),
        ("subject", _SUBJECT_OTHER, _SUBJECT_MATCH, _SUBJECT_HERON),
        ("independence", _IS_AN_INPUT, _INDEPENDENT, _INPUT_27005174),
    ],
    ids=["fruit-only", "fragment", "composition", "species", "subject", "independence"],
)
def test_a_check_that_objects_fails_the_photo_with_exactly_its_reason(
    check, objecting, approving, reason
):
    """One check at a time, the other four not run (`None`), as the gallery script leaves
    composition for an animal and species on a host without BioCLIP."""
    assert qa(**{check: objecting}) == {"passed": False, "reasons": [reason]}
    # The same check, approving, passes: the photo above failed for what the check said, not
    # because this check was run at all.
    assert qa(**{check: approving}) == _PASS


def test_organ_coverage_that_cannot_tell_fruit_only_does_not_object():
    """`fruit_only` is None for a body plan with one required organ (fungi): organ coverage
    cannot tell a body-only photo from a complete one there, and leaves it to composition."""
    cannot_tell = {**_ORGAN_COMPLETE, "fruit_only": None}
    assert qa(organ=cannot_tell) == _PASS
    # None is not a pass for the whole organ check: a fungus photo with no organ in it at all
    # carries the same None and still fails, as a fragment.
    assert qa(organ={**cannot_tell, "category": "fragment", "score": 0.0}) == {
        "passed": False,
        "reasons": [_FRAGMENT],
    }


def test_every_objection_is_listed_in_the_order_the_checks_are_read():
    """A photo can be wrong in several ways at once, and the manifest should say all of them."""
    assert qa(
        organ=_ORGAN_FRAGMENT,
        composition=_COMPOSITION_ISOLATED,
        species=_SPECIES_MISMATCH,
        subject=_SUBJECT_OTHER,
        independence=_IS_AN_INPUT,
    ) == {
        "passed": False,
        "reasons": [_FRAGMENT, _ISOLATED, _SPECIES_MAIZE, _SUBJECT_HERON, _INPUT_27005174],
    }
    assert qa(
        organ=_ORGAN_FRUIT_ONLY,
        composition=_COMPOSITION_WHOLE,
        species=_SPECIES_MISMATCH,
        subject=_SUBJECT_MATCH,
        independence=_IS_AN_INPUT,
    ) == {"passed": False, "reasons": [_FRUIT_ONLY, _SPECIES_MAIZE, _INPUT_27005174]}
    # All five checks run and none objects: the photo passes with nothing recorded against it.
    assert (
        qa(
            organ=_ORGAN_COMPLETE,
            composition=_COMPOSITION_WHOLE,
            species=_SPECIES_MATCH,
            subject=_SUBJECT_MATCH,
            independence=_INDEPENDENT,
        )
        == _PASS
    )


# --- the checks' own results -----------------------------------------------------------------
#
# The dicts above are written by hand. The tests below run the checks themselves and hand their
# results to `qa_reference_image`, so a key the function reads but a check never writes (or
# writes under another name) shows up as a wrong verdict or a reason that quotes `None`.

_JPEG = b"\xff\xd8\xff"  # the magic bytes the checks sniff a JPEG by; each photo adds its own tail


class _Judge:
    """Anthropic-like client. Answers each forced tool call from `answers`, a table keyed by the
    photo the request carries and then by the tool it forces. A call the table does not hold
    is a KeyError, so a check cannot be answered by accident."""

    def __init__(self, answers: dict[bytes, dict[str, dict]]):
        self.answers = answers
        self.messages = self

    def create(self, **kw):
        tool = kw["tool_choice"]["name"]
        photo = base64.b64decode(kw["messages"][0]["content"][0]["source"]["data"])
        return NS(content=[NS(type="tool_use", name=tool, input=self.answers[photo][tool])])


def _organ_coverage(taxon: str, present: set[str]) -> dict:
    """`assess_organ_coverage` for a photo of `taxon` in which only `present` organs are seen."""
    inventory = inventory_for(taxon)
    photo = _JPEG + b" organ coverage"
    checklist = [
        {"key": o.key, "status": "present" if o.key in present else "absent"}
        for o in inventory.organs
    ]
    judge = _Judge({photo: {"record_completeness": {"organs_present": checklist, "note": "n"}}})
    return reference_qa.assess_organ_coverage(judge, photo, inventory=inventory)


def test_organ_coverage_results_fail_a_fruit_only_photo_and_a_fragment_and_pass_a_whole_plant():
    tomato, porcini = "Solanum lycopersicum", "Boletus edulis"
    assert qa(organ=_organ_coverage(tomato, {"reproductive_fruit"})) == {
        "passed": False,
        "reasons": [_FRUIT_ONLY],
    }
    assert qa(organ=_organ_coverage(tomato, set())) == {"passed": False, "reasons": [_FRAGMENT]}
    # A fungus has one required organ, so `fruit_only` is None for it; no organ seen at all is
    # still a fragment.
    assert qa(organ=_organ_coverage(porcini, set())) == {"passed": False, "reasons": [_FRAGMENT]}
    # The passing results, from the same check: the whole plant, and the fungus body alone.
    whole = _organ_coverage(tomato, {"vegetative_axis", "foliage", "reproductive_fruit"})
    assert (whole["category"], whole["fruit_only"]) == ("complete", False)
    assert qa(organ=whole) == _PASS
    body = _organ_coverage(porcini, {"fruiting_body"})
    assert (body["category"], body["fruit_only"]) == ("complete", None)
    assert qa(organ=body) == _PASS


# --- through the gallery script ----------------------------------------------------------------

_INAT = "https://inaturalist-open-data.s3.amazonaws.com/photos"


def _write_gallery(root, slug: str, items: list[dict], photos: dict[str, bytes]):
    folder = root / slug
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(items))
    for name, data in photos.items():
        (folder / name).write_bytes(data)
    return folder / "manifest.json"


def test_a_scored_gallery_records_each_photos_verdict_and_reasons(tmp_path, monkeypatch):
    """Four porcini photos through `qa_gallery`: every check is the real one, answered by a stub
    model and a fixed species ranking, and the manifest it writes is compared whole."""
    whole, cut, agaric, recon_input = (
        _JPEG + b" whole porcini",
        _JPEG + b" cut cap",
        _JPEG + b" fly agaric",
        _JPEG + b" recon input",
    )
    shows_whole = {"shows": "whole_organism", "note": "on the forest floor"}
    is_porcini = {"subject": "Boletus edulis", "verdict": "match", "note": "whole fruiting body"}
    judge = _Judge(
        {
            whole: {"record_composition": shows_whole, "record_subject": is_porcini},
            cut: {
                "record_composition": {"shows": "isolated_part", "note": "a cut cap on a table"},
                "record_subject": is_porcini,
            },
            agaric: {
                "record_composition": shows_whole,
                "record_subject": {
                    "subject": "Amanita muscaria",
                    "verdict": "different_organism",
                    "note": "a red cap with white warts",
                },
            },
            recon_input: {"record_composition": shows_whole, "record_subject": is_porcini},
        }
    )
    reads_as = {
        whole: "Boletus edulis",
        cut: "Boletus edulis",
        agaric: "Amanita muscaria",
        recon_input: "Boletus edulis",
    }
    monkeypatch.setattr(
        "app.species_id.classify_species",
        lambda bundle, png, panel, **kw: {
            "top": reads_as[png],
            "prob": 0.9,
            "margin": 0.8,
            "ranked": [],
        },
    )
    items = [
        {"file": "1.jpg", "photo_id": 101, "url": f"{_INAT}/101/medium.jpg"},
        {"file": "2.jpg", "photo_id": 102, "url": f"{_INAT}/102/medium.jpg"},
        {"file": "3.jpg", "photo_id": 103, "url": f"{_INAT}/103/medium.jpg"},
        {"file": "4.jpg", "photo_id": 27005174, "url": f"{_INAT}/27005174/medium.jpg"},
    ]
    manifest = _write_gallery(
        tmp_path,
        "boletus_edulis",
        items,
        {"1.jpg": whole, "2.jpg": cut, "3.jpg": agaric, "4.jpg": recon_input},
    )
    monkeypatch.setattr(gallery_qa, "GALLERY_ROOT", tmp_path)

    summary = gallery_qa.qa_gallery(
        "boletus_edulis",
        client=judge,
        bundle=object(),  # stands in for the BioCLIP model: only the patched classifier sees it
        input_photo_ids={"inat:27005174"},
    )

    assert summary == {"slug": "boletus_edulis", "taxon": "Boletus edulis", "n": 4, "passed": 1}
    assert json.loads(manifest.read_text()) == [
        # The one photo no check objects to is the one a voter will see.
        {**items[0], "passed_qa": True, "qa_reasons": []},
        {**items[1], "passed_qa": False, "qa_reasons": [_ISOLATED]},
        {
            **items[2],
            "passed_qa": False,
            "qa_reasons": [
                "species mismatch — reads as 'Amanita muscaria', not the claimed taxon",
                "subject is 'Amanita muscaria' (different_organism), not the claimed organism "
                "in the expected form",
            ],
        },
        # A good photo of the right species, hidden only because a reconstruction was made
        # from it.
        {**items[3], "passed_qa": False, "qa_reasons": [_INPUT_27005174]},
    ]


def test_rejudging_independence_twice_records_the_reason_once(tmp_path, monkeypatch):
    """`independence_only` drops an earlier independence reason before it adds the new one, and
    finds it by the words "reconstruction input". So the reason's wording is also what keeps a
    second run from recording it twice."""
    items = [
        {"file": "1.jpg", "photo_id": 101, "passed_qa": True, "qa_reasons": []},
        {"file": "2.jpg", "photo_id": 27005174, "passed_qa": True, "qa_reasons": []},
        # Already failed by another check, and known as an input only by its url.
        {
            "file": "3.jpg",
            "url": f"{_INAT}/31415926/medium.jpg",
            "passed_qa": False,
            "qa_reasons": [_ISOLATED],
        },
    ]
    manifest = _write_gallery(tmp_path, "zea_mays", items, {})
    monkeypatch.setattr(gallery_qa, "GALLERY_ROOT", tmp_path)
    inputs = {"inat:27005174", "inat:31415926"}
    rejudged = [
        # Not an input: left exactly as it was, still shown.
        items[0],
        {**items[1], "passed_qa": False, "qa_reasons": [_INPUT_27005174]},
        {
            **items[2],
            "qa_reasons": [
                _ISOLATED,
                "this photo IS a reconstruction input (inat:31415926) — showing it as the "
                "reference is circular",
            ],
        },
    ]

    for _run in ("first", "second"):
        summary = gallery_qa.independence_only("zea_mays", input_photo_ids=inputs)
        assert summary == {"slug": "zea_mays", "n": 3, "flipped": ["2.jpg", "3.jpg"]}
        assert json.loads(manifest.read_text()) == rejudged


# --- a check that was run but gave no verdict ------------------------------------------------
#
# Composition, species, subject and independence each answer with one flag: `isolated` for the
# first, `ok` for the others. A result without its flag has not approved the photo. The function
# used to pass it all the same, through `.get("ok", True)` and a bare `.get("isolated")`. That
# is the reading #147 removed from the manifest's `passed_qa`, where "nobody judged it" and
# "judged and passed" were one value. No check returns such a result today, so these inputs are
# written by hand.


def _without(result: dict, flag: str) -> dict:
    return {key: value for key, value in result.items() if key != flag}


@pytest.mark.parametrize(
    ("check", "flag", "objecting", "approving", "reason", "reason_for_nothing"),
    [
        (
            "composition",
            "isolated",
            _COMPOSITION_ISOLATED,
            _COMPOSITION_WHOLE,
            _ISOLATED,
            _ISOLATED,
        ),
        (
            "species",
            "ok",
            _SPECIES_MISMATCH,
            _SPECIES_MATCH,
            _SPECIES_MAIZE,
            "species mismatch — reads as None, not the claimed taxon",
        ),
        (
            "subject",
            "ok",
            _SUBJECT_OTHER,
            _SUBJECT_MATCH,
            _SUBJECT_HERON,
            "subject is None (None), not the claimed organism in the expected form",
        ),
        (
            "independence",
            "ok",
            _IS_AN_INPUT,
            _INDEPENDENT,
            _INPUT_27005174,
            "this photo IS a reconstruction input (None) — showing it as the reference is circular",
        ),
    ],
    ids=["composition", "species", "subject", "independence"],
)
def test_a_check_that_gave_no_verdict_fails_the_photo(
    check, flag, objecting, approving, reason, reason_for_nothing
):
    # The check's own objection with only its flag missing: what it found is still on record,
    # but it never said pass or fail.
    assert qa(**{check: _without(objecting, flag)}) == {"passed": False, "reasons": [reason]}
    # A result that says nothing at all. It fails under the wording of a judged failure (there
    # is no separate "no verdict" wording), with None where the detail would be.
    assert qa(**{check: {}}) == {"passed": False, "reasons": [reason_for_nothing]}
    # The same check with its flag present and approving still passes.
    assert qa(**{check: approving}) == _PASS


def test_an_independence_check_that_abstains_has_given_its_verdict_and_passes():
    """With no reconstruction inputs on record `assess_independence` abstains, and says so with
    an explicit `ok: True`, so that a run which could not load the inputs does not hide every
    reference photo. That is a verdict, not a missing one."""
    photo = {"photo_id": 27005174, "url": f"{_INAT}/27005174/medium.jpg"}
    abstained = reference_qa.assess_independence(**photo, input_photo_ids=set())
    assert abstained == {"ok": True, "identity": None, "abstained": True}
    assert qa(independence=abstained) == _PASS
    # The same photo, once its id is on record as an input, fails.
    found = reference_qa.assess_independence(**photo, input_photo_ids={"inat:27005174"})
    assert qa(independence=found) == {"passed": False, "reasons": [_INPUT_27005174]}
