"""`reference_qa` on edge inputs: each test below failed on the code before its fix.

* A Commons gallery entry carries its `pageid` as `photo_id`
  (`scripts/source_reference_gallery._commons_row`); `assess_independence` read every
  `photo_id` as an iNaturalist photo id, so a Commons photo whose pageid equalled a recon
  input's iNat photo id was rejected as that input.
* `photo_identity` matched the whole URL, query string included: a Commons URL with `?...`
  named a file that does not exist (the circular direction: its input went unmatched), and
  `/photos/<digits>` anywhere in a URL, a Flickr NSID or a query parameter, read as an iNat id.
* `photo_identity` raised TypeError on a non-string `url`, so one manifest entry with a
  numeric `url` stopped QA for its whole gallery before the manifest was written.
* `assess_independence` stripped a `photo_id` to decide it was not blank, then used the
  unstripped value, so " 123 " never matched inat:123.
* `species_matches` passed a panel with a repeated taxon through, so BioCLIP ranked the claim
  against itself: the margin read 0 and a `min_margin` claim that won outright failed.
* `qa_reference_image` passed a `composition` whose `isolated` was None, the one check where
  a result with no verdict still passed (#147).

Each has a positive control: the valid input beside it still gets its old answer.
"""

from __future__ import annotations

import json

import pytest

from app.reference_qa import (
    assess_independence,
    photo_identity,
    qa_reference_image,
    recon_input_photo_ids,
    species_matches,
)

_INAT = "https://inaturalist-open-data.s3.amazonaws.com/photos/{}/medium.jpg"
_COMMONS = "https://upload.wikimedia.org/wikipedia/commons"


# --- a Commons pageid is not an iNaturalist photo id -----------------------------------------


def test_a_commons_entrys_pageid_is_not_read_as_an_inat_photo_id():
    inputs = {"inat:27005174"}
    commons = f"{_COMMONS}/thumb/6/6f/Rose.jpg/800px-Rose.jpg"
    assert assess_independence(photo_id=27005174, url=commons, input_photo_ids=inputs) == {
        "ok": True,
        "identity": None,
        "abstained": False,
    }
    # positive control: the same id on an iNaturalist entry IS that input
    assert assess_independence(
        photo_id=27005174, url=_INAT.format(27005174), input_photo_ids=inputs
    ) == {"ok": False, "identity": "inat:27005174", "abstained": False}


def test_a_commons_entry_is_still_matched_by_its_file_name():
    commons = f"{_COMMONS}/thumb/6/6f/Rose.jpg/800px-Rose.jpg"
    assert assess_independence(
        photo_id=555, url=commons, input_photo_ids={"wikimedia:Rose.jpg"}
    ) == {"ok": False, "identity": "wikimedia:Rose.jpg", "abstained": False}


def test_an_id_beside_an_unrecognised_url_is_still_an_inat_candidate():
    """An entry whose url is missing or unparsed must not slip through unchecked."""
    for url in (None, "https://example.com/x.jpg"):
        assert assess_independence(photo_id=7, url=url, input_photo_ids={"inat:7"})["ok"] is False


# --- the query string and fragment are not part of the photo ---------------------------------


@pytest.mark.parametrize("suffix", ["?download", "?20200101120000", "#file", "?a=1#b"])
def test_a_commons_url_with_a_query_or_fragment_is_the_same_file(suffix):
    assert photo_identity(f"{_COMMONS}/6/6f/Rose.jpg{suffix}") == "wikimedia:Rose.jpg"
    # positive control
    assert photo_identity(f"{_COMMONS}/6/6f/Rose.jpg") == "wikimedia:Rose.jpg"


def test_a_percent_encoded_question_mark_stays_in_the_file_name():
    """Only a literal `?` starts the query; an encoded one is part of the Commons name."""
    assert photo_identity(f"{_COMMONS}/6/6f/Why%3F.jpg") == "wikimedia:Why?.jpg"


def test_a_sidecar_whose_commons_url_has_a_query_excludes_the_gallery_copy(tmp_path):
    """The end-to-end circular case: the recon input's URL carries a cache-busting query, the
    gallery copy is the thumbnail of the same file."""
    (tmp_path / "rose_ref.json").write_text(
        json.dumps({"download_url": f"{_COMMONS}/6/6f/Rose.jpg?20200101"})
    )
    ids = recon_input_photo_ids(tmp_path)
    gallery_url = f"{_COMMONS}/thumb/6/6f/Rose.jpg/800px-Rose.jpg"
    assert assess_independence(url=gallery_url, input_photo_ids=ids)["ok"] is False


@pytest.mark.parametrize(
    "url",
    [
        "https://www.flickr.com/photos/12345678@N00/5555555555",
        "https://example.com/view?next=/photos/12345678",
        "https://example.com/page#/photos/12345678",
        "https://static.inaturalist.org/photos/12345678abc/medium.jpg",
    ],
)
def test_photos_digits_that_are_not_an_inat_photo_segment_have_no_identity(url):
    assert photo_identity(url) is None
    # positive control: a real iNaturalist photo path, with and without a query
    assert photo_identity(_INAT.format(12345678)) == "inat:12345678"
    assert photo_identity("https://www.inaturalist.org/photos/12345678") == "inat:12345678"
    assert photo_identity("https://www.inaturalist.org/photos/12345678?size=large") == (
        "inat:12345678"
    )


# --- a non-string url is unrecognised, not a crash -------------------------------------------


@pytest.mark.parametrize("url", [12345, 1.5, ["https://x/photos/1/a.jpg"], {"u": 1}, b"/photos/1"])
def test_a_non_string_url_has_no_identity(url):
    assert photo_identity(url) is None


def test_a_gallery_entry_with_a_numeric_url_is_still_judged_by_its_photo_id():
    assert assess_independence(photo_id=9, url=9, input_photo_ids={"inat:9"}) == {
        "ok": False,
        "identity": "inat:9",
        "abstained": False,
    }
    assert assess_independence(photo_id=8, url=9, input_photo_ids={"inat:9"})["ok"] is True


def test_a_sidecar_with_a_non_string_url_falls_through_to_the_next_key(tmp_path):
    (tmp_path / "a_ref.json").write_text(
        json.dumps({"download_url": 42, "source_url": _INAT.format(3)})
    )
    (tmp_path / "b_ref.json").write_text(json.dumps({"download_url": _INAT.format(4)}))
    assert recon_input_photo_ids(tmp_path) == {"inat:3", "inat:4"}


# --- a padded photo_id is the id it pads -----------------------------------------------------


@pytest.mark.parametrize("photo_id", [" 123", "123 ", "\t123\n"])
def test_a_padded_photo_id_matches_its_input(photo_id):
    assert assess_independence(photo_id=photo_id, input_photo_ids={"inat:123"}) == {
        "ok": False,
        "identity": "inat:123",
        "abstained": False,
    }


# --- a repeated panel entry is ranked once ---------------------------------------------------


@pytest.fixture
def bioclip(monkeypatch):
    """`species_id.zero_shot` stand-in: a fixed score per label, softmaxed like the real one,
    so `classify_species` runs for real over whatever panel it is handed."""
    import numpy as np

    scores = {"Solanum lycopersicum": 5.0, "Zea mays": 1.0, "Rosa": 0.0}
    panels: list[list[str]] = []

    def zero_shot(bundle, png, labels):
        taxa = [lab.removeprefix("a photo of ").removesuffix(".") for lab in labels]
        panels.append(taxa)
        z = np.array([scores[t] for t in taxa])
        e = np.exp(z - z.max())
        return {lab: float(p) for lab, p in zip(labels, e / e.sum())}

    monkeypatch.setattr("app.species_id.zero_shot", zero_shot)
    return panels


def test_a_repeated_claim_in_the_panel_is_ranked_once(bioclip):
    panel = ["Solanum lycopersicum", "Zea mays", "Solanum lycopersicum", "Rosa"]
    r = species_matches(
        object(), b"png", claimed_taxon="Solanum lycopersicum", panel=panel, min_margin=0.5
    )
    assert bioclip == [["Solanum lycopersicum", "Zea mays", "Rosa"]]
    assert r["ok"] is True and r["top"] == "Solanum lycopersicum"
    assert r["margin"] > 0.5
    # positive control: the same panel without the repeat gives the same answer
    clean = species_matches(
        object(),
        b"png",
        claimed_taxon="Solanum lycopersicum",
        panel=["Solanum lycopersicum", "Zea mays", "Rosa"],
        min_margin=0.5,
    )
    assert clean == r


def test_a_repeated_rival_is_ranked_once(bioclip):
    species_matches(object(), b"png", claimed_taxon="Rosa", panel=["Zea mays", "Zea mays", "Rosa"])
    assert bioclip == [["Zea mays", "Rosa"]]


# --- a composition result with no verdict fails ----------------------------------------------


def test_a_composition_with_a_none_verdict_fails():
    out = qa_reference_image(composition={"isolated": None, "note": ""})
    assert out == {
        "passed": False,
        "reasons": ["isolated part, not the whole organism (VLM composition)"],
    }
    # positive control: an explicit whole-organism verdict passes
    assert qa_reference_image(composition={"isolated": False}) == {"passed": True, "reasons": []}
