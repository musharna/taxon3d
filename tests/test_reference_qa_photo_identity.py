"""`reference_qa.photo_identity`, pinned to exact values (nightly mutation survivors, #195).

`test_reference_independence.py` checks that a Commons file and its thumbnail have the SAME
identity, by comparing the two results with each other. A Wikimedia URL that parsed to None
on both sides still passed (None == None), so the mutant that drops the Commons branch
altogether survived. Every test here compares the returned identity with a literal.
"""

from __future__ import annotations

import pytest

from app.reference_qa import photo_identity

_COMMONS = "https://upload.wikimedia.org/wikipedia/commons"


@pytest.mark.parametrize(
    "url",
    [
        "https://inaturalist-open-data.s3.amazonaws.com/photos/27005174/original.jpg",
        "https://inaturalist-open-data.s3.amazonaws.com/photos/27005174/medium.jpg",
        "https://static.inaturalist.org/photos/27005174/square.jpeg?1544130401",
    ],
)
def test_every_inaturalist_rendition_is_the_photo_id(url):
    assert photo_identity(url) == "inat:27005174"


@pytest.mark.parametrize(
    "url",
    [
        f"{_COMMONS}/6/6f/DoubleDelightHybridTeaRoseBush-4.jpg",
        f"{_COMMONS}/thumb/6/6f/DoubleDelightHybridTeaRoseBush-4.jpg/1280px-Double.jpg",
    ],
)
def test_a_commons_file_and_its_thumbnail_are_the_file_name(url):
    assert photo_identity(url) == "wikimedia:DoubleDelightHybridTeaRoseBush-4.jpg"


def test_a_percent_encoded_commons_name_is_decoded():
    """The thumbnail path and the file page spell a non-ASCII name differently; decoded, both
    are the one file."""
    url = f"{_COMMONS}/thumb/a/a9/Fr%C3%BChling_Rose.jpg/800px-Fr%C3%BChling_Rose.jpg"
    assert photo_identity(url) == "wikimedia:Frühling_Rose.jpg"


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "https://example.com/nothing.jpg",
        # the hash directories are one and two lowercase hex digits; anything else is not Commons
        f"{_COMMONS}/6/6g/Not_a_hash_dir.jpg",
        "https://www.inaturalist.org/observations/27005174",
    ],
)
def test_an_unrecognised_url_has_no_identity(url):
    assert photo_identity(url) is None
    # positive control: the same function does recognise a Commons file
    assert photo_identity(f"{_COMMONS}/6/6f/A.jpg") == "wikimedia:A.jpg"
