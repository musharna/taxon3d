"""`reference_qa.recon_input_photo_ids`, pinned to exact sets (nightly mutation survivors, #195).

Its tests in `test_reference_independence.py` wrote one sidecar with a `download_url`, or one
with no URL at all, so the nightly left 6 of the function's 22 mutants alive: the two other
keys it reads (`source_url`, `url`) could be renamed, and a sidecar it cannot read or that
is not an object could END the scan (`break`) instead of skipping to the next one, with no test
failing. A sidecar here always sorts BEFORE the good ones it must not hide.
"""

from __future__ import annotations

import json

import pytest

from app.reference_qa import recon_input_photo_ids

_INAT = "https://inaturalist-open-data.s3.amazonaws.com/photos/{}/original.jpg"
_COMMONS = "https://upload.wikimedia.org/wikipedia/commons/6/6f/{}"


def _sidecar(d, name, meta):
    (d / name).write_text(meta if isinstance(meta, str) else json.dumps(meta))


def test_each_url_key_is_read_when_it_is_the_only_one(tmp_path):
    _sidecar(tmp_path, "a_ref.json", {"download_url": _INAT.format(1)})
    _sidecar(tmp_path, "b_ref.json", {"source_url": _INAT.format(2)})
    _sidecar(tmp_path, "c_ref.json", {"url": _COMMONS.format("C.jpg")})
    assert recon_input_photo_ids(tmp_path) == {"inat:1", "inat:2", "wikimedia:C.jpg"}


def test_the_first_key_that_parses_is_the_identity_and_the_rest_are_not_read(tmp_path):
    """`download_url` is the file that was fed to the generator; a `source_url` beside it is
    not added as a second input. A `download_url` in no recognised form falls through to the
    next key rather than costing the sidecar its identity."""
    _sidecar(
        tmp_path,
        "a_ref.json",
        {"download_url": _INAT.format(1), "source_url": _INAT.format(2), "url": _INAT.format(3)},
    )
    _sidecar(
        tmp_path,
        "b_ref.json",
        {"download_url": "https://example.com/x.jpg", "source_url": _INAT.format(4)},
    )
    _sidecar(tmp_path, "c_ref.json", {"download_url": None, "url": _INAT.format(5)})
    assert recon_input_photo_ids(tmp_path) == {"inat:1", "inat:4", "inat:5"}


def test_an_unparseable_sidecar_raises_naming_it(tmp_path):
    """A sidecar that does not parse used to be skipped. Its photo then never entered the
    exclusion set, so a gallery copy of a recon's own input photo passed QA as an independent
    reference: the circular case this function exists to stop."""
    _sidecar(tmp_path, "a_ref.json", '{"download_url": "' + _INAT.format(1) + '"')
    _sidecar(tmp_path, "c_ref.json", {"download_url": _INAT.format(7)})
    with pytest.raises(ValueError, match=r"a_ref\.json: recon-input sidecar is not valid JSON"):
        recon_input_photo_ids(tmp_path)


def test_an_unreadable_sidecar_raises(tmp_path):
    (tmp_path / "b_ref.json").mkdir()  # read_text raises IsADirectoryError, an OSError
    with pytest.raises(IsADirectoryError):
        recon_input_photo_ids(tmp_path)


@pytest.mark.parametrize("meta", [[_INAT.format(1)], '"' + _INAT.format(2) + '"'])
def test_a_sidecar_that_is_not_an_object_raises_naming_it(tmp_path, meta):
    _sidecar(tmp_path, "a_ref.json", meta)
    _sidecar(tmp_path, "c_ref.json", {"download_url": _INAT.format(8)})
    with pytest.raises(ValueError, match=r"a_ref\.json: recon-input sidecar is a \w+, not an obj"):
        recon_input_photo_ids(tmp_path)


def test_only_ref_sidecars_are_read_superseded_ones_included(tmp_path):
    _sidecar(tmp_path, "rose_ref.json", {"download_url": _INAT.format(1)})
    _sidecar(tmp_path, "rose_ref_old.json", {"download_url": _INAT.format(2)})
    _sidecar(tmp_path, "rose_ref_clean.json", {"download_url": _INAT.format(3)})
    _sidecar(tmp_path, "manifest.json", {"download_url": _INAT.format(4)})
    _sidecar(tmp_path, "rose_ref.txt", {"download_url": _INAT.format(5)})
    assert recon_input_photo_ids(tmp_path) == {"inat:1", "inat:2", "inat:3"}


def test_a_directory_with_no_sidecars_is_the_empty_set(tmp_path):
    assert recon_input_photo_ids(tmp_path) == set()
    # positive control: one sidecar added to the same directory is read
    _sidecar(tmp_path, "x_ref.json", {"url": _INAT.format(9)})
    assert recon_input_photo_ids(str(tmp_path)) == {"inat:9"}
