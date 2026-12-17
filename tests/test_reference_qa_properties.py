"""Hypothesis properties of `app.reference_qa`: the invariants its docstrings state.

* `photo_identity` is total (None for anything it does not recognise, never a raise), names
  an iNaturalist photo by its id in every rendition, a Commons file by its decoded name in
  both the original and thumbnail forms, and ignores a query string or fragment.
* `assess_independence` abstains on an empty input set, fails a photo only for an identity
  that IS in the input set, and never fails a Commons photo on its pageid.
* `recon_input_photo_ids` returns exactly the identities its sidecars name.
* `species_matches` ranks a panel once whatever it repeats, and `ok` means the claim won by
  at least `min_margin`.
* `qa_reference_image` fails exactly when some signal failed, and its reasons are the
  reasons of each signal judged on its own, in order.
* `_sniff_media_type` is decided by the magic bytes alone.

Nothing here calls a model: BioCLIP's `zero_shot` is replaced by a deterministic softmax.
Every test is derandomized and keeps no example database, so a run is the same run every time.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import mock
from urllib.parse import quote

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.reference_qa import (
    _sniff_media_type,
    assess_independence,
    photo_identity,
    qa_reference_image,
    recon_input_photo_ids,
    species_matches,
)

_SETTINGS = settings(derandomize=True, database=None, max_examples=200, deadline=None)

_INAT_HOSTS = [
    "https://inaturalist-open-data.s3.amazonaws.com",
    "https://static.inaturalist.org",
    "http://static.inaturalist.org",
]
_SIZES = ["original", "large", "medium", "small", "square", "thumb"]
_EXTS = ["jpg", "jpeg", "JPG", "png"]
_COMMONS = "https://upload.wikimedia.org/wikipedia/commons"

photo_ids = st.integers(min_value=1, max_value=10**12)
# Unicode text a URL can carry: no lone surrogates, which no URL can encode.
url_text = st.text(st.characters(blacklist_categories=("Cs",)), max_size=40)
hexdigit = st.sampled_from("0123456789abcdef")
commons_names = url_text.filter(lambda s: s.strip() != "")
anything = st.one_of(
    st.none(),
    url_text,
    st.integers(),
    st.floats(allow_nan=True),
    st.binary(max_size=20),
    st.lists(st.integers(), max_size=3),
    st.dictionaries(st.text(max_size=3), st.integers(), max_size=2),
)


def _inat_url(draw_host, pid, size, ext):
    return f"{draw_host}/photos/{pid}/{size}.{ext}"


def _commons_url(name, h1, h2, width, thumb):
    q = quote(name, safe="")
    if thumb:
        return f"{_COMMONS}/thumb/{h1}/{h1}{h2}/{q}/{width}px-{q}"
    return f"{_COMMONS}/{h1}/{h1}{h2}/{q}"


inat_urls = st.builds(
    _inat_url,
    st.sampled_from(_INAT_HOSTS),
    photo_ids,
    st.sampled_from(_SIZES),
    st.sampled_from(_EXTS),
)
commons_urls = st.builds(
    _commons_url,
    commons_names,
    hexdigit,
    hexdigit,
    st.integers(min_value=1, max_value=4000),
    st.booleans(),
)


# --- photo_identity --------------------------------------------------------------------------


@_SETTINGS
@given(anything)
def test_photo_identity_is_total_and_namespaced(value):
    ident = photo_identity(value)
    assert ident is None or ident.startswith(("inat:", "wikimedia:"))


@_SETTINGS
@given(st.sampled_from(_INAT_HOSTS), photo_ids, st.sampled_from(_SIZES), st.sampled_from(_EXTS))
def test_every_inat_rendition_of_a_photo_is_that_photo(host, pid, size, ext):
    assert photo_identity(_inat_url(host, pid, size, ext)) == f"inat:{pid}"
    assert photo_identity(f"https://www.inaturalist.org/photos/{pid}") == f"inat:{pid}"


@_SETTINGS
@given(commons_names, hexdigit, hexdigit, st.integers(min_value=1, max_value=4000))
def test_a_commons_file_and_its_thumbnail_are_the_decoded_file_name(name, h1, h2, width):
    original = _commons_url(name, h1, h2, width, thumb=False)
    thumb = _commons_url(name, h1, h2, width, thumb=True)
    assert photo_identity(original) == photo_identity(thumb) == f"wikimedia:{name}"


@_SETTINGS
@given(st.one_of(inat_urls, commons_urls, url_text), url_text, st.sampled_from("?#"))
def test_a_query_or_fragment_never_changes_the_identity(url, tail, sep):
    base = url.split("?", 1)[0].split("#", 1)[0]
    assert photo_identity(f"{base}{sep}{tail}") == photo_identity(base)


@_SETTINGS
@given(inat_urls, commons_urls)
def test_an_inat_photo_and_a_commons_file_never_share_an_identity(inat, commons):
    assert photo_identity(inat) != photo_identity(commons)


# --- assess_independence ---------------------------------------------------------------------


@_SETTINGS
@given(anything, st.one_of(st.none(), url_text, inat_urls, commons_urls))
def test_with_no_inputs_it_always_abstains(photo_id, url):
    for inputs in (None, set()):
        assert assess_independence(photo_id=photo_id, url=url, input_photo_ids=inputs) == {
            "ok": True,
            "identity": None,
            "abstained": True,
        }


@_SETTINGS
@given(
    st.one_of(st.none(), photo_ids, url_text),
    st.one_of(st.none(), url_text, inat_urls, commons_urls),
    st.sets(st.one_of(photo_ids.map("inat:{}".format), url_text), min_size=1, max_size=5),
)
def test_a_photo_fails_only_on_an_identity_in_the_input_set(photo_id, url, inputs):
    r = assess_independence(photo_id=photo_id, url=url, input_photo_ids=inputs)
    assert r["abstained"] is False
    assert r["ok"] is (r["identity"] is None)
    if not r["ok"]:
        assert r["identity"] in inputs
        assert r["identity"] in {photo_identity(url), f"inat:{str(photo_id).strip()}"}


@_SETTINGS
@given(inat_urls)
def test_an_input_photo_always_fails_against_itself(url):
    ident = photo_identity(url)
    r = assess_independence(url=url, input_photo_ids={ident})
    assert r == {"ok": False, "identity": ident, "abstained": False}


@_SETTINGS
@given(photo_ids, commons_urls)
def test_a_commons_photo_never_fails_on_its_pageid(pageid, url):
    """Only its file name can match: the pageid lives in a different number space."""
    r = assess_independence(photo_id=pageid, url=url, input_photo_ids={f"inat:{pageid}"})
    assert r["ok"] is True
    # positive control: its own file name in the set does fail it
    own = photo_identity(url)
    assert assess_independence(photo_id=pageid, url=url, input_photo_ids={own})["ok"] is False


# --- recon_input_photo_ids -------------------------------------------------------------------


@_SETTINGS
@given(st.lists(st.one_of(inat_urls, commons_urls, url_text), max_size=6))
def test_the_input_set_is_exactly_the_identities_the_sidecars_name(urls):
    with tempfile.TemporaryDirectory() as d:
        for i, url in enumerate(urls):
            (Path(d) / f"t{i}_ref.json").write_text(json.dumps({"download_url": url}))
        expected = {photo_identity(u) for u in urls} - {None}
        assert recon_input_photo_ids(d) == expected


# --- species_matches -------------------------------------------------------------------------

_TAXA = ["Solanum lycopersicum", "Zea mays", "Rosa", "Boletus edulis", "Pinus sylvestris"]


def _zero_shot(scores):
    def fake(bundle, png, labels):
        taxa = [lab.removeprefix("a photo of ").removesuffix(".") for lab in labels]
        z = np.array([scores[t] for t in taxa])
        e = np.exp(z - z.max())
        return {lab: float(p) for lab, p in zip(labels, e / e.sum())}

    return fake


@_SETTINGS
@given(
    st.permutations(_TAXA),
    st.lists(st.sampled_from(_TAXA), unique=True, min_size=1),
    st.sampled_from(_TAXA),
    st.floats(min_value=0.0, max_value=1.0),
    st.data(),
)
def test_a_repeated_panel_entry_never_changes_the_verdict(order, panel, claim, min_margin, data):
    """`extra` repeats panel members and the claim; the claim may be missing from `panel`
    itself (it is then added) and arrive only as a repeat."""
    extra = data.draw(st.lists(st.sampled_from([*panel, claim]), max_size=6))
    # distinct scores, so the ranking has no ties to break by panel order
    scores = {t: float(i) for i, t in enumerate(order)}
    with mock.patch("app.species_id.zero_shot", _zero_shot(scores)):
        once = species_matches(
            None, b"png", claimed_taxon=claim, panel=panel, min_margin=min_margin
        )
        repeated = species_matches(
            None, b"png", claimed_taxon=claim, panel=panel + extra, min_margin=min_margin
        )
    # the claim may sit at a different panel position, so the softmax sums in another order
    assert (repeated["ok"], repeated["top"]) == (once["ok"], once["top"])
    assert repeated["prob"] == pytest.approx(once["prob"], rel=1e-12)
    assert repeated["margin"] == pytest.approx(once["margin"], rel=1e-12)
    assert once["ok"] is (once["top"] == claim and once["margin"] >= min_margin)
    assert once["margin"] > 0


# --- qa_reference_image ----------------------------------------------------------------------

verdicts = st.one_of(st.none(), st.booleans())
organs = st.one_of(
    st.none(),
    st.fixed_dictionaries(
        {
            "fruit_only": verdicts,
            "category": st.sampled_from(
                ["fragment", "isolated-organ", "partial-organism", "complete"]
            ),
        }
    ),
)
compositions = st.one_of(st.none(), st.just({}), st.builds(lambda v: {"isolated": v}, verdicts))


def _ok_signal(extra):
    return st.one_of(
        st.none(),
        st.just({}),
        st.builds(lambda v, e: {"ok": v, **e}, verdicts, extra),
    )


species = _ok_signal(st.fixed_dictionaries({"top": st.sampled_from(_TAXA)}))
subjects = _ok_signal(
    st.fixed_dictionaries(
        {"subject": url_text, "verdict": st.sampled_from(["match", "wrong_form"])}
    )
)
independences = _ok_signal(st.fixed_dictionaries({"identity": st.none() | url_text}))


@_SETTINGS
@given(organs, compositions, species, subjects, independences)
def test_the_verdict_is_the_conjunction_of_each_signal_alone(org, comp, spec, subj, ind):
    signals = {
        "organ": org,
        "composition": comp,
        "species": spec,
        "subject": subj,
        "independence": ind,
    }
    out = qa_reference_image(**signals)
    alone = [qa_reference_image(**{k: v}) for k, v in signals.items()]
    assert out["reasons"] == [r for a in alone for r in a["reasons"]]
    assert out["passed"] is (not out["reasons"])
    assert out["passed"] is all(a["passed"] for a in alone)


@_SETTINGS
@given(compositions, species, subjects, independences)
def test_a_signal_without_an_explicit_pass_fails(comp, spec, subj, ind):
    """#147: a result that was run but carries no verdict never passes a photo."""
    if comp is not None:
        assert qa_reference_image(composition=comp)["passed"] is (comp.get("isolated") is False)
    for name, sig in (("species", spec), ("subject", subj), ("independence", ind)):
        if sig is not None:
            assert qa_reference_image(**{name: sig})["passed"] is (sig.get("ok") is True)


# --- _sniff_media_type -----------------------------------------------------------------------

_MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
]


@_SETTINGS
@given(st.sampled_from(_MAGIC), st.binary(max_size=64))
def test_the_media_type_is_decided_by_the_magic_bytes(magic, rest):
    prefix, media = magic
    assert _sniff_media_type(prefix + rest) == media


@_SETTINGS
@given(st.binary(min_size=4, max_size=4), st.binary(max_size=64))
def test_a_riff_webp_container_is_webp(size, rest):
    assert _sniff_media_type(b"RIFF" + size + b"WEBP" + rest) == "image/webp"


@_SETTINGS
@given(st.binary(max_size=64))
def test_any_bytes_get_a_media_type_the_api_accepts(data):
    assert _sniff_media_type(data) in {"image/png", "image/jpeg", "image/webp", "image/gif"}
