"""Edge-input regressions and property tests for app/reference_provenance.py.

Every test here runs against a temp ASSET_DIR and the suite's throwaway DB; nothing reads the
gitignored `data/` tree, so all of it gates CI.
"""

from __future__ import annotations

import json
import os
import uuid

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import config
from app import reference_provenance as rp
from app.database import SessionLocal, init_db
from app.licensing import REDISTRIBUTABLE_LICENSES
from app.models import Generator, ModelOutput, Task
from tests.factories import a_category_id

_FUZZ = settings(
    max_examples=200,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def setup_module(_m):
    init_db()


def _record(file_field="photo_ref.jpg", **overrides):
    rec = {
        "subject": "Rosa (whole shrub)",
        "file": file_field,
        "source": "Wikimedia",
        "source_url": "http://example.org/x",
        "download_url": "http://example.org/x.jpg",
        "license": "CC-BY-4.0",
        "author": "A. Author",
        "attribution": "t by A. Author, CC-BY-4.0",
        "title": "t",
        "note": "n",
    }
    rec.update(overrides)
    return rec


@pytest.fixture
def ref_dir(tmp_path, monkeypatch):
    d = tmp_path / "reference"
    d.mkdir()
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    return d


def _write(d, name, payload):
    (d / name).write_text(payload if isinstance(payload, str) else json.dumps(payload))


# --- cleared_reference_images: content of the attribution fields ---------------------------


@pytest.mark.parametrize("field", ["author", "attribution", "title", "subject"])
@pytest.mark.parametrize("bad", [None, False, [], {}, ["A. Author"]])
def test_a_null_or_non_text_attribution_field_does_not_clear(ref_dir, field, bad):
    """`str(None)` is "None", which is not blank, so `"author": null` read as an author and
    the photo cleared with no attribution to ship. A CC-BY photo with no author cannot be
    redistributed under its own terms."""
    _write(ref_dir, "photo_ref.json", _record(**{field: bad}))
    assert rp.cleared_reference_images() == set()


def test_attribution_fields_that_are_real_text_still_clear(ref_dir):
    """Positive control: the same record with every field as text clears its photo, unicode
    author included."""
    _write(ref_dir, "photo_ref.json", _record(author="Zoë Ångström 李"))
    assert rp.cleared_reference_images() == {"photo_ref.jpg"}


# --- cleared_reference_images: license of the wrong JSON type -------------------------------


@pytest.mark.parametrize("bad", [["CC-BY-4.0"], {"id": "CC-BY-4.0"}, 4.0, True])
def test_a_non_string_license_is_uncleared_and_spares_the_other_records(ref_dir, bad):
    """`normalize_license` calls `.strip()`, so a list/number license raised AttributeError out
    of the whole listing. The ballot (service.reference_images_for_task) only catches
    ReferenceProvenanceError, so one hand-edited sidecar 500'd every ballot of an exempt task.
    A license that is not a string names no license: that photo is uncleared, and every other
    photo's record is still read."""
    _write(ref_dir, "bad_ref.json", _record("bad_ref.jpg", license=bad))
    _write(ref_dir, "good_ref.json", _record("good_ref.jpg"))
    assert rp.cleared_reference_images() == {"good_ref.jpg"}


# --- cleared_reference_images: a record that cannot be read ---------------------------------


def test_a_dangling_sidecar_symlink_raises_the_module_error_naming_it(ref_dir):
    """A record that cannot be read is no more "no record" than one that does not parse. It
    raised a bare FileNotFoundError, which the ballot does not catch, and the release gates
    reported an OSError instead of a provenance failure."""
    os.symlink(ref_dir / "missing-target.json", ref_dir / "gone_ref.json")
    with pytest.raises(rp.ReferenceProvenanceError, match="gone_ref.json"):
        rp.cleared_reference_images()


def test_a_directory_named_like_a_sidecar_raises_the_module_error(ref_dir):
    (ref_dir / "dir_ref.json").mkdir()
    with pytest.raises(rp.ReferenceProvenanceError, match="dir_ref.json"):
        rp.cleared_reference_images()


def test_a_record_nested_past_the_parser_limit_raises_the_module_error(ref_dir):
    """json.loads raises RecursionError, not ValueError, on deeply nested input."""
    _write(ref_dir, "deep_ref.json", "[" * 200_000 + "]" * 200_000)
    with pytest.raises(rp.ReferenceProvenanceError, match="deep_ref.json"):
        rp.cleared_reference_images()


def test_a_record_that_is_not_utf8_raises_the_module_error(ref_dir):
    (ref_dir / "latin_ref.json").write_bytes(b'{"author": "\xff"}')
    with pytest.raises(rp.ReferenceProvenanceError, match="latin_ref.json"):
        rp.cleared_reference_images()


def test_missing_reference_dir_is_an_empty_set(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    assert rp.cleared_reference_images() == set()


def test_old_records_and_blank_file_fields_clear_nothing(ref_dir):
    _write(ref_dir, "rose_ref_old.json", _record("rose_ref.jpg"))
    _write(ref_dir, "blank_ref.json", _record("   "))
    assert rp.cleared_reference_images() == set()


# --- _image_name ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, None),
        ("", None),
        (".", None),
        ("/", None),
        ("rose_ref.jpg", "rose_ref.jpg"),
        ("reference/rose_ref.jpg", "rose_ref.jpg"),
        ("/abs/reference/rose_ref.jpg", "rose_ref.jpg"),
        ("reference/ünï_ref.jpg", "ünï_ref.jpg"),
    ],
)
def test_image_name_table(raw, expected):
    assert rp._image_name(raw) == expected


# --- the redistribution gates: meta_json that is not a JSON object -------------------------


def _output(db, *, source, meta_json, asset_path=None, is_gold=False):
    g = Generator(slug=f"g-{uuid.uuid4().hex}", name="g", kind="model", paradigm="p")
    db.add(g)
    db.flush()
    t = Task(title=f"t-{uuid.uuid4().hex[:8]}", prompt="p", category_id=a_category_id(db))
    db.add(t)
    db.flush()
    o = ModelOutput(
        task_id=t.id,
        generator_id=g.id,
        asset_path=asset_path or f"{uuid.uuid4().hex}.glb",
        asset_format="glb",
        source=source,
        meta_json=meta_json,
        is_gold=is_gold,
    )
    db.add(o)
    db.flush()
    return o


_BAD_META = ["{not json", "null", "[]", '"reference/x_ref.jpg"', "7"]


@pytest.mark.parametrize("meta", _BAD_META)
def test_a_non_recon_output_with_broken_meta_does_not_break_the_gate(monkeypatch, meta):
    """The gate parsed every output's meta_json before asking whether the output is a recon at
    all, so one third-party mesh with a corrupt provenance bag aborted the redistribute export
    with a raw JSONDecodeError/AttributeError. Such an output has no input photo to check."""
    monkeypatch.setattr(rp, "cleared_reference_images", lambda: set())
    with SessionLocal() as db:
        o = _output(db, source="objaverse", meta_json=meta)
        rp.assert_recon_photos_cleared(db, {o.id})  # no raise
        db.rollback()


@pytest.mark.parametrize("source", ["api:fal:trellis", "bio3d-arena"])
@pytest.mark.parametrize("meta", _BAD_META)
def test_a_recon_with_broken_meta_raises_the_module_error_naming_it(monkeypatch, source, meta):
    """For a commercial recon (and a bio3d-arena row, which might be one) a meta bag that is not
    a JSON object means the input photo cannot be identified: refuse, naming the output."""
    monkeypatch.setattr(rp, "cleared_reference_images", lambda: {"x_ref.jpg"})
    with SessionLocal() as db:
        o = _output(db, source=source, meta_json=meta)
        with pytest.raises(rp.ReferenceProvenanceError, match=f"output {o.id}"):
            rp.assert_recon_photos_cleared(db, {o.id})
        db.rollback()


def test_a_recon_with_good_meta_still_passes_and_fails_on_clearance(monkeypatch):
    """Positive control for the two tests above."""
    monkeypatch.setattr(rp, "cleared_reference_images", lambda: {"x_ref.jpg"})
    with SessionLocal() as db:
        ok = _output(db, source="api:x", meta_json=json.dumps({"input_image": "ref/x_ref.jpg"}))
        bad = _output(db, source="api:x", meta_json=json.dumps({"input_image": "ref/y_ref.jpg"}))
        rp.assert_recon_photos_cleared(db, {ok.id, ok.id + 10_000_000})  # unknown id skipped
        with pytest.raises(rp.ReferenceProvenanceError, match="y_ref.jpg"):
            rp.assert_recon_photos_cleared(db, {ok.id, bad.id})
        db.rollback()


@pytest.mark.parametrize("meta", _BAD_META)
def test_gold_gate_on_a_non_recon_twin_with_broken_meta(monkeypatch, meta):
    monkeypatch.setattr(rp, "cleared_reference_images", lambda: set())
    with SessionLocal() as db:
        path = f"{uuid.uuid4().hex}.glb"
        _output(db, source="objaverse", meta_json=meta, asset_path=path)
        gold = _output(db, source="api:decoy", meta_json="{}", asset_path=path, is_gold=True)
        rp.assert_recon_photos_cleared_for_gold(db, {gold.id})  # no raise
        db.rollback()


@pytest.mark.parametrize("meta", _BAD_META)
def test_gold_gate_on_a_recon_twin_with_broken_meta_names_both_rows(monkeypatch, meta):
    monkeypatch.setattr(rp, "cleared_reference_images", lambda: {"x_ref.jpg"})
    with SessionLocal() as db:
        path = f"{uuid.uuid4().hex}.glb"
        twin = _output(db, source="api:fal:trellis", meta_json=meta, asset_path=path)
        gold = _output(db, source="bio3d-arena", meta_json="{}", asset_path=path, is_gold=True)
        with pytest.raises(
            rp.ReferenceProvenanceError, match=f"gold output {gold.id} \\(twin asset {twin.id}\\)"
        ):
            rp.assert_recon_photos_cleared_for_gold(db, {gold.id})
        db.rollback()


def test_gold_gate_without_a_twin_checks_the_gold_row_itself(monkeypatch):
    monkeypatch.setattr(rp, "cleared_reference_images", lambda: {"x_ref.jpg"})
    with SessionLocal() as db:
        bad = _output(
            db,
            source="api:x",
            meta_json=json.dumps({"input_image": "y_ref.jpg"}),
            is_gold=True,
        )
        none = _output(db, source="api:x", meta_json="{}", is_gold=True)
        ok = _output(
            db,
            source="api:x",
            meta_json=json.dumps({"input_image": "a/x_ref.jpg"}),
            is_gold=True,
        )
        rp.assert_recon_photos_cleared_for_gold(db, {ok.id, ok.id + 10_000_000})
        with pytest.raises(rp.ReferenceProvenanceError, match="y_ref.jpg"):
            rp.assert_recon_photos_cleared_for_gold(db, {bad.id})
        with pytest.raises(rp.ReferenceProvenanceError, match="no identifiable"):
            rp.assert_recon_photos_cleared_for_gold(db, {none.id})
        db.rollback()


# --- unsupported_life_stage_claim: whole words, not substrings ------------------------------


def test_immature_is_not_a_claim_of_maturity():
    """Substring matching read "immature" as the word "mature". The prompt below asserts no
    adult stage at all, so it must not be flagged."""
    assert (
        rp.unsupported_life_stage_claim(
            "Reconstruct a tomato plant with immature green fruit.", "Solanum lycopersicum"
        )
        is None
    )


def test_an_immature_subject_does_not_corroborate_a_mature_prompt():
    """The dangerous direction: the photo says the plant is NOT mature, and the substring
    "mature" inside "immature" was taken as the photo agreeing with a prompt that says it is."""
    assert (
        rp.unsupported_life_stage_claim(
            "Reconstruct a mature Scots pine.", "Pinus sylvestris (immature tree)"
        )
        == "mature"
    )


def test_a_genus_containing_young_is_not_a_life_stage():
    """`Youngia` is a plant genus; its name is not a claim that the plant is young."""
    assert (
        rp.unsupported_life_stage_claim("Youngia japonica whole plant", "Asteraceae herb") is None
    )


def test_whole_word_stage_claims_still_match():
    """Positive control: every vocabulary term still fires as a whole word, at either end of
    the string, beside punctuation, and in any case."""
    for terms in rp._LIFE_STAGES.values():
        for t in terms:
            assert rp.unsupported_life_stage_claim(f"{t.upper()}.", "x") == t
            assert rp.unsupported_life_stage_claim(f"a ({t}) plant", f"subject: {t}") is None


# --- properties ----------------------------------------------------------------------------

_WORDS = st.sampled_from(
    [w for ts in rp._LIFE_STAGES.values() for w in ts]
    + ["tree", "plant", "whole", "immature", "Youngia", "the", "rosette", "", " "]
)
_PHRASE = st.lists(_WORDS, max_size=6).map(" ".join)


@_FUZZ
@given(prompt=st.one_of(_PHRASE, st.text(max_size=40)), subject=st.text(max_size=40))
def test_life_stage_claim_is_a_word_of_the_prompt_or_none(prompt, subject):
    out = rp.unsupported_life_stage_claim(prompt, subject)
    assert out is None or (
        out in {t for ts in rp._LIFE_STAGES.values() for t in ts} and out in prompt.lower()
    )


@_FUZZ
@given(prompt=_PHRASE)
def test_a_prompt_never_contradicts_itself(prompt):
    """A subject line identical to the prompt corroborates every claim the prompt makes."""
    assert rp.unsupported_life_stage_claim(prompt, prompt) is None


@_FUZZ
@given(prompt=_PHRASE, subject=_PHRASE)
def test_life_stage_claim_ignores_case(prompt, subject):
    assert rp.unsupported_life_stage_claim(prompt, subject) == rp.unsupported_life_stage_claim(
        prompt.upper(), subject.swapcase()
    )


_JSON_SCALAR = st.one_of(
    st.none(), st.booleans(), st.integers(), st.floats(allow_nan=False), st.text(max_size=8)
)
_JSON = st.recursive(
    _JSON_SCALAR,
    lambda inner: st.one_of(
        st.lists(inner, max_size=3), st.dictionaries(st.text(max_size=6), inner, max_size=3)
    ),
    max_leaves=8,
)
_FIELD_VALUE = st.one_of(_JSON, st.sampled_from(sorted(REDISTRIBUTABLE_LICENSES)))


@_FUZZ
@given(
    overrides=st.dictionaries(
        st.sampled_from(sorted(rp._REQUIRED - {"file"})), _FIELD_VALUE, max_size=4
    ),
    drop=st.sets(st.sampled_from(sorted(rp._REQUIRED)), max_size=2),
)
def test_any_record_shape_is_cleared_or_not_but_never_crashes(tmp_path_factory, overrides, drop):
    """Whatever JSON object a sidecar holds, the listing returns a set (no AttributeError or
    TypeError escapes it), clears at most the one photo the record names, and clears it only
    when the record carries every required field with text attribution and an allowlisted
    license."""
    import app.config as cfg

    root = tmp_path_factory.mktemp("prop")
    d = root / "reference"
    d.mkdir()
    rec = _record("prop_ref.jpg", **overrides)
    for k in drop:
        rec.pop(k, None)
    _write(d, "prop_ref.json", rec)
    _write(d, "anchor_ref.json", _record("anchor_ref.jpg"))
    old = cfg.ASSET_DIR
    cfg.ASSET_DIR = root
    try:
        got = rp.cleared_reference_images()
    finally:
        cfg.ASSET_DIR = old
    assert got <= {"prop_ref.jpg", "anchor_ref.jpg"}
    assert "anchor_ref.jpg" in got  # one odd record never costs another photo its clearance
    if "prop_ref.jpg" in got:
        assert rp._REQUIRED <= set(rec)
        for k in ("author", "attribution", "title", "subject"):
            assert isinstance(rec[k], str) and rec[k].strip()
        assert isinstance(rec["license"], str)


@_FUZZ
@given(
    files=st.lists(
        st.text(alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=12),
        max_size=5,
    )
)
def test_clearance_is_the_set_of_named_files(tmp_path_factory, files):
    """Duplicates collapse, order is irrelevant, and the key is the stripped `file` field."""
    import app.config as cfg

    root = tmp_path_factory.mktemp("files")
    d = root / "reference"
    d.mkdir()
    for i, f in enumerate(files):
        _write(d, f"r{i}_ref.json", _record(f))
    old = cfg.ASSET_DIR
    cfg.ASSET_DIR = root
    try:
        got = rp.cleared_reference_images()
    finally:
        cfg.ASSET_DIR = old
    assert got == {f.strip() for f in files if f.strip()}


@_FUZZ
@given(
    st.lists(
        st.text(
            alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="/\x00"),
            min_size=1,
            max_size=10,
        ),
        min_size=1,
        max_size=4,
    )
)
def test_image_name_is_the_last_path_segment(parts):
    name = rp._image_name("/".join(parts))
    last = parts[-1]
    if last in (".",):
        return  # PurePosixPath drops a trailing "." segment
    assert name == last or (name is None and last == "")
