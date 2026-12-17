"""Property and table tests for `app.sourcing`'s invariants.

Each property is one the module documents: a label is one of a closed set, a classifier is
total, NC/ND never pass `public_safe`, a registry prefix always reads as a reference scan, and
`untextured_flag` never raises on any stored text. Label generators build names and licence
strings from word pools so the expected answer is computed from the words, not from the code
under test. Derandomized and bounded, so a run is the same run every time.
"""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.sourcing import (
    SCAN_DATASETS,
    SCAN_SOURCES,
    VOLUMETRIC_DATASETS,
    UnreadableOutputMeta,
    classify_license,
    is_reference_scan,
    is_untextured_output,
    is_z_up_scan,
    label_depiction,
    public_safe,
    source_class,
    untextured_flag,
)

PROPS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

ASCII = st.text(alphabet=st.characters(min_codepoint=0x20, max_codepoint=0x7E), max_size=40)
ANY_LABEL = st.one_of(st.none(), st.text(max_size=40))
SEPS = st.sampled_from([" ", "-", "_", ".", "/", " - ", ", "])

# --- licences -----------------------------------------------------------------------------------

CC_MARK = ["CC0", "CC-BY", "CC BY", "Creative Commons", "creativecommons", "Public Domain"]
SAFE_PART = ["Attribution", "ShareAlike", "SA", "BY", "4.0", "3.0", "International", "Unported"]
BAD_PART = [
    "NC",
    "ND",
    "nc4.0",
    "ND3",
    "NonCommercial",
    "NoDerivatives",
    "NoDerivs",
    "non-commercial",
    "Non Commercial",
    "no derivatives",
]


@st.composite
def licence(draw, *, bad: bool):
    sep = draw(SEPS)
    parts = [draw(st.sampled_from(CC_MARK))]
    parts += draw(st.lists(st.sampled_from(SAFE_PART), max_size=4))
    if bad:
        parts.insert(draw(st.integers(1, len(parts))), draw(st.sampled_from(BAD_PART)))
    if draw(st.booleans()):
        parts = [p.upper() if draw(st.booleans()) else p.lower() for p in parts]
    return sep.join(parts)


@PROPS
@given(ANY_LABEL)
def test_classify_license_is_total_and_public_safe_implies_host(raw):
    assert classify_license(raw) in ("host", "exclude")
    assert public_safe(raw) in (True, False)
    assert not public_safe(raw) or classify_license(raw) == "host"


@PROPS
@given(ASCII, st.sampled_from(["", " ", "\t", "\n  "]))
def test_licence_answers_ignore_ascii_case_and_surrounding_whitespace(raw, pad):
    for variant in (raw.upper(), raw.lower(), pad + raw + pad):
        assert classify_license(variant) == classify_license(raw)
        assert public_safe(variant) == public_safe(raw)


@PROPS
@given(licence(bad=True))
def test_a_label_naming_noncommercial_or_noderivatives_is_never_public_safe(lic):
    assert classify_license(lic) == "host"
    assert public_safe(lic) is False


@PROPS
@given(licence(bad=False))
def test_a_cc_label_without_nc_or_nd_is_public_safe(lic):
    assert classify_license(lic) == "host"
    assert public_safe(lic) is True


@pytest.mark.parametrize("blank", [None, "", " ", "\t\n"])
def test_a_blank_licence_is_excluded_and_not_public_safe(blank):
    assert classify_license(blank) == "exclude"
    assert public_safe(blank) is False


# --- depiction ----------------------------------------------------------------------------------

PLANT = ["plant", "plants", "vine", "bush", "seedling", "sapling", "potted"]
LEAF = ["leaf", "foliage"]
FRUIT = ["tomato", "tomatoes", "fruit", "cherry", "produce"]
CANNED = ["can", "cans", "canned", "canning"]
NEUTRAL = ["red", "ripe", "scan", "american", "mexican", "pecan", "model", "fresh", "lowpoly"]
DEPICTIONS = ("whole_plant", "leaf", "fruit", "other")


@st.composite
def name(draw):
    words = draw(
        st.lists(st.sampled_from(PLANT + LEAF + FRUIT + CANNED + NEUTRAL + ["soup"]), max_size=5)
    )
    style = draw(st.sampled_from(["sep", "camel", "upper"]))
    if style == "camel":
        text = "".join(w.capitalize() for w in words)
    else:
        text = draw(SEPS).join(words)
        if style == "upper":
            text = text.upper()
    return words, text


def _expected(words: list[str]) -> str:
    w = set(words)
    if w & set(PLANT):
        return "whole_plant"
    if w & set(LEAF):
        return "leaf"
    if w & set(FRUIT) and not w & set(CANNED) and "soup" not in w:
        return "fruit"
    return "other"


@PROPS
@given(st.one_of(st.none(), st.text(max_size=60)))
def test_label_depiction_is_total_over_a_closed_set(text):
    assert label_depiction(text) in DEPICTIONS


@PROPS
@given(name())
def test_label_depiction_follows_the_words_of_a_name(case):
    words, text = case
    assert label_depiction(text) == _expected(words), text


# --- source strings -----------------------------------------------------------------------------

REFERENCE = [
    "rose-x",
    "ct:rose-x",
    "romi-arabidopsis",
    "mri:ipk-barley-mri",
    "crops3d",
    "plant3d",
    "icrisat-legume",
]


@pytest.mark.parametrize("fn", [is_reference_scan, is_z_up_scan])
@pytest.mark.parametrize(
    ("source", "want"),
    [
        (None, False),
        ("", False),
        ("rose-x", True),
        ("ROSE-X", True),
        ("ct:rose-x", True),
        ("CT:Rose-X/plant_03", True),
        ("plant3d", True),
        ("plant3d:session-2", True),
        ("mri:ipk-barley-mri", True),
        ("icrisat-legume", True),
        ("tomatowur", False),  # a scan, but not a reference anchor nor a verified +Z-up source
        ("bio3d-arena", False),
        ("api:tripo", False),
        ("x-rose-x", False),  # matched as a prefix, never as a substring
        ("ct:other", False),
        ("mri:ipk", False),
    ],
)
def test_reference_and_z_up_predicates(fn, source, want):
    assert fn(source) is want


@PROPS
@given(st.sampled_from(REFERENCE), st.text(max_size=20), st.booleans())
def test_a_registry_slug_with_any_suffix_reads_as_a_reference_scan(slug, suffix, upper):
    s = (slug.upper() if upper else slug) + suffix
    assert is_reference_scan(s) is True
    assert is_z_up_scan(s) is True


@pytest.mark.parametrize("slug", REFERENCE)
def test_every_reference_slug_is_a_measured_source_class(slug):
    assert source_class(slug) in ("scan", "volumetric")


@PROPS
@given(st.one_of(st.none(), st.text(max_size=40)))
def test_source_class_is_total_over_a_closed_set(source):
    assert source_class(source) in ("ai", "procedural", "volumetric", "scan", "found")


@PROPS
@given(st.sampled_from(["api:", "recon:", "frontier:"]), st.text(max_size=20))
def test_ai_prefixes_are_ai(prefix, rest):
    assert source_class(prefix + rest) == "ai"


@PROPS
@given(st.text(max_size=20))
def test_procedural_and_volumetric_prefixes(rest):
    assert source_class("procedural:" + rest) == "procedural"
    assert source_class("ct:" + rest) == "volumetric"
    assert source_class("mri:" + rest) == "volumetric"


@pytest.mark.parametrize(
    ("source", "want"),
    [
        (None, "found"),
        ("", "found"),
        ("bio3d-arena", "ai"),
        ("infinigen", "procedural"),
        ("tomatowur", "scan"),
        ("objaverse", "found"),
        ("sketchfab", "found"),
        ("plant3d-v2", "found"),  # the scan class is the exact registry slug
    ],
)
def test_source_class_table(source, want):
    assert source_class(source) == want


def test_registries_are_hostable_and_classified():
    assert SCAN_SOURCES == frozenset(SCAN_DATASETS)
    for slug, meta in {**SCAN_DATASETS, **VOLUMETRIC_DATASETS}.items():
        assert {"name", "license", "attribution", "url"} <= set(meta), slug
        assert classify_license(meta["license"]) == "host", slug
    for slug, meta in VOLUMETRIC_DATASETS.items():
        assert source_class(f"{meta['modality'].lower()}:{slug}") == "volumetric", slug
    # crops3d is held at NC-ND until the pre-public re-vet; the rest are public-safe.
    unsafe = {s for s, m in SCAN_DATASETS.items() if not public_safe(m["license"])}
    assert unsafe == {"crops3d"}


# --- untextured flag ----------------------------------------------------------------------------

JSON_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=8),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner),
    max_leaves=8,
)


@PROPS
@given(st.one_of(st.none(), st.text(max_size=40), JSON_VALUES.map(json.dumps)))
def test_untextured_flag_never_raises_and_agrees_with_the_single_row_read(raw):
    out = NS(id=5, meta_json=raw)
    flag = untextured_flag(out)
    assert flag in (True, False, None)
    if flag is None:
        with pytest.raises(UnreadableOutputMeta, match=r"^output 5: meta_json "):
            is_untextured_output(out)
    else:
        assert is_untextured_output(out) is flag


@PROPS
@given(st.dictionaries(st.text(max_size=8), JSON_VALUES, max_size=3), JSON_VALUES)
def test_a_meta_object_reads_its_untextured_key_as_truthiness(meta, value):
    meta = {**meta, "untextured": value}
    assert untextured_flag(NS(id=6, meta_json=json.dumps(meta))) is bool(value)
    meta.pop("untextured")
    assert untextured_flag(NS(id=6, meta_json=json.dumps(meta))) is False


def test_an_output_without_meta_or_id_reads_as_not_flagged_or_names_none():
    assert is_untextured_output(NS()) is False  # no meta_json attribute at all
    with pytest.raises(UnreadableOutputMeta, match=r"^output None: meta_json is not valid JSON"):
        is_untextured_output(NS(meta_json="{"))
