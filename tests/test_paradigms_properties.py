"""Property-based and table-driven invariants for app/paradigms.py.

classify_paradigm is the one place the source→paradigm rules live (backfill, promote and ingest
all call it), and same_paradigm is the predicate every rating pass uses to keep match pools
disconnected. These tests pin the invariants those callers depend on, not individual examples.
"""

from __future__ import annotations

import string

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import paradigms
from app.paradigms import classify_paradigm, is_valid_paradigm, same_paradigm

PROPS = settings(
    max_examples=300,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)

# Source-prefix rules in priority order. The first prefix present in a generator's sources
# decides its paradigm (for any slug that is not an ``openrouter-`` one).
RANKED_PREFIXES: list[tuple[tuple[str, ...], str]] = [
    (("procedural:",), "procedural_expert"),
    (("found:",), "retrieval"),
    (("scan:", "ct:", "mri:"), "capture_scan"),
    (("api:text:",), "text_native"),
    (("agentic:",), "agentic"),
    (("api:",), "image_recon"),
]
ALL_PREFIXES = tuple(p for group, _ in RANKED_PREFIXES for p in group)

_ascii = string.ascii_letters + string.digits + ":-_./ "
ascii_text = st.text(alphabet=_ascii, max_size=24)
any_text = st.text(max_size=24)


def _neutral(s: str) -> bool:
    return not s.lower().startswith(ALL_PREFIXES)


neutral_sources = st.sets(any_text.filter(_neutral), max_size=4)
prefixed_source = st.builds(lambda p, rest: p + rest, st.sampled_from(ALL_PREFIXES), any_text)
mixed_sources = st.sets(st.one_of(prefixed_source, any_text), max_size=5)
slugs = st.one_of(
    any_text,
    st.builds(
        lambda a, b: a + b, st.sampled_from(["openrouter-", "fal:", "replicate:", ""]), any_text
    ),
    st.builds(lambda a: a + "-text", any_text),
)
non_openrouter_slugs = slugs.filter(lambda s: not s.lower().startswith("openrouter-"))
kinds = st.sampled_from(["model", "human", "baseline", "decoy", "gold", "", "Ω"])


@PROPS
@given(slugs, kinds, mixed_sources)
def test_result_is_in_the_vocabulary_or_none(slug, kind, sources):
    p = classify_paradigm(slug, kind, sources)
    assert p is None or (is_valid_paradigm(p) and p in paradigms.PARADIGMS)


@PROPS
@given(slugs, kinds, kinds, mixed_sources)
def test_kind_never_changes_the_result(slug, k1, k2, sources):
    assert classify_paradigm(slug, k1, sources) == classify_paradigm(slug, k2, sources)


@PROPS
@given(slugs, mixed_sources)
def test_classification_is_pure(slug, sources):
    before = set(sources)
    first = classify_paradigm(slug, "model", sources)
    assert sources == before  # the caller's set is not mutated
    assert classify_paradigm(slug, "model", frozenset(sources)) == first


@PROPS
@given(st.text(alphabet=_ascii, max_size=24), st.sets(st.one_of(prefixed_source, ascii_text)))
def test_ascii_case_never_changes_the_result(slug, sources):
    # ASCII only: Unicode case mapping is not round-trippable (e.g. "ſ".upper() == "S").
    sources = {s for s in sources if s.isascii()}
    want = classify_paradigm(slug, "model", sources)
    assert classify_paradigm(slug.upper(), "model", {s.upper() for s in sources}) == want
    assert classify_paradigm(slug.lower(), "model", {s.lower() for s in sources}) == want
    # a case-variant duplicate of a source is the same source
    assert classify_paradigm(slug, "model", sources | {s.swapcase() for s in sources}) == want


@PROPS
@given(slugs, mixed_sources, neutral_sources)
def test_a_source_matching_no_rule_never_changes_the_result(slug, sources, extra):
    assert classify_paradigm(slug, "model", sources | extra) == classify_paradigm(
        slug, "model", sources
    )


@PROPS
@given(any_text, mixed_sources)
def test_openrouter_slugs_are_llm_codegen_whatever_their_sources(rest, sources):
    for prefix in ("openrouter-", "OpenRouter-"):
        assert classify_paradigm(prefix + rest, "model", sources) == "procedural_llm"


@PROPS
@given(non_openrouter_slugs, st.lists(prefixed_source, min_size=1, max_size=5), neutral_sources)
def test_the_highest_ranked_source_prefix_decides(slug, prefixed, neutral):
    sources = set(prefixed) | neutral
    want = next(
        par for group, par in RANKED_PREFIXES if any(s.lower().startswith(group) for s in sources)
    )
    assert classify_paradigm(slug, "model", sources) == want


@PROPS
@given(any_text, neutral_sources)
def test_a_text_suffixed_slug_is_text_native_without_a_rule_source(stem, sources):
    slug = stem + "-text"
    if slug.lower().startswith("openrouter-"):
        return
    assert classify_paradigm(slug, "model", sources) == "text_native"


@PROPS
@given(st.one_of(st.sampled_from(paradigms.PARADIGMS + ("",)), any_text))
def test_same_paradigm_is_reflexive(a):
    assert same_paradigm(a, a) is True


@PROPS
@given(
    st.one_of(st.sampled_from(paradigms.PARADIGMS + ("",)), any_text),
    st.one_of(st.sampled_from(paradigms.PARADIGMS + ("",)), any_text),
)
def test_same_paradigm_is_symmetric_equality(a, b):
    assert same_paradigm(a, b) is same_paradigm(b, a) is (a == b)


@PROPS
@given(any_text)
def test_is_valid_paradigm_is_vocabulary_membership(p):
    assert is_valid_paradigm(p) is (p in paradigms.PARADIGMS)


# --- table-driven: the vocabulary and its label maps --------------------------------------


def test_vocabulary_is_unique_and_partitioned():
    assert len(set(paradigms.PARADIGMS)) == len(paradigms.PARADIGMS)
    assert set(paradigms.BACKFILL_PARADIGMS).isdisjoint(paradigms._RESERVED)
    assert paradigms.PARADIGMS == paradigms.BACKFILL_PARADIGMS + paradigms._RESERVED
    assert all(p and p == p.strip() and p.isidentifier() for p in paradigms.PARADIGMS)
    for p in paradigms.PARADIGMS:
        assert is_valid_paradigm(p)
    for not_p in ("", " image_recon", "IMAGE_RECON", "image-recon", "unclassified"):
        assert not is_valid_paradigm(not_p)


def test_every_label_map_covers_exactly_the_vocabulary():
    for table in (paradigms.DISPLAY_NAMES, paradigms.SHORT_NAMES, paradigms.WHAT_THIS_MEASURES):
        assert set(table) == set(paradigms.PARADIGMS)
        assert all(v and v == v.strip() for v in table.values())


def test_labels_are_distinct_so_no_two_boards_share_a_name():
    for table in (paradigms.DISPLAY_NAMES, paradigms.SHORT_NAMES):
        assert len(set(table.values())) == len(table)


def test_every_paradigm_the_classifier_can_return_is_reachable():
    """Each value classify_paradigm returns has a concrete witness, so a rule that is shadowed
    by an earlier one (dead code) shows up here as a wrong paradigm."""
    cases = [
        ("openrouter-a", set(), "procedural_llm"),
        ("g", {"procedural:helios"}, "procedural_expert"),
        ("g", {"found:sketchfab"}, "retrieval"),
        ("g", {"scan:crops3d"}, "capture_scan"),
        ("g", {"ct:rose-x"}, "capture_scan"),
        ("g", {"mri:ipk"}, "capture_scan"),
        ("g", {"api:text:fal:x"}, "text_native"),
        ("g", {"agentic:openai/gpt"}, "agentic"),
        ("g", {"api:fal:trellis"}, "image_recon"),
        ("fal:rodin-text", set(), "text_native"),
        ("lpy-maize", set(), "procedural_expert"),
        ("l-py", set(), "procedural_expert"),
        ("lsystem", set(), "procedural_expert"),
        ("infinigen", set(), "procedural_expert"),
        ("procedural-x", set(), "procedural_expert"),
        ("helios", set(), "procedural_expert"),
        ("sketchfab-rose", set(), "retrieval"),
        ("objaverse", set(), "retrieval"),
        ("hunyuan3d", set(), "image_recon"),
        ("tripo", set(), "image_recon"),
        ("triposr", set(), "image_recon"),
        ("partcrafter", set(), "image_recon"),
        ("meshy", set(), "image_recon"),
        ("trellis", set(), "image_recon"),
        ("hyper3d", set(), "image_recon"),
        ("recon:trellis-mv", set(), "image_recon"),
        ("instantmesh", set(), "image_recon"),
        ("icrisat-legume", set(), "capture_scan"),
        ("romi", set(), "capture_scan"),
        ("scan:plant3d", set(), "capture_scan"),
        ("mystery", {"weird:unmapped", "bio3d-arena"}, None),
        ("", set(), None),
        ("", {""}, None),
    ]
    for slug, sources, want in cases:
        assert classify_paradigm(slug, "model", sources) == want, (slug, sources)
