"""Hypothesis properties for app/traits.py's main invariants.

parse_traits: what comes back is at most one row per rubric trait, in the order the model first
named each one, carrying the first row's verdict and the rubric's class; it is a ValueError
exactly when some row the rubric cares about is malformed.

judgeable_reason: always None or one of the module's own reasons; ignores case and padding;
and adding an off-taxon token that is not the rubric's own taxon never makes a trait judgeable
(the property the first-token exemption broke).

build_trait_messages: one user turn, one rubric line per trait, the sheet carried unchanged.

Derandomized, bounded and database-free, like tests/test_property_fuzz.py. No network.
"""

from __future__ import annotations

import string
from types import SimpleNamespace as NS

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import traits

PROPS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

_RUBRIC = [
    {"key": "spadix", "trait_class": "presence", "expected": "present"},
    {"key": "leaf_shape", "trait_class": "organ_shape", "expected": "ovate"},
    {"key": "spathe_color", "trait_class": "color", "expected": "maroon"},
]
_CLS = {t["key"]: t["trait_class"] for t in _RUBRIC}
_VERDICTS = sorted(traits.VERDICTS)
_REASONS = {"no concrete value"} | {reason for _, reason in traits._REJECT_PATTERNS}
_OFF_TAXON = ["commelina", "poaceae", "cannabis", "flake", "circularity", "lithic", "arabidopsis"]


def _reply(rows):
    return NS(content=[NS(type="tool_use", name="record_traits", input={"traits": rows})])


# ---- parse_traits ---------------------------------------------------------------------------

_good_row = st.fixed_dictionaries(
    {
        "trait_key": st.sampled_from([*_CLS, "stem", "Spadix", ""]),
        "verdict": st.sampled_from(_VERDICTS),
    },
    optional={"rationale": st.one_of(st.none(), st.text(max_size=20))},
)


@PROPS
@given(st.lists(_good_row, max_size=12))
def test_parse_traits_returns_each_rubric_trait_at_most_once_with_its_first_row(rows):
    out = traits.parse_traits(_reply(rows), _RUBRIC)

    first: dict[str, dict] = {}
    for r in rows:
        if r["trait_key"] in _CLS:
            first.setdefault(r["trait_key"], r)
    assert [o["trait_key"] for o in out] == list(first)  # unique, first-named order
    assert len(out) <= len(_RUBRIC)
    for o in out:
        r = first[o["trait_key"]]
        assert o == {
            "trait_key": r["trait_key"],
            "trait_class": _CLS[r["trait_key"]],
            "verdict": r["verdict"],
            "rationale": r.get("rationale") or "",
        }


_any_value = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.text(max_size=8),
    st.lists(st.integers(), max_size=2),
)
_messy_row = st.one_of(
    _good_row,
    st.fixed_dictionaries(
        {
            "trait_key": st.one_of(st.sampled_from([*_CLS, "stem"]), _any_value),
            "verdict": st.one_of(st.sampled_from(_VERDICTS), _any_value),
            "rationale": _any_value,
        }
    ),
    _any_value,  # not an object at all
)


def _is_bad(r) -> bool:
    if not isinstance(r, dict):
        return True
    key = r.get("trait_key")
    if not isinstance(key, str) or key not in _CLS:
        return False  # ignored before anything else is read
    verdict, rationale = r.get("verdict"), r.get("rationale")
    if not isinstance(verdict, str) or verdict not in traits.VERDICTS:
        return True
    return rationale is not None and not isinstance(rationale, str)


@PROPS
@given(st.lists(_messy_row, max_size=8))
def test_parse_traits_is_a_value_error_exactly_when_a_row_it_reads_is_malformed(rows):
    if any(_is_bad(r) for r in rows):
        with pytest.raises(ValueError):
            traits.parse_traits(_reply(rows), _RUBRIC)
    else:
        out = traits.parse_traits(_reply(rows), _RUBRIC)
        assert len({o["trait_key"] for o in out}) == len(out)
        assert all(o["verdict"] in traits.VERDICTS for o in out)


# ---- judgeable_reason -----------------------------------------------------------------------

_field = st.one_of(st.none(), st.text(max_size=40))


@PROPS
@given(key=st.text(max_size=30), expected=_field, taxon=_field)
def test_judgeable_reason_is_none_or_a_known_reason_and_matches_is_visually_judgeable(
    key, expected, taxon
):
    trait = {"key": key, "expected": expected, "taxon": taxon}
    reason = traits.judgeable_reason(trait)
    assert reason is None or reason in _REASONS
    assert traits.is_visually_judgeable(trait) is (reason is None)


_ascii = st.text(alphabet=string.ascii_letters + string.digits + " _-/%.,", max_size=40)


@PROPS
@given(key=_ascii, expected=_ascii, taxon=_ascii, pad=st.sampled_from(["", " ", "  \t"]))
def test_judgeable_reason_ignores_case_and_padding(key, expected, taxon, pad):
    base = traits.judgeable_reason({"key": key, "expected": expected, "taxon": taxon})
    for k, e, t in (
        (key.upper(), expected.upper(), taxon.upper()),
        (key.lower(), expected.lower(), taxon.lower()),
        (key, pad + expected + pad, taxon),
    ):
        assert traits.judgeable_reason({"key": k, "expected": e, "taxon": t}) == base


@PROPS
@given(
    key=st.text(max_size=30),
    expected=st.text(max_size=40),
    taxon=st.text(max_size=40),
    own=st.one_of(st.none(), st.sampled_from(_OFF_TAXON)),
    tok=st.sampled_from(_OFF_TAXON),
    where=st.sampled_from(["key", "expected"]),
)
def test_an_off_taxon_token_not_in_the_rubrics_taxon_is_never_judgeable(
    key, expected, taxon, own, tok, where
):
    trait = {"key": key, "expected": expected, "taxon": taxon}
    if own is not None:
        # the rubric's own taxon token, named before the foreign one, must not exempt it
        trait["taxon"] = f"{own} {taxon}"
        trait[where] = f"{own} {trait[where]}"
    if tok in trait["taxon"].lower():
        return  # that token is this rubric's own taxon: exempt by design
    trait[where] = f"{trait[where]} {tok}"
    assert traits.judgeable_reason(trait) is not None


@PROPS
@given(st.sampled_from(sorted(traits._REJECT_EMPTY)), st.sampled_from(["", " ", "\n"]))
def test_a_placeholder_expected_value_is_never_judgeable(placeholder, pad):
    for variant in (placeholder, placeholder.upper(), pad + placeholder + pad):
        trait = {"key": "leaf_shape", "expected": variant, "taxon": "Zea mays"}
        assert traits.judgeable_reason(trait) == "no concrete value"


# ---- build_trait_messages -------------------------------------------------------------------

_line_text = st.text(alphabet=st.characters(blacklist_characters="\n\r"), max_size=20)
_trait = st.fixed_dictionaries(
    {
        "key": _line_text,
        "trait_class": st.sampled_from(sorted(traits.SCORED_CLASSES)),
        "expected": _line_text,
    }
)


@PROPS
@given(st.lists(_trait, max_size=6), _line_text, st.text(max_size=20))
def test_build_trait_messages_lists_each_trait_once_and_carries_the_sheet(rubric, species, sheet):
    out = traits.build_trait_messages(species, "a task", sheet, rubric)
    assert [m["role"] for m in out] == ["user"]
    text_block, image_block = out[0]["content"]
    assert image_block == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": sheet},
    }
    listed = text_block["text"].split("Traits:\n", 1)[1]
    expected = [f"- {t['key']} ({t['trait_class']}): expected {t['expected']}" for t in rubric]
    assert listed == "\n".join(expected)
