"""Property tests for app/scope.py's invariants (derandomized, as tests/test_property_fuzz.py).

required_parts: at most one part, always from SCOPE_PARTS; the architecture classes need the
whole plant, inflorescence needs flowers, presence needs nothing, whatever the other fields say;
an organ keyword is matched case-insensitively.
is_assessable: no scope is assessable, a non-plant is not; more visible parts never take a trait
away; order and duplicates in visible_parts do not matter; a whole plant implies foliage and a
stem, nothing else.
parse_scope: a well-typed reply parses to sorted, unique, known parts and keeps is_plant; its own
output parses to itself; a present non-boolean is_plant is a ValueError.
build_scope_messages / classify_scope: the species, prompt and image reach the request verbatim,
and the request's parse is what classify_scope returns."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import scope
from app.judge import JUDGE_MODEL
from app.scope import SCOPE_PARTS, is_assessable, parse_scope, required_parts

PROPS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_ARCH = ("habit", "phyllotaxy", "proportion")
_CLASSES = (*_ARCH, "inflorescence", "presence", "organ_shape", "color", "", "other")
_WORDS = (
    "leaf", "needle", "foliage", "rosette", "blade", "fruit", "berry", "hip", "pod", "silique",
    "cone", "bark", "trunk", "stem", "culm", "flower", "petal", "pigment", "inflorescence",
    "tassel", "raceme", "corymb", "cyme", "form", "color", "shape", "plant", "height", "_",
)  # fmt: skip

_text = st.one_of(
    st.text(max_size=30),
    st.lists(st.sampled_from(_WORDS), max_size=4).map("_".join),
)
_field = st.one_of(st.none(), st.booleans(), st.integers(), _text)
_trait = st.fixed_dictionaries(
    {},
    optional={
        "key": _field,
        "expected": _field,
        "visual": _field,
        "trait_class": st.one_of(st.sampled_from(_CLASSES), _text),
    },
)
_parts = st.lists(st.sampled_from(SCOPE_PARTS), max_size=8)
_plant_scope = st.builds(lambda p: {"is_plant": True, "visible_parts": p}, _parts)


# ------------------------------------------------------------------ required_parts


@PROPS
@given(_trait)
def test_required_parts_is_at_most_one_known_part(trait):
    req = required_parts(trait)
    assert req <= set(SCOPE_PARTS)
    assert len(req) <= 1


@PROPS
@given(_trait, st.sampled_from(_CLASSES))
def test_the_class_alone_decides_for_architecture_inflorescence_and_presence(trait, cls):
    req = required_parts({**trait, "trait_class": cls})
    if cls in _ARCH:
        assert req == {"whole_plant"}
    elif cls == "inflorescence":
        assert req == {"flower"}
    elif cls == "presence":
        assert req == set()
    else:
        assert "whole_plant" not in req  # no organ keyword maps to the whole plant


_ascii_words = st.lists(st.sampled_from(_WORDS), max_size=4).map("_".join)


@PROPS
@given(_ascii_words, _ascii_words, st.sampled_from(("organ_shape", "color", "")))
def test_organ_keywords_are_matched_without_regard_to_case(key, expected, cls):
    lower = required_parts({"key": key.lower(), "expected": expected.lower(), "trait_class": cls})
    upper = required_parts({"key": key.upper(), "expected": expected.upper(), "trait_class": cls})
    assert upper == lower


# ------------------------------------------------------------------ is_assessable


@PROPS
@given(_trait)
def test_no_scope_is_assessable_and_a_non_plant_is_not(trait):
    assert is_assessable(None, trait) is True
    assert is_assessable({"is_plant": False, "visible_parts": list(SCOPE_PARTS)}, trait) is False


@PROPS
@given(_plant_scope, _parts, _trait)
def test_more_visible_parts_never_take_a_trait_away(s, extra, trait):
    if is_assessable(s, trait):
        assert is_assessable({**s, "visible_parts": s["visible_parts"] + extra}, trait)


@PROPS
@given(_plant_scope, _trait, st.randoms(use_true_random=False))
def test_order_and_duplicates_in_visible_parts_do_not_matter(s, trait, rnd):
    shuffled = list(s["visible_parts"]) * 2
    rnd.shuffle(shuffled)
    assert is_assessable({**s, "visible_parts": shuffled}, trait) == is_assessable(s, trait)


@PROPS
@given(_parts, _trait)
def test_a_whole_plant_implies_foliage_and_stem_and_nothing_else(parts, trait):
    whole = {"is_plant": True, "visible_parts": ["whole_plant", *parts]}
    spelled = {**whole, "visible_parts": [*whole["visible_parts"], "foliage", "stem_or_trunk"]}
    assert is_assessable(whole, trait) == is_assessable(spelled, trait)


@pytest.mark.parametrize("organ", ["flower", "fruit", "cone"])
def test_a_whole_plant_does_not_imply_a_seasonal_organ(organ):
    t = {"key": f"{organ}_form", "trait_class": "organ_shape"}
    assert is_assessable({"is_plant": True, "visible_parts": ["whole_plant"]}, t) is False
    assert is_assessable({"is_plant": True, "visible_parts": ["whole_plant", organ]}, t) is True


@PROPS
@given(_plant_scope, _trait)
def test_a_plant_is_assessable_exactly_when_its_required_part_shows(s, trait):
    req = required_parts(trait)
    visible = set(s["visible_parts"])
    if "whole_plant" in visible:
        visible |= {"foliage", "stem_or_trunk"}
    assert is_assessable(s, trait) == (req <= visible)


# ------------------------------------------------------------------ parse_scope


def _resp(payload):
    return NS(content=[NS(type="tool_use", name="record_scope", input=payload)])


_any_part = st.one_of(st.sampled_from(SCOPE_PARTS), st.text(max_size=12))


@PROPS
@given(st.booleans(), st.lists(_any_part, max_size=10), st.text(max_size=40))
def test_a_well_typed_reply_parses_to_sorted_unique_known_parts(is_plant, parts, rationale):
    out = parse_scope(_resp({"is_plant": is_plant, "visible_parts": parts, "rationale": rationale}))
    assert out == {
        "is_plant": is_plant,
        "visible_parts": sorted({p for p in parts if p in SCOPE_PARTS}),
        "rationale": rationale,
    }
    assert parse_scope(_resp(out)) == out  # a parse is a fixpoint


_not_bool = st.one_of(
    st.none(),
    st.integers(),
    st.floats(allow_nan=False),
    st.text(max_size=8),
    st.lists(st.booleans(), max_size=2),
    st.dictionaries(st.text(max_size=3), st.booleans(), max_size=2),
)


@PROPS
@given(_not_bool)
def test_a_present_non_boolean_is_plant_is_a_valueerror(value):
    with pytest.raises(ValueError, match="record_scope: 'is_plant' is .*, not a boolean"):
        parse_scope(_resp({"is_plant": value, "visible_parts": ["fruit"], "rationale": ""}))


# ------------------------------------------------------------------ prompt + client call


@PROPS
@given(st.text(max_size=60), st.text(max_size=200), st.text(max_size=40))
def test_species_prompt_and_image_reach_the_request_verbatim(species, prompt, b64):
    msgs = scope.build_scope_messages(species, prompt, b64)
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    text, image = msgs[0]["content"]
    assert text["type"] == "text"
    assert f"intended to depict: {species}.\nGeneration task: {prompt}\n\n" in text["text"]
    assert image == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": b64},
    }


class _Client:
    def __init__(self, payload):
        self.calls: list[dict] = []
        self.messages = self
        self._payload = payload

    def create(self, **kw):
        self.calls.append(kw)
        return _resp(self._payload)


@PROPS
@given(
    st.booleans(),
    st.lists(_any_part, max_size=6),
    st.one_of(st.none(), st.text(min_size=1, max_size=20)),
)
def test_classify_scope_returns_the_parse_of_the_one_forced_call(is_plant, parts, model):
    payload = {"is_plant": is_plant, "visible_parts": parts, "rationale": "r"}
    client = _Client(payload)
    out = scope.classify_scope(
        client, species="Zea mays", prompt="p", sheet_b64="QQ==", model=model
    )
    assert out == parse_scope(_resp(payload))
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == (model or JUDGE_MODEL)
    assert call["tool_choice"] == {"type": "tool", "name": "record_scope"}
    assert call["tools"] == [scope.SCOPE_TOOL]
