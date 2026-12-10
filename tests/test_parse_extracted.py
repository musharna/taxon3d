"""`trait_sources.parse_extracted`, pinned to exact values (nightly mutation survivors, #195).

The parser turns the one forced `record_extracted_traits` call of a response into cited rubric
traits, and drops every entry it cannot cite. Its tests elsewhere read `key`, `trait_class`,
`citation` and `quote` of one kept trait, count what an unscored class or a paraphrased quote
leaves (test_trait_sources.py), and check a refusal with `match="record_extracted_traits"`, a
regex search (test_malformed_external_inputs.py). The nightly mutation run left 36 of this
function's 108 mutants alive under them:

- nothing read a trait's `type`, `expected`, `visual` or `source_detail`;
- no dropped entry was ever followed by one that is kept, so `break` passed for `continue` at
  every screen;
- every response was the tool call alone, so the check that picks the call out could match on
  the block's type or its name alone, and was never given a block that lacks either;
- no response lacked `content`, and no `traits` field was anything but a list;
- the regex search still matched a mangled `XXrecord_extracted_traitsXX`.

Every test here compares a whole value: the whole list of traits, or the whole message of a
refusal, beside a valid input in the same test.

The four mutants these leave alive are equivalent:

- `getattr(block, "name", None)` and `getattr(block, "name", "XXXX")` for the `""` default: a
  block with no name is skipped under all three, because none of them is the tool's name.
- `r.get("quote", None)` and `r.get("quote", )` for the `""` default: an entry with no quote
  is dropped under all three, by `not isinstance(quote, str)` instead of by `not quote`.

Three more survivors changed the `""` that an entry with no `expected` fell back to. Saying
what such an entry comes back as showed that it should not come back at all: the parser
screened an entry's key, class and quote and passed `expected` on as it came, and the rubric
build that reads it stopped on the first one that was not a stated value. Such an entry is now
dropped like the others; the last two tests are that fix's regression tests.

No test here reaches the network: a response is a plain object built by the test, and the
rubric build in the last test is handed its two trait sources by the test.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from app.trait_sources import parse_extracted

# The source text the model was shown: every quote is checked against it character for character.
_TEXT = (
    "The corolla is bright red. Leaves are alternate. "
    "Each leaf is pinnately compound, with five to nine leaflets."
)

# Three entries as the tool call lists them, each above the trait it must become. The traits are
# written out in full rather than built from the entries, so a renamed or lost field shows.
_RED = {
    "key": "petal_color",
    "trait_class": "color",
    "expected": "red",
    "quote": "The corolla is bright red",
}
_RED_TRAIT = {
    "key": "petal_color",
    "trait_class": "color",
    "type": "categorical",
    "expected": "red",
    "visual": True,
    "citation": "10.1000/flora.42",
    "source_detail": "PMC7654321",
    "quote": "The corolla is bright red",
}
_ALTERNATE = {
    "key": "leaf_arrangement",
    "trait_class": "phyllotaxy",
    "expected": "alternate",
    "quote": "Leaves are alternate",
}
_ALTERNATE_TRAIT = {
    "key": "leaf_arrangement",
    "trait_class": "phyllotaxy",
    "type": "categorical",
    "expected": "alternate",
    "visual": True,
    "citation": "10.1000/flora.42",
    "source_detail": "PMC7654321",
    "quote": "Leaves are alternate",
}
_COMPOUND = {
    "key": "leaf_shape",
    "trait_class": "organ_shape",
    "expected": "pinnately compound",
    "quote": "Each leaf is pinnately compound",
}
_COMPOUND_TRAIT = {
    "key": "leaf_shape",
    "trait_class": "organ_shape",
    "type": "categorical",
    "expected": "pinnately compound",
    "visual": True,
    "citation": "10.1000/flora.42",
    "source_detail": "PMC7654321",
    "quote": "Each leaf is pinnately compound",
}


def _call(payload):
    """The forced tool call, carrying `payload` as its input."""
    return NS(type="tool_use", name="record_extracted_traits", input=payload)


def _parse(content, text=_TEXT):
    """Parse a response made of `content`. The citation and the source detail differ, so a
    trait that swapped them would not equal the one written out above."""
    return parse_extracted(
        NS(content=content), text, citation="10.1000/flora.42", source_detail="PMC7654321"
    )


def _traits(entries, text=_TEXT):
    """What a response parses to when it is one call whose `traits` field is `entries`."""
    return _parse([_call({"traits": entries})], text)


def _without(entry, field):
    return {k: v for k, v in entry.items() if k != field}


def test_each_entry_becomes_one_cited_trait_in_the_order_the_call_lists_them():
    assert _traits([_RED]) == [_RED_TRAIT]
    assert _traits([_RED, _ALTERNATE, _COMPOUND]) == [_RED_TRAIT, _ALTERNATE_TRAIT, _COMPOUND_TRAIT]
    assert _traits([_COMPOUND, _RED]) == [_COMPOUND_TRAIT, _RED_TRAIT]


@pytest.mark.parametrize(
    "entry",
    [
        # Not an object at all.
        pytest.param(None, id="entry-null"),
        pytest.param("leaf_shape", id="entry-string"),
        pytest.param(["leaf_shape", "organ_shape"], id="entry-list"),
        # No scored class.
        pytest.param(_without(_COMPOUND, "trait_class"), id="class-missing"),
        pytest.param({**_COMPOUND, "trait_class": None}, id="class-null"),
        pytest.param({**_COMPOUND, "trait_class": "height"}, id="class-unscored"),
        pytest.param({**_COMPOUND, "trait_class": "Organ_Shape"}, id="class-other-case"),
        pytest.param({**_COMPOUND, "trait_class": ["organ_shape"]}, id="class-list"),
        # No verbatim quote. The text says "Each leaf is pinnately compound".
        pytest.param(_without(_COMPOUND, "quote"), id="quote-missing"),
        pytest.param({**_COMPOUND, "quote": None}, id="quote-null"),
        pytest.param({**_COMPOUND, "quote": ""}, id="quote-empty"),
        pytest.param({**_COMPOUND, "quote": "The leaves are compound"}, id="quote-paraphrased"),
        pytest.param({**_COMPOUND, "quote": "each leaf is pinnately compound"}, id="quote-case"),
        pytest.param({**_COMPOUND, "quote": 5}, id="quote-number"),
        pytest.param({**_COMPOUND, "quote": ["Each leaf is pinnately compound"]}, id="quote-list"),
        # No usable key.
        pytest.param(_without(_COMPOUND, "key"), id="key-missing"),
        pytest.param({**_COMPOUND, "key": None}, id="key-null"),
        pytest.param({**_COMPOUND, "key": ""}, id="key-empty"),
        pytest.param({**_COMPOUND, "key": 7}, id="key-number"),
        pytest.param({**_COMPOUND, "key": ["leaf_shape"]}, id="key-list"),
    ],
)
def test_an_entry_that_cannot_be_cited_is_dropped_and_the_entries_around_it_are_kept(entry):
    """One entry the parser cannot cite costs that entry only: the one before it and the one
    after it still come back, so a screen that stopped reading the call would show here."""
    assert _traits([_RED, entry, _ALTERNATE]) == [_RED_TRAIT, _ALTERNATE_TRAIT]
    # Positive control: in the same place, the entry each bad one was made from is kept.
    assert _traits([_RED, _COMPOUND, _ALTERNATE]) == [_RED_TRAIT, _COMPOUND_TRAIT, _ALTERNATE_TRAIT]


def test_an_entry_with_no_quote_is_dropped_whatever_the_source_text_contains():
    """An entry that quotes nothing has nothing to be checked against, so no source text may
    rescue it. This text contains `XXXX` because that is what the empty default reads as under
    mutation: an entry with no quote would then "quote" any text that held those four letters."""
    text = _TEXT + " Unread bases are written XXXX."
    assert _traits([_without(_COMPOUND, "quote"), _ALTERNATE], text) == [_ALTERNATE_TRAIT]
    # Positive control: against the same text, the entry is kept once it quotes that span.
    assert _traits([{**_COMPOUND, "quote": "written XXXX"}], text) == [
        {**_COMPOUND_TRAIT, "quote": "written XXXX"}
    ]


def test_only_a_tool_use_block_named_record_extracted_traits_is_read():
    """Both halves of the test for the call matter: a tool_use block for another tool is not it,
    and neither is a block that only carries its name. A block with no `type`, and a tool_use
    block with no `name`, are skipped rather than raising. Each decoy carries an entry that
    would become a trait if its block were read."""
    decoy = {"traits": [_RED]}
    not_the_call = [
        NS(type="text", text="Reading the abstract."),
        NS(input=decoy),  # neither a type nor a name
        NS(type="tool_use", input=decoy),  # a tool call with no name
        NS(type="tool_use", name="record_traits", input=decoy),  # another tool's call
        NS(type="text", name="record_extracted_traits", input=decoy),  # the name, not a call
    ]
    the_call = _call({"traits": [_ALTERNATE]})
    for block in not_the_call:
        assert _parse([block, the_call]) == [_ALTERNATE_TRAIT], block
        assert _parse([block]) == [], block
    assert _parse([*not_the_call, the_call]) == [_ALTERNATE_TRAIT]


def test_a_response_with_no_extraction_call_has_no_traits():
    """No call is no traits, not an error: literature_grounded_traits then goes on to the next
    publication. That holds for a response object with no `content` at all, too."""
    no_content = NS()
    assert parse_extracted(no_content, _TEXT, citation="c", source_detail="d") == []
    assert _parse([]) == []
    assert _parse([NS(type="text", text="The abstract states no visible trait.")]) == []
    # Positive control: the same parse returns the trait once the call is there.
    assert _parse([_call({"traits": [_RED]})]) == [_RED_TRAIT]


@pytest.mark.parametrize("payload", [None, {}, {"traits": None}, {"traits": []}])
def test_a_call_that_lists_no_traits_has_none(payload):
    """A call with no input, an empty one, and one whose `traits` is null or empty all say the
    text states nothing to record: an empty list, not None."""
    assert _parse([_call(payload)]) == []
    # Positive control: a call that lists a trait returns it.
    assert _parse([_call({"traits": [_RED]})]) == [_RED_TRAIT]


@pytest.mark.parametrize(
    "payload,message",
    [
        (True, "record_extracted_traits: tool input is bool, not an object"),
        (5, "record_extracted_traits: tool input is int, not an object"),
        ("traits", "record_extracted_traits: tool input is str, not an object"),
        ([_RED], "record_extracted_traits: tool input is list, not an object"),
    ],
)
def test_a_tool_input_that_is_not_an_object_is_refused_by_name(payload, message):
    with pytest.raises(ValueError) as refused:
        _parse([_call(payload)])
    assert str(refused.value) == message
    # Positive control: the same entry inside an object input is read.
    assert _parse([_call({"traits": [_RED]})]) == [_RED_TRAIT]


@pytest.mark.parametrize(
    "traits,message",
    [
        (5, "record_extracted_traits: 'traits' is int, not an array"),
        ("petal_color", "record_extracted_traits: 'traits' is str, not an array"),
        (_RED, "record_extracted_traits: 'traits' is dict, not an array"),
    ],
)
def test_a_traits_field_that_is_not_an_array_is_refused_by_tool_and_field(traits, message):
    """The last case is the likely one: a single entry sent as the field itself, not in a list."""
    with pytest.raises(ValueError) as refused:
        _traits(traits)
    assert str(refused.value) == message
    # Positive control: the same entry in a list is read.
    assert _traits([_RED]) == [_RED_TRAIT]


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(_without(_COMPOUND, "expected"), id="expected-missing"),
        pytest.param({**_COMPOUND, "expected": None}, id="expected-null"),
        pytest.param({**_COMPOUND, "expected": ""}, id="expected-empty"),
        pytest.param({**_COMPOUND, "expected": ["pinnate", "compound"]}, id="expected-list"),
        pytest.param({**_COMPOUND, "expected": 9}, id="expected-number"),
        pytest.param({**_COMPOUND, "expected": True}, id="expected-true"),
        pytest.param({**_COMPOUND, "expected": {"value": "compound"}}, id="expected-object"),
    ],
)
def test_an_entry_with_no_usable_expected_value_is_dropped_like_one_with_no_key(entry):
    """`expected` is the value a judge later checks a model against, so an entry that states
    none is no trait. Each of these used to come back as one all the same, carrying "", None
    or whatever the call sent, and the rubric build that reads `expected` then stopped on it
    (the test below)."""
    assert _traits([_RED, entry, _ALTERNATE]) == [_RED_TRAIT, _ALTERNATE_TRAIT]
    # Positive control: in the same place, the same entry with its value stated is kept.
    assert _traits([_RED, _COMPOUND, _ALTERNATE]) == [_RED_TRAIT, _COMPOUND_TRAIT, _ALTERNATE_TRAIT]


def _rubric(entries):
    """One taxon's rubric, assembled as scripts/build_trait_rubrics.py assembles it: no db-tier
    trait, and a literature tier that is what this parser returns for a call listing `entries`.
    Returns each trait's key and expected value."""
    import scripts.build_trait_rubrics as rubrics

    built = rubrics.build_rubric_traits(
        "Testus planta", fetch_db=lambda _taxon: [], draft_llm=lambda _taxon: _traits(entries)
    )
    return [(t["key"], t["expected"]) for t in built]


@pytest.mark.parametrize(
    "entry",
    [
        # Was an AttributeError ('list' object has no attribute 'strip') in the de-duplication.
        pytest.param({**_COMPOUND, "expected": ["pinnate", "compound"]}, id="expected-list"),
        # Was a ValueError ("not visually judgeable (no concrete value)") in the validation.
        pytest.param(_without(_COMPOUND, "expected"), id="expected-missing"),
    ],
)
def test_one_entry_with_no_usable_expected_value_does_not_stop_the_rubric_build(entry):
    """What the bug cost. The rubric build reads `expected` of every trait this parser returns,
    and stopped on the first one that was not a stated value: one such entry lost the taxon
    every trait the same call had quoted correctly."""
    assert _rubric([entry, _ALTERNATE]) == [("leaf_arrangement", "alternate")]
    # Positive control: with its value stated, the entry is in the rubric beside the other.
    assert _rubric([_COMPOUND, _ALTERNATE]) == [
        ("leaf_shape", "pinnately compound"),
        ("leaf_arrangement", "alternate"),
    ]
