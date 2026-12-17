"""Property tests for the pure seams of scripts/calibration_labels.py.

Derandomized like tests/test_property_fuzz.py, so a run is the same run every time. The
invariants: the stratified sample is a capped, spread, deterministic subset of its input;
label parsing keeps, skips or refuses every row and normalises what it keeps; the
judgeability screen ignores case and padding; and reading a rubric never raises, whatever
its traits_json holds.
"""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scripts.calibration_labels import (
    UNJUDGEABLE_EXPECTED,
    VOCAB,
    _rubric_traits,
    is_judgeable,
    parse_label_rows,
    stratified_sample,
)

PROPS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

CLASSES = ["color", "habit", "organ_shape", "phyllotaxy"]
VERDICTS = sorted(VOCAB)

_verdict_row = st.builds(
    lambda oid, key, cls, verdict: {
        "output_id": oid,
        "trait_key": key,
        "trait_class": cls,
        "vlm_verdict": verdict,
    },
    st.integers(1, 10_000),
    st.text(min_size=1, max_size=8),
    st.sampled_from(CLASSES),
    st.sampled_from(VERDICTS),
)


# ------------------------------------------------------------------ stratified_sample


@PROPS
@given(
    rows=st.lists(_verdict_row, max_size=80),
    per_class=st.integers(-3, 40),
    classes=st.none() | st.sets(st.sampled_from([*CLASSES, "absent_class"])),
    seed=st.integers(0, 2**32),
)
def test_sample_is_a_capped_spread_subset(rows, per_class, classes, seed):
    snapshot = [dict(r) for r in rows]

    out = stratified_sample(rows, per_class=per_class, classes=classes, seed=seed)

    assert rows == snapshot  # the caller's list and dicts are not touched
    # A subset of the input, by identity, with nothing picked twice.
    ids = [id(r) for r in out]
    assert len(set(ids)) == len(ids)
    assert set(ids) <= {id(r) for r in rows}
    eligible = [r for r in rows if classes is None or r["trait_class"] in classes]
    assert all(classes is None or r["trait_class"] in classes for r in out)
    # Grouped by class, classes in sorted order.
    seen = [r["trait_class"] for r in out]
    assert seen == sorted(seen)
    # Each class: min(per_class, what it has), spread over as many verdicts as that allows.
    want = Counter(r["trait_class"] for r in eligible)
    got = Counter(seen)
    for cls, n_avail in want.items():
        assert got[cls] == min(max(per_class, 0), n_avail)
        n_verdicts = len({r["vlm_verdict"] for r in eligible if r["trait_class"] == cls})
        picked_verdicts = {r["vlm_verdict"] for r in out if r["trait_class"] == cls}
        assert len(picked_verdicts) == min(max(per_class, 0), n_verdicts)
    assert set(got) <= set(want)
    # Deterministic for a given input and seed.
    again = stratified_sample(snapshot, per_class=per_class, classes=classes, seed=seed)
    assert [(r["output_id"], r["trait_key"]) for r in again] == [
        (r["output_id"], r["trait_key"]) for r in out
    ]


def test_sample_spread_positive_control():
    """The spread check above can fail: a sampler that took only the biggest bucket would
    pick one verdict where this input has three."""
    rows = [
        {"output_id": i, "trait_key": "k", "trait_class": "color", "vlm_verdict": v}
        for i, v in enumerate(["absent"] * 10 + ["present_correct"] + ["present_wrong"])
    ]
    out = stratified_sample(rows, per_class=3, classes=None, seed=0)
    assert sorted(r["vlm_verdict"] for r in out) == ["absent", "present_correct", "present_wrong"]


# ------------------------------------------------------------------ parse_label_rows

_case = st.sampled_from([str.lower, str.upper, str.title, lambda s: s])
_pad = st.sampled_from(["", " ", "\t", "   "])


@st.composite
def _label_row(draw):
    kind = draw(st.sampled_from(["valid", "blank", "missing"]))
    row = {
        "output_id": str(draw(st.integers(-5, 10**12))),
        "trait_key": draw(st.text(max_size=10)),
        "trait_class": draw(st.text(max_size=10)),
    }
    if kind == "valid":
        v = draw(st.sampled_from(VERDICTS))
        row["human_verdict"] = draw(_pad) + draw(_case)(v) + draw(_pad)
        expect = (int(row["output_id"]), row["trait_key"], row["trait_class"], v)
    elif kind == "blank":
        row["human_verdict"] = draw(_pad)
        expect = None
    else:
        expect = None  # no human_verdict column at all: a blank cell
    return row, expect


@PROPS
@given(st.lists(_label_row(), max_size=30))
def test_parse_keeps_valid_rows_in_order_and_counts_the_rest(pairs):
    rows = [r for r, _ in pairs]
    labels, skipped = parse_label_rows(rows)
    assert labels == [e for _, e in pairs if e is not None]
    assert skipped == sum(1 for _, e in pairs if e is None)
    assert len(labels) + skipped == len(rows)


@PROPS
@given(
    good=st.lists(_label_row(), max_size=10),
    bad=st.text(min_size=1).filter(lambda s: s.strip() and s.strip().lower() not in VOCAB),
    at=st.integers(0, 10),
)
def test_parse_refuses_any_out_of_vocab_verdict_wherever_it_is(good, bad, at):
    rows = [r for r, _ in good]
    rows.insert(
        min(at, len(rows)),
        {"output_id": "7", "trait_key": "k", "trait_class": "c", "human_verdict": bad},
    )
    with pytest.raises(ValueError, match=r"^invalid human_verdict .* for output 7/k; must be"):
        parse_label_rows(rows)


# ------------------------------------------------------------------ is_judgeable

_ascii_text = st.text(st.characters(min_codepoint=32, max_codepoint=126), max_size=30)


@PROPS
@given(s=_ascii_text, pad_l=_pad, pad_r=_pad, case=_case)
def test_judgeable_ignores_ascii_case_and_padding(s, pad_l, pad_r, case):
    assert is_judgeable(pad_l + case(s) + pad_r) == is_judgeable(s)


@PROPS
@given(
    word=st.sampled_from(sorted(UNJUDGEABLE_EXPECTED)),
    pad_l=_pad,
    pad_r=_pad,
    case=_case,
)
def test_judgeable_rejects_every_placeholder(word, pad_l, pad_r, case):
    assert is_judgeable(pad_l + case(word) + pad_r) is False


@PROPS
@given(
    before=_ascii_text,
    phrase=st.sampled_from(["not stated", "Not Specified", "NOT STATED"]),
    after=_ascii_text,
)
def test_judgeable_rejects_text_that_says_it_was_not_given(before, phrase, after):
    assert is_judgeable(before + phrase + after) is False


@pytest.mark.parametrize(
    "expected", ["red", "globose, red", "nothing stated about colour? no: red", "n/a-ish"]
)
def test_judgeable_positive_control(expected):
    assert is_judgeable(expected) is True


# ------------------------------------------------------------------ _rubric_traits

_json = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=8),
    lambda kids: (
        st.lists(kids, max_size=4) | st.dictionaries(st.text(max_size=8), kids, max_size=4)
    ),
    max_leaves=20,
)
_trait_like = st.fixed_dictionaries(
    {},
    optional={
        "key": st.text(max_size=6) | _json,
        "expected": st.text(max_size=6) | _json,
        "trait_class": st.text(max_size=6),
    },
)


def _rubric(raw):
    return SimpleNamespace(id=3, taxon="T", traits_json=raw)


@PROPS
@given(
    raw=st.text(max_size=40)
    | _json.map(json.dumps)
    | st.lists(_trait_like | _json, max_size=6).map(json.dumps)
)
def test_reading_a_rubric_never_raises_and_accounts_for_every_entry(raw):
    meta, problems, bad_keys = _rubric_traits(_rubric(raw))

    assert all(p.startswith("trait rubric 3 ('T'): ") for p in problems)
    try:
        parsed = json.loads(raw or "[]")
    except ValueError:
        assert (meta, bad_keys, len(problems)) == ({}, None, 1)
        return
    if not isinstance(parsed, list):
        assert (meta, bad_keys, len(problems)) == ({}, None, 1)
        return
    # Every entry is either read (its key in meta), or named in exactly one problem.
    readable = [
        t
        for t in parsed
        if isinstance(t, dict)
        and isinstance(t.get("key"), str)
        and (t.get("expected") is None or isinstance(t.get("expected"), str))
    ]
    assert len(problems) == len(parsed) - len(readable)
    assert meta == {t["key"]: t for t in readable}
    assert all(isinstance(t.get("expected", ""), (str, type(None))) for t in meta.values())
    assert isinstance(bad_keys, set)


def test_reading_a_well_formed_rubric_positive_control():
    traits = [
        {"key": "a", "trait_class": "color", "expected": "red"},
        {"key": "b", "trait_class": "habit"},
    ]
    assert _rubric_traits(_rubric(json.dumps(traits))) == (
        {"a": traits[0], "b": traits[1]},
        [],
        set(),
    )
