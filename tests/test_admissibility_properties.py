# tests/test_admissibility_properties.py
"""Property tests for the admissibility composer's invariants.

The predicates are replaced by in-memory stand-ins (each a fixed rejected set and a fixed
unevaluated set), so the composer's own rules are checked over many rubrics and id sets without a
database, a mesh or a VLM call:

  * non_admitted_output_ids is exactly the union, over the rubric, of rejected | unevaluated —
    so it ignores the rubric's order and duplicates and never shrinks when a predicate is added;
  * assert_rubric_coverage raises iff some predicate has an unevaluated id among those asked
    about, names exactly those predicates and ids in the documented format, and gives the same
    answer whatever iterable the ids come in;
  * an id set that passes the coverage check is gated only for a rejection, never for a missing
    verdict — the two functions agree on what "unevaluated" means;
  * an unknown predicate name is a KeyError in both;
  * rubric=None follows the semantic mode, an explicit rubric does not.

Every property is derandomized so a failure reproduces on every run.
"""

from __future__ import annotations

import dataclasses
import itertools
from unittest import mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app import admissibility, config

NAMES = ["alpha", "beta", "gamma", "delta"]
PROPS = settings(derandomize=True, max_examples=200, deadline=None)


class FakePredicate:
    """A predicate whose verdicts are two fixed sets. Counts its calls so a test can see that the
    composer asked it, and asked it once per mention in the rubric."""

    version = "fake-v1"

    def __init__(self, name: str, rejected: frozenset[int], unevaluated: frozenset[int]):
        self.name = name
        self._rejected = rejected
        self._unevaluated = unevaluated
        self.calls = 0

    def rejected_output_ids(self, db) -> set[int]:
        self.calls += 1
        return set(self._rejected)

    def unevaluated_output_ids(self, db) -> set[int]:
        self.calls += 1
        return set(self._unevaluated)


ids = st.frozensets(st.integers(min_value=1, max_value=60), max_size=30)
registries = st.fixed_dictionaries({n: st.tuples(ids, ids) for n in NAMES})
rubrics = st.lists(st.sampled_from(NAMES), max_size=8)
# Every iterable shape a caller could hand assert_rubric_coverage. "iterator" and "generator" are
# one-shot: the shapes the per-predicate set(output_ids) used to exhaust after one predicate.
FORMS = {
    "set": set,
    "frozenset": frozenset,
    "list": lambda s: sorted(s),
    "tuple": lambda s: tuple(sorted(s)),
    "dict_keys": lambda s: dict.fromkeys(sorted(s)).keys(),
    "iterator": lambda s: iter(sorted(s)),
    "generator": lambda s: (i for i in sorted(s)),
}
forms = st.sampled_from(sorted(FORMS))


def _install(spec):
    reg = {n: FakePredicate(n, rej, unev) for n, (rej, unev) in spec.items()}
    return reg, mock.patch.object(admissibility, "_registry", lambda: reg)


def _expected_non_admitted(spec, rubric) -> set[int]:
    out: set[int] = set()
    for n in rubric:
        rej, unev = spec[n]
        out |= rej | unev
    return out


def _expected_message(spec, rubric, wanted) -> str | None:
    missing: dict[str, list[int]] = {}
    for n in rubric:
        gap = sorted(spec[n][1] & wanted)
        if gap:
            missing[n] = gap
    if not missing:
        return None
    detail = "; ".join(
        f"{n}: {len(g)} output(s) {g[:20]}{' ...' if len(g) > 20 else ''}"
        for n, g in missing.items()
    )
    return (
        "refusing to proceed: outputs are applicable to a rubric predicate that never evaluated "
        f"them — {detail}. Run the corresponding scorer, or exclude them deliberately."
    )


@PROPS
@given(spec=registries, rubric=rubrics)
def test_non_admitted_is_the_union_of_rejected_and_unevaluated(spec, rubric):
    reg, patch = _install(spec)
    with patch:
        got = admissibility.non_admitted_output_ids(None, rubric=rubric)
    assert got == _expected_non_admitted(spec, rubric)
    for n in NAMES:
        assert reg[n].calls == 2 * rubric.count(n), "asked once per mention, both questions"


@PROPS
@given(spec=registries, rubric=rubrics, data=st.data())
def test_non_admitted_ignores_rubric_order_and_duplicates(spec, rubric, data):
    shuffled = data.draw(st.permutations(rubric))
    _, patch = _install(spec)
    with patch:
        a = admissibility.non_admitted_output_ids(None, rubric=rubric)
        b = admissibility.non_admitted_output_ids(None, rubric=list(shuffled) + list(rubric))
    assert a == b


@PROPS
@given(spec=registries, rubric=rubrics, extra=st.sampled_from(NAMES))
def test_adding_a_predicate_never_admits_more(spec, rubric, extra):
    _, patch = _install(spec)
    with patch:
        before = admissibility.non_admitted_output_ids(None, rubric=rubric)
        after = admissibility.non_admitted_output_ids(None, rubric=rubric + [extra])
    assert before <= after
    assert spec[extra][0] | spec[extra][1] <= after, "the added predicate's verdicts all apply"


@PROPS
@given(spec=registries, rubric=rubrics, wanted=ids, form=forms)
def test_coverage_raises_iff_an_asked_id_is_unevaluated(spec, rubric, wanted, form):
    expected = _expected_message(spec, rubric, set(wanted))
    _, patch = _install(spec)
    with patch:
        if expected is None:
            assert admissibility.assert_rubric_coverage(None, FORMS[form](wanted), rubric) is None
        else:
            with pytest.raises(admissibility.UnevaluatedOutputs) as exc:
                admissibility.assert_rubric_coverage(None, FORMS[form](wanted), rubric)
            assert str(exc.value) == expected


@PROPS
@given(spec=registries, rubric=rubrics, wanted=ids)
def test_coverage_answer_does_not_depend_on_the_iterable(spec, rubric, wanted):
    """The regression's general form: every iterable shape gives the set's answer."""
    _, patch = _install(spec)
    answers = {}
    with patch:
        for form, make in FORMS.items():
            try:
                admissibility.assert_rubric_coverage(None, make(wanted), rubric)
                answers[form] = None
            except admissibility.UnevaluatedOutputs as e:
                answers[form] = str(e)
    assert len(set(answers.values())) == 1, answers


@PROPS
@given(spec=registries, rubric=rubrics, wanted=ids)
def test_a_covered_id_is_gated_only_for_a_rejection(spec, rubric, wanted):
    """The two functions share one notion of 'unevaluated': once the coverage check passes for a
    set of ids, any of them the gate still holds back was REJECTED by some predicate."""
    _, patch = _install(spec)
    with patch:
        try:
            admissibility.assert_rubric_coverage(None, wanted, rubric)
        except admissibility.UnevaluatedOutputs:
            return
        gated = admissibility.non_admitted_output_ids(None, rubric=rubric)
    rejected = set().union(*(spec[n][0] for n in rubric)) if rubric else set()
    assert gated & wanted == rejected & wanted


def test_the_message_truncates_after_twenty_ids_and_only_then():
    """The documented boundary, pinned at 20 and 21: twenty ids are listed whole, the 21st adds
    ' ...' and is not listed."""
    twenty = frozenset(range(1, 21))
    twenty_one = frozenset(range(1, 22))
    spec = {n: (frozenset(), frozenset()) for n in NAMES}
    spec["alpha"] = (frozenset(), twenty)
    spec["beta"] = (frozenset(), twenty_one)
    _, patch = _install(spec)
    with patch, pytest.raises(admissibility.UnevaluatedOutputs) as exc:
        admissibility.assert_rubric_coverage(None, twenty_one, ["alpha", "beta"])
    msg = str(exc.value)
    assert f"alpha: 20 output(s) {sorted(twenty)};" in msg
    assert f"beta: 21 output(s) {sorted(twenty)} ...." in msg


@pytest.mark.parametrize("fn", ["non_admitted", "coverage"])
@pytest.mark.parametrize("wanted", [set(), {1, 2}])
def test_an_unknown_predicate_is_a_key_error_in_both(fn, wanted):
    spec = {n: (frozenset(), frozenset()) for n in NAMES}
    _, patch = _install(spec)
    with patch, pytest.raises(KeyError, match="no_such_predicate"):
        if fn == "non_admitted":
            admissibility.non_admitted_output_ids(None, rubric=["alpha", "no_such_predicate"])
        else:
            admissibility.assert_rubric_coverage(None, wanted, ["alpha", "no_such_predicate"])


def test_known_names_pass_where_the_unknown_one_failed():
    """Positive control for the KeyError test: the same call without the bad name answers."""
    spec = {n: (frozenset({1}), frozenset()) for n in NAMES}
    _, patch = _install(spec)
    with patch:
        assert admissibility.non_admitted_output_ids(None, rubric=["alpha"]) == {1}
        assert admissibility.assert_rubric_coverage(None, {1, 2}, ["alpha"]) is None


@pytest.mark.parametrize(
    ("mode", "effective"),
    [
        ("off", ["structural", "completeness"]),
        ("advisory", ["structural", "completeness"]),
        ("gate", ["structural", "completeness", "semantic"]),
    ],
)
def test_rubric_none_follows_the_semantic_mode_and_explicit_rubrics_do_not(mode, effective):
    spec = {
        "structural": (frozenset({1}), frozenset()),
        "completeness": (frozenset(), frozenset({2})),
        "semantic": (frozenset({3}), frozenset({4})),
    }
    _, patch = _install(spec)
    with patch, mock.patch.object(config, "SEMANTIC_ADMISSIBILITY_MODE", mode):
        assert admissibility._effective_rubric() == effective
        assert admissibility.non_admitted_output_ids(None) == _expected_non_admitted(
            spec, effective
        )
        assert admissibility.non_admitted_output_ids(None, rubric=["structural"]) == {1}
        # The coverage check reads the same effective rubric: only gate mode asks semantic.
        if mode == "gate":
            with pytest.raises(admissibility.UnevaluatedOutputs, match=r"semantic: 1 output\(s\)"):
                admissibility.assert_rubric_coverage(None, {4}, None)
        else:
            assert admissibility.assert_rubric_coverage(None, {4}, None) is None
    assert admissibility.DEFAULT_RUBRIC == ["structural", "completeness"], "never mutated"


def test_the_real_registry_is_keyed_by_each_predicate_s_own_name():
    reg = admissibility._registry()
    assert sorted(reg) == ["completeness", "semantic", "structural"]
    for key, pred in reg.items():
        assert pred.name == key
        assert isinstance(pred.version, str) and pred.version
    assert set(admissibility.DEFAULT_RUBRIC) <= set(reg)


def test_real_predicates_compose_as_a_union_over_every_rubric():
    """The same union law over the real predicates and the suite's shared database: each subset of
    the real rubric gates exactly the union of what its members gate alone."""
    from app.database import SessionLocal, init_db

    init_db()
    names = ["structural", "completeness", "semantic"]
    with SessionLocal() as db:
        alone = {n: admissibility.non_admitted_output_ids(db, rubric=[n]) for n in names}
        for k in range(len(names) + 1):
            for subset in itertools.combinations(names, k):
                expected = set().union(*(alone[n] for n in subset)) if subset else set()
                assert admissibility.non_admitted_output_ids(db, rubric=list(subset)) == expected


def test_verdict_is_frozen_and_does_not_share_its_default_detail():
    a, b = admissibility.Verdict(True), admissibility.Verdict(False, "degenerate_bbox")
    assert (a.admit, a.reason, a.detail) == (True, "", {})
    assert (b.admit, b.reason, b.detail) == (False, "degenerate_bbox", {})
    assert a.detail is not b.detail, "each verdict gets its own detail dict"
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.admit = False  # type: ignore[misc]
    assert admissibility.Verdict(False, "x", {"k": 1}) == admissibility.Verdict(
        False, "x", {"k": 1}
    )
