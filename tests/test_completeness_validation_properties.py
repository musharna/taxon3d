"""Property tests for app.completeness_validation's main invariants.

The ground truth this module derives is read note by note, then aggregated per output, then
compared with the metric's predictions; each stage has a rule that must hold for every input,
not only the handful of notes the example tests spell out:
  * a note maps to one incompleteness bucket or to None, never to `complete`;
  * case and whitespace in a note do not change its bucket;
  * a note holding a keyword maps to that keyword's bucket or to one listed before it;
  * a keyword run on into "-less" never maps to its own bucket on that keyword alone;
  * an output's label depends only on its own rows, in any order, and is the worst bucket;
  * agreement accounts for every ground-truth output and ignores predictions it cannot score.
"""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.completeness_validation import (
    _KEYWORDS,
    _SEVERITY,
    _binary,
    agreement,
    gt_by_output,
    map_note_to_category,
)

PROPS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_BUCKETS = [cat for cat, _ in _KEYWORDS]
_KW_BUCKET = [(kw, cat) for cat, kws in _KEYWORDS for kw in kws]
_ALL_KWS = [kw for kw, _ in _KW_BUCKET]
# Filler words that hold no keyword (checked below), so a note built from them alone maps to None.
_FILLER = ["good", "model", "bad trait", "no color", "ok", "--", "/", ",", "x", "less", "plant"]
_VERDICTS = ["present_correct", "absent", "not_assessable", "", " Present_Correct "]
_WS = st.text(alphabet=" \t\n\r  ", min_size=1, max_size=3)

_token = st.sampled_from(_ALL_KWS + _FILLER)
_note = st.lists(_token, max_size=6).map(" ".join)


def test_the_filler_vocabulary_holds_no_keyword():
    # the control the properties below lean on: filler alone maps to nothing
    for word in _FILLER:
        assert map_note_to_category("absent", word) is None, word


@PROPS
@given(st.sampled_from(_VERDICTS), st.text(max_size=40))
def test_any_note_maps_to_an_incompleteness_bucket_or_none(verdict, note):
    assert map_note_to_category(verdict, note) in {None, *_BUCKETS}


@PROPS
@given(st.sampled_from(_VERDICTS), _note)
def test_case_does_not_change_a_notes_bucket(verdict, note):
    # ASCII notes: str.upper() of some non-ASCII letters is not undone by lower()
    want = map_note_to_category(verdict, note)
    assert map_note_to_category(verdict.upper(), note.upper()) == want
    assert map_note_to_category(verdict, note.title()) == want


@PROPS
@given(st.sampled_from(_VERDICTS), st.lists(_token, max_size=6), st.data())
def test_whitespace_runs_do_not_change_a_notes_bucket(verdict, tokens, data):
    words = " ".join(tokens).split()
    spaced = "".join(w + data.draw(_WS) for w in words)
    lead = data.draw(st.one_of(st.just(""), _WS))
    assert map_note_to_category(verdict, lead + spaced) == map_note_to_category(
        verdict, " ".join(words)
    )


@PROPS
@given(st.sampled_from(_KW_BUCKET), _note, _note, st.sampled_from([" ", ", ", ". ", "/", "\n"]))
def test_a_keyword_maps_to_its_bucket_or_an_earlier_one(kw_bucket, before, after, sep):
    kw, bucket = kw_bucket
    got = map_note_to_category("absent", f"{before} {kw}{sep}{after}")
    assert got is not None
    assert _BUCKETS.index(got) <= _BUCKETS.index(bucket)


@PROPS
@given(st.sampled_from(_KW_BUCKET), st.lists(st.sampled_from(_FILLER), max_size=4).map(" ".join))
def test_a_keyword_run_on_into_less_is_not_read_as_its_own_bucket(kw_bucket, filler):
    kw, bucket = kw_bucket
    negated = map_note_to_category("absent", f"{filler} {kw}less {filler}")
    # another keyword may live inside the run-on word ("just leaf"+"less" holds "leafless"),
    # but the negated keyword itself must not decide the bucket
    assert negated != bucket or any(
        other != kw and other in f"{kw}less" for other, cat in _KW_BUCKET if cat == bucket
    )
    # control: the bare keyword in the same filler still maps to its bucket or an earlier one
    plain = map_note_to_category("absent", f"{filler} {kw} {filler}")
    assert plain is not None and _BUCKETS.index(plain) <= _BUCKETS.index(bucket)


_row = st.fixed_dictionaries(
    {"output_id": st.integers(0, 5), "human_verdict": st.sampled_from(_VERDICTS), "note": _note}
)


@PROPS
@given(st.lists(_row, max_size=14), st.randoms(use_true_random=False))
def test_gt_by_output_is_the_worst_bucket_per_output_in_any_order(rows, rnd):
    gt = gt_by_output(rows)
    shuffled = list(rows)
    rnd.shuffle(shuffled)
    assert gt_by_output(shuffled) == gt
    for oid in {r["output_id"] for r in rows}:
        mine = [r for r in rows if r["output_id"] == oid]
        cats = [map_note_to_category(r["human_verdict"], r["note"]) for r in mine]
        cats = [c for c in cats if c is not None]
        present = any(r["human_verdict"].strip().lower() == "present_correct" for r in mine)
        if cats:
            assert gt[oid] == min(cats, key=_SEVERITY.__getitem__)
        elif present:
            assert gt[oid] == "complete"
        else:
            assert oid not in gt
        # one output's rows decide its label alone: the rest of the batch cannot change it
        assert gt_by_output(mine).get(oid) == gt.get(oid)
    assert set(gt) <= {r["output_id"] for r in rows}


@PROPS
@given(st.lists(_row, max_size=10), st.integers(0, 5), _note)
def test_an_incompleteness_row_never_raises_an_outputs_label(rows, oid, extra):
    before = gt_by_output(rows)
    after = gt_by_output([*rows, {"output_id": oid, "human_verdict": "absent", "note": extra}])
    added = map_note_to_category("absent", extra)
    if added is None:
        assert after == before
    else:
        assert after[oid] != "complete"
        if oid in before:
            assert _SEVERITY[after[oid]] <= _SEVERITY[before[oid]]
        assert {k: v for k, v in after.items() if k != oid} == {
            k: v for k, v in before.items() if k != oid
        }


_CAT = st.sampled_from(sorted(_SEVERITY))
_labels = st.dictionaries(st.integers(0, 12), _CAT, max_size=12)


@PROPS
@given(_labels, _labels)
def test_agreement_scores_exactly_the_shared_outputs(pred, gt):
    res = agreement(pred, gt)
    shared = [o for o in gt if o in pred]
    assert set(res) == {"n", "binary_kappa", "fourway_kappa", "isolated_recall", "dropped"}
    assert res["n"] == len(shared)
    assert res["dropped"] == len(gt) - len(shared)
    for key in ("binary_kappa", "fourway_kappa"):
        k = res[key]
        assert (k is None) == (not shared)
        assert k is None or -1.0 - 1e-9 <= k <= 1.0 + 1e-9
    iso = [o for o in shared if gt[o] == "isolated-organ"]
    if iso:
        hits = sum(pred[o] == "isolated-organ" for o in iso)
        assert res["isolated_recall"] == hits / len(iso)
    else:
        assert res["isolated_recall"] is None
    # a prediction with no ground truth is never scored
    extra = {o + 100: c for o, c in pred.items()}
    assert agreement({**pred, **extra}, gt) == res


@PROPS
@given(st.dictionaries(st.integers(0, 12), _CAT, min_size=1, max_size=12))
def test_agreement_of_labels_with_themselves_is_perfect(gt):
    res = agreement(dict(gt), gt)
    assert res["binary_kappa"] == 1.0
    assert res["fourway_kappa"] == 1.0
    assert res["isolated_recall"] in (None, 1.0)
    assert res["dropped"] == 0


@PROPS
@given(st.dictionaries(st.integers(0, 12), st.tuples(_CAT, _CAT), max_size=12))
def test_agreement_kappa_is_symmetric_in_prediction_and_truth(pairs):
    pred = {o: p for o, (p, _) in pairs.items()}
    gt = {o: g for o, (_, g) in pairs.items()}
    a, b = agreement(pred, gt), agreement(gt, pred)
    for key in ("binary_kappa", "fourway_kappa"):
        assert (a[key] is None) == (b[key] is None)
        if a[key] is not None:
            assert abs(a[key] - b[key]) < 1e-9
    # and the binary split is the one _binary draws
    assert {_binary(c) for c in gt.values()} <= {"complete", "incomplete"}
