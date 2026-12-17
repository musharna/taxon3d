"""Property and table-driven tests for the pure parts of `scripts/probe_clip_bioclip.py`.

`confusion()` is checked against its definition (one-vs-rest counts per mechanism, a record
without a mechanism's prediction left out of that mechanism), `_runid` against the file system
it names a file on, and the two thresholds (SPECIES_REP_MIN, the 0.7 GO bar) at their exact
boundary. Derandomized, no example database, no model, API or network call.
"""

from __future__ import annotations

import argparse
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import scripts.probe_clip_bioclip as probe
from scripts.probe_clip_bioclip import confusion

FAST = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_LABELS = st.sampled_from(
    ["good", "fruit_only", "wrong_species", "poor_exemplar", "right_species", "ü-label", ""]
)
_MECHS = st.sampled_from(["clip", "bioclip", "vlm", "x"])
_RECORD = st.builds(
    lambda true, preds: {"true": true, **{f"pred_{m}": p for m, p in preds.items()}},
    _LABELS,
    st.dictionaries(_MECHS, st.one_of(st.none(), _LABELS), max_size=4),
)
_RECORDS = st.lists(_RECORD, max_size=40)


@FAST
@given(_RECORDS)
def test_confusion_matches_its_definition(records):
    out = confusion(records)
    mechs = {k[5:] for r in records for k in r if k.startswith("pred_")}
    defects = {r["true"] for r in records} - {"good"}
    assert set(out) == mechs
    for m in mechs:
        assert set(out[m]) == defects
        scored = [r for r in records if r.get(f"pred_{m}") is not None]
        for d in defects:
            c = out[m][d]
            assert set(c) == {"tp", "fp", "tn", "fn"}
            assert all(type(v) is int and v >= 0 for v in c.values())
            assert c["tp"] + c["fp"] + c["tn"] + c["fn"] == len(scored)
            assert c["tp"] + c["fn"] == sum(r["true"] == d for r in scored)
            assert c["tp"] + c["fp"] == sum(r[f"pred_{m}"] == d for r in scored)
            assert c["tp"] == sum(r["true"] == d == r[f"pred_{m}"] for r in scored)


@FAST
@given(_RECORDS, st.randoms(use_true_random=False))
def test_confusion_ignores_record_order_and_does_not_mutate(records, rnd):
    snapshot = [dict(r) for r in records]
    shuffled = list(records)
    rnd.shuffle(shuffled)
    assert confusion(shuffled) == confusion(records)
    assert records == snapshot


@FAST
@given(_RECORDS)
def test_confusion_is_additive_over_a_split(records):
    """Counting two halves separately and adding them gives the whole, for every column the
    whole has (a half without a label simply has no column for it)."""
    cut = len(records) // 2
    a, b, whole = confusion(records[:cut]), confusion(records[cut:]), confusion(records)
    zero = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for m, cols in whole.items():
        for d, c in cols.items():
            ca = a.get(m, {}).get(d)
            cb = b.get(m, {}).get(d)
            # A half that lacks column d still saw its records; recount them as negatives.
            ca = ca or _negatives(records[:cut], m, d, zero)
            cb = cb or _negatives(records[cut:], m, d, zero)
            assert c == {k: ca[k] + cb[k] for k in zero}


def _negatives(records, m, d, zero):
    out = dict(zero)
    for r in records:
        p = r.get(f"pred_{m}")
        if p is None:
            continue
        out["fp" if p == d else "tn"] += 1
    return out


def test_confusion_of_nothing_is_empty():
    assert confusion([]) == {}
    assert confusion([{"true": "good"}]) == {}
    assert confusion([{"true": "good", "pred_clip": "good"}]) == {"clip": {}}


# --- _runid: accepted exactly when it names one file in RESULTS_DIR --------------------------


@FAST
@given(st.text(max_size=300))
def test_runid_accepts_exactly_what_names_one_file_in_the_results_dir(tmp_path_factory, value):
    d = tmp_path_factory.mktemp("results")
    try:
        got = probe._runid(value)
    except argparse.ArgumentTypeError:
        bad = (
            "/" in value
            or "\0" in value
            or any(0xD800 <= ord(ch) <= 0xDFFF for ch in value)
            or len(f"probe_results_{value}.csv".encode("utf-8", "surrogatepass")) > 255
        )
        assert bad, value
        return
    assert got == value
    for ext in ("md", "csv"):
        p = d / f"probe_results_{got}.{ext}"
        assert p.parent == d
        p.write_text(f"run `{got}`", encoding="utf-8")
    assert len(list(d.iterdir())) == 2


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("latest", True),
        ("", True),
        (".", True),  # "probe_results_..md" is a plain file name
        ("..", True),
        ("a/b", False),
        ("/abs", False),
        ("a\0b", False),
        ("x" * 237, True),  # 14 + 237 + 4 = 255 bytes exactly
        ("x" * 238, False),
        ("é" * 118, True),  # 236 bytes of UTF-8
        ("é" * 119, False),
        ("\udcff", False),
    ],
)
def test_runid_table(value, ok):
    if ok:
        assert probe._runid(value) == value
    else:
        with pytest.raises(argparse.ArgumentTypeError):
            probe._runid(value)


# --- thresholds at their exact boundary ---------------------------------------------------


@pytest.mark.parametrize(
    ("score", "pred"),
    [
        (probe.SPECIES_REP_MIN, "right_species"),
        (0.5000001, "right_species"),
        (0.4999999, "wrong_species"),
        (0.0, "wrong_species"),
        (1.0, "right_species"),
    ],
)
def test_render_threshold_boundary(monkeypatch, score, pred):
    monkeypatch.setattr("app.species_id.species_rep_score", lambda *a, **k: score)
    item = {"taxon": "Rosa canina", "common": "dog rose"}
    assert probe._render_preds(None, b"", item, [item]) == {"pred_bioclip": pred}


def _mat(tp, fp, fn, tn=0):
    return {"bioclip": {"wrong_species": {"tp": tp, "fp": fp, "tn": tn, "fn": fn}}}


@pytest.mark.parametrize(
    ("tp", "fp", "fn", "line"),
    [
        (7, 3, 3, "precision=0.70 recall=0.70 -> GO"),
        (7, 3, 4, "precision=0.70 recall=0.64 -> NO-GO"),
        (7, 4, 3, "precision=0.64 recall=0.70 -> NO-GO"),
        (1, 0, 0, "precision=1.00 recall=1.00 -> GO"),
        (0, 0, 1, "precision=0.00 recall=0.00 -> NO-GO"),
        (0, 2, 0, "precision=0.00 recall=0.00 -> NO-GO"),
    ],
)
def test_go_bar_boundary(capsys, tp, fp, fn, line):
    probe._print_decision_table({}, _mat(tp, fp, fn))
    assert capsys.readouterr().out == (
        f"\n=== Decision table ===\n  render species-separation (#3): {line}\n"
    )


def test_in_domain_pick_prefers_the_higher_f1_and_keeps_the_first_on_a_tie(capsys):
    def c(tp, fp, fn):
        return {"tp": tp, "fp": fp, "tn": 0, "fn": fn}

    photo = {
        "bioclip": {"fruit_only": c(1, 1, 1), "poor_exemplar": c(2, 0, 0)},
        "clip": {"fruit_only": c(2, 0, 0), "poor_exemplar": c(2, 0, 0)},
        "vlm": {"fruit_only": c(0, 0, 2)},
    }
    probe._print_decision_table(photo, {})
    assert capsys.readouterr().out.splitlines()[2:] == [
        "  in-domain defect='fruit_only': chosen mechanism='clip' (f1=1.00)",
        "  in-domain defect='poor_exemplar': chosen mechanism='bioclip' (f1=1.00)",
        "  render species-separation (#3): NO DATA (no wrong_species render items labeled)",
    ]


# --- _common_for -----------------------------------------------------------------------------


_TAXA = st.sampled_from(["Rosa canina", "Malus domestica", "Nullus nullus", "ü taxon"])


@FAST
@given(
    _TAXA,
    st.lists(
        st.fixed_dictionaries(
            {"taxon": _TAXA}, optional={"common": st.sampled_from(["", "apple", "rose", "ü"])}
        ),
        max_size=6,
    ),
)
def test_common_for_takes_the_first_labelled_common_name(taxon, items):
    registry = {"Malus domestica": "registry apple"}
    named = [it["common"] for it in items if it["taxon"] == taxon and it.get("common")]
    want = named[0] if named else registry.get(taxon, taxon)
    with mock.patch("app.commission.SPECIES_COMMON", registry):
        assert probe._common_for(taxon, items) == want


def test_common_for_without_the_registry_falls_back_to_the_taxon(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "app.commission", None)  # import raises ImportError
    assert probe._common_for("Malus domestica", []) == "Malus domestica"


# --- _md_cell ---------------------------------------------------------------------------------


@FAST
@given(st.text(max_size=80))
def test_md_cell_is_one_line_with_every_pipe_escaped(text):
    cell = probe._md_cell(text)
    assert "\n" not in cell and "\r" not in cell
    assert cell.count("|") == cell.count("\\|") == text.count("|")
    assert cell == cell.strip()
