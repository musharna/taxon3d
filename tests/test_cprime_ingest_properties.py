# tests/test_cprime_ingest_properties.py
"""Property tests for the Study C′ ingest: what must hold for ANY rater files and sample.

Derandomized, as in tests/test_property_fuzz.py, so a failure reproduces on every run."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scripts.paper.cprime_ingest import (
    CODES,
    GO_FN,
    GO_PPV,
    NOVEL,
    adjudicate,
    estimate,
    go_no_go,
    human_inadmissible,
    read_labels,
    render_markdown,
)
from scripts.paper.cprime_strata import STRATA, plan_sample

SETTINGS = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

# Item ids: printable, no surrounding whitespace (the reader strips it), never empty.
_ids = st.text(
    alphabet=st.characters(codec="utf-8", exclude_categories=("Cs", "Cc", "Zs", "Zl", "Zp")),
    min_size=1,
    max_size=8,
)
_code = st.sampled_from(CODES)
_rater = st.dictionaries(_ids, _code, max_size=12)


def _spelled(code: str, case: int, pad: str) -> str:
    """The same code as a person might type it: any case, padded with spaces or tabs."""
    word = (code, code.upper(), code.title())[case]
    return pad + word + pad


@SETTINGS
@given(
    labels=_rater,
    case=st.integers(0, 2),
    pad=st.sampled_from(["", " ", "\t", "  "]),
    bom=st.booleans(),
    data=st.data(),
)
def test_read_labels_round_trips_any_spelling(tmp_path_factory, labels, case, pad, bom, data):
    path: Path = tmp_path_factory.mktemp("lab") / "r.csv"
    rows = [
        {
            "anon_id": a,
            "taxon": "Zea mays",
            "sheet_file": f"{a}.png",
            "label": _spelled(c, case, pad),
            "note": "é",
        }
        for a, c in labels.items()
    ]
    # Repeat some rows verbatim: the same label twice is still one answer.
    rows += data.draw(st.lists(st.sampled_from(rows), max_size=3)) if rows else []
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=["anon_id", "taxon", "sheet_file", "label", "note"])
    w.writeheader()
    w.writerows(rows)
    path.write_bytes((("﻿" if bom else "") + buf.getvalue()).encode("utf-8"))
    assert read_labels(path) == labels


@SETTINGS
@given(r1=_rater, r2=_rater, r3=st.one_of(st.none(), _rater))
def test_adjudicate_invariants(r1, r2, r3):
    final = adjudicate(r1, r2, r3)
    assert set(final) == set(r1) | set(r2)
    for a, f in final.items():
        if a in r1 and r1[a] == r2.get(a):
            assert f == {"label": r1[a], "source": "agree"}
        elif r3 and a in r3:
            assert f == {"label": r3[a], "source": "adjudicated"}
        else:
            assert f == {"label": "unresolved", "source": "unresolved"}
    # Which rater is called 1 and which 2 never changes the outcome.
    assert adjudicate(r2, r1, r3) == final


def test_human_inadmissible_is_total_over_the_codes():
    assert {c: human_inadmissible(c) for c in CODES} == {
        "ok": False,
        "multiple": True,
        "sub_part": True,
        "not_the_organism": True,
        "indeterminate": None,
    }
    assert human_inadmissible("unresolved") is None


# A sample as cprime_export draws it: any frame, any targets, inclusion probs at 6 decimals.
@st.composite
def _sample(draw):
    frame = {s: draw(st.integers(0, 60)) for s in STRATA}
    targets = {s: draw(st.integers(0, 40)) for s in STRATA}
    pops, task_of, nxt = {}, {}, 1
    for s in STRATA:
        pops[s] = list(range(nxt, nxt + frame[s]))
        for o in pops[s]:
            task_of[o] = o % draw(st.integers(1, 5))
        nxt += frame[s]
    rows = plan_sample(pops, targets, task_of=task_of, seed=draw(st.integers(0, 2**16)))
    man = [
        {
            "anon_id": f"c{i + 1:03d}",
            "stratum": r["stratum"],
            "inclusion_prob": f"{r['inclusion_prob']:.6f}",
            "set": "main",
        }
        for i, r in enumerate(rows)
    ]
    man += [
        {
            "anon_id": f"k{i:03d}",
            "stratum": "admitted",
            "inclusion_prob": "0.000000",
            "set": "calibration",
        }
        for i in range(draw(st.integers(0, 3)))
    ]
    ids = [m["anon_id"] for m in man]
    # Each rater labels any subset; a label may be absent (not yet returned).
    lab = st.dictionaries(st.sampled_from(ids), _code) if ids else st.just({})
    return frame, targets, man, draw(lab), draw(lab), draw(st.one_of(st.none(), lab))


def _in_unit(x):
    return x is None or (0.0 <= x <= 1.0 and not math.isnan(x))


@SETTINGS
@given(sample=_sample())
def test_estimate_invariants(sample):
    frame, targets, man, r1, r2, r3 = sample
    final = adjudicate(r1, r2, r3)
    res = estimate(man, final, r1, r2, r3)
    main = [m for m in man if m["set"] == "main"]

    # Every main item is accounted for exactly once.
    labelled = sum(d["labelled"] for d in res["per_stratum"].values())
    assert res["n_main"] == len(main)
    assert res["n_calibration"] == len(man) - len(main)
    assert res["n_unresolved"] + res["n_indeterminate"] + labelled == len(main)

    for s, d in res["per_stratum"].items():
        assert d["sampled"] == sum(m["stratum"] == s for m in main)
        assert 0 <= d["inadmissible"] <= d["labelled"] <= d["sampled"]
        # The population estimate recovers the frame it was drawn from.
        drawn = min(frame[s], targets[s])
        assert d["population_est"] == (None if s == "admitted" else (frame[s] if drawn else 0))
        if d["labelled"]:
            lo, hi = d["ppv_ci"]
            assert d["ppv"] == d["inadmissible"] / d["labelled"]
            assert 0.0 <= lo <= d["ppv"] + 1e-12 and d["ppv"] - 1e-12 <= hi <= 1.0
        else:
            assert d["ppv"] is None and d["ppv_ci"] is None

    nov = res["novel_ppv"]
    assert nov["n"] == sum(res["per_stratum"][s]["labelled"] for s in NOVEL)
    assert nov["k"] == sum(res["per_stratum"][s]["inadmissible"] for s in NOVEL)
    adm = res["admitted_fn"]
    assert (adm["k"], adm["n"]) == (
        res["per_stratum"]["admitted"]["inadmissible"],
        res["per_stratum"]["admitted"]["labelled"],
    )
    assert all(_in_unit(v) for v in res["weighted"].values())
    ag = res["agreement"]
    assert _in_unit(ag["raw"])
    assert ag["alpha_all3"] is None or r3

    # The decision is exactly the preregistered rule.
    if res["n_unresolved"]:
        assert res["go"] is False
    elif nov["ppv"] is None or adm["rate"] is None:
        assert res["go"] is False
    else:
        assert res["go"] == (nov["ppv"] >= GO_PPV and adm["rate"] < GO_FN)
    assert res["go_reason"] == go_no_go(res)[1]

    md = render_markdown(res)
    assert md.endswith(f"**Go/no-go:** {res['go_reason']}\n")
    assert all(f"| {s} | " in md for s in STRATA)


@SETTINGS
@given(
    ppv=st.one_of(st.none(), st.floats(0, 1)),
    fn=st.one_of(st.none(), st.floats(0, 1)),
    unresolved=st.integers(0, 3),
)
def test_go_no_go_is_the_registered_rule(ppv, fn, unresolved):
    go, reason = go_no_go(
        {"novel_ppv": {"ppv": ppv}, "admitted_fn": {"rate": fn}, "n_unresolved": unresolved}
    )
    expect = not unresolved and ppv is not None and fn is not None and ppv >= GO_PPV and fn < GO_FN
    assert go is expect
    assert reason.startswith("GO:") is expect
