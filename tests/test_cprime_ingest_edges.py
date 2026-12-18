# tests/test_cprime_ingest_edges.py
"""Edge inputs to the Study C′ ingest: rater CSVs as spreadsheets really save them, the
population estimate on the registered frame, the --structural override's scope, and the CLI.

Each regression test sits beside a positive control that the valid path still reads."""

from __future__ import annotations

import csv
import gc
import json
import sqlite3
import sys
import warnings
from pathlib import Path

import pytest

from scripts.paper import cprime_ingest
from scripts.paper.cprime_ingest import (
    adjudicate,
    estimate,
    go_no_go,
    read_labels,
    render_markdown,
)
from scripts.paper.cprime_strata import FRAME_SIZES, STRATA, TARGETS, plan_sample

HEADER = "anon_id,taxon,sheet_file,label,note\n"


def _write(path: Path, text: str, *, bom: bool = False) -> Path:
    path.write_bytes((("﻿" if bom else "") + text).encode("utf-8"))
    return path


# --- read_labels ---------------------------------------------------------------------------


def test_read_labels_reads_a_utf8_bom_file(tmp_path):
    # Excel's "CSV UTF-8" and Google Sheets' export on Windows both start the file with a BOM,
    # which csv glues onto the first header name: the old reader raised KeyError: 'anon_id'.
    p = _write(
        tmp_path / "r1.csv", HEADER + "c001,x,c001.png,ok,\nc002,y,c002.png,MULTIPLE,\n", bom=True
    )
    assert read_labels(p) == {"c001": "ok", "c002": "multiple"}


def test_read_labels_reads_the_same_file_without_a_bom(tmp_path):
    p = _write(tmp_path / "r1.csv", HEADER + "c001,x,c001.png,ok,\nc002,y,c002.png,MULTIPLE,\n")
    assert read_labels(p) == {"c001": "ok", "c002": "multiple"}


def test_read_labels_reads_utf8_notes_and_taxa(tmp_path):
    p = _write(
        tmp_path / "r1.csv",
        HEADER + "c001,Mentha × piperita,c001.png, Sub_Part ,feuille découpée — 葉\n",
    )
    assert read_labels(p) == {"c001": "sub_part"}


def test_read_labels_refuses_two_different_labels_for_one_item(tmp_path):
    # Last-wins silently dropped one of the rater's two answers for c001.
    p = _write(tmp_path / "r1.csv", HEADER + "c001,x,a,ok,\nc002,x,b,ok,\nc001,x,a,multiple,\n")
    with pytest.raises(ValueError) as e:
        read_labels(p)
    assert str(e.value) == (
        f"{p}:4 anon_id=c001 has label 'multiple' but line 2 gave it 'ok'; one label per item"
    )


def test_read_labels_accepts_a_repeated_row_with_the_same_label(tmp_path):
    p = _write(tmp_path / "r1.csv", HEADER + "c001,x,a,ok,\nc001,x,a, OK ,\n")
    assert read_labels(p) == {"c001": "ok"}


def test_read_labels_refuses_a_label_with_no_item_id(tmp_path):
    # A label on a row whose id cell was cleared was stored under "" and never reached its item.
    p = _write(tmp_path / "r1.csv", HEADER + "c001,x,a,ok,\n,x,b,multiple,\n")
    with pytest.raises(ValueError) as e:
        read_labels(p)
    assert str(e.value) == f"{p}:3 has label 'multiple' but no anon_id"


def test_read_labels_strips_whitespace_around_the_item_id(tmp_path):
    # " c001" never matched the manifest's "c001", so the item read as unlabelled (unresolved).
    p = _write(tmp_path / "r1.csv", HEADER + " c001 ,x,a,ok,\nc002\t,x,b,multiple,\n")
    assert read_labels(p) == {"c001": "ok", "c002": "multiple"}


def test_read_labels_refuses_a_file_with_no_anon_id_column(tmp_path):
    p = _write(tmp_path / "r1.csv", "id,label\nc001,ok\n")
    with pytest.raises(ValueError) as e:
        read_labels(p)
    assert str(e.value) == f"{p}: header {['id', 'label']} lacks 'anon_id'"


def test_read_labels_refuses_a_file_with_no_label_column(tmp_path):
    p = _write(tmp_path / "r1.csv", "anon_id,lable\nc001,ok\n")
    with pytest.raises(ValueError) as e:
        read_labels(p)
    assert str(e.value) == f"{p}: header {['anon_id', 'lable']} lacks 'label'"


def test_read_labels_refuses_an_empty_file(tmp_path):
    # Zero bytes read as "this rater labelled nothing" and every item went unresolved.
    p = _write(tmp_path / "r1.csv", "")
    with pytest.raises(ValueError) as e:
        read_labels(p)
    assert str(e.value) == f"{p}: no header row"


def test_read_labels_header_only_file_is_an_empty_rater(tmp_path):
    # Rater 3 with no disagreements to settle returns a header and nothing else.
    assert read_labels(_write(tmp_path / "r3.csv", HEADER)) == {}


def test_read_labels_bad_code_names_the_line_and_item(tmp_path):
    p = _write(tmp_path / "r1.csv", HEADER + "c001,x,a,ok,\nc002,x,b,okay,\n")
    with pytest.raises(ValueError) as e:
        read_labels(p)
    assert str(e.value) == (
        f"{p}:3 anon_id=c002 has label 'okay'; allowed "
        "('ok', 'multiple', 'sub_part', 'not_the_organism', 'indeterminate')"
    )


# --- population estimate on the registered frame ---------------------------------------------


def _frame_manifest(frame: dict[str, int], targets: dict[str, int], seed: int = 20260905):
    pops, task_of, nxt = {}, {}, 1
    for s in STRATA:
        pops[s] = list(range(nxt, nxt + frame.get(s, 0)))
        for o in pops[s]:
            task_of[o] = o % 11
        nxt += frame.get(s, 0)
    rows = plan_sample(pops, targets, task_of=task_of, seed=seed)
    return [
        {
            "anon_id": f"c{i + 1:03d}",
            "stratum": r["stratum"],
            "inclusion_prob": f"{r['inclusion_prob']:.6f}",  # exactly as cprime_export writes it
            "set": "main",
        }
        for i, r in enumerate(rows)
    ]


def test_population_estimate_matches_the_registered_frame():
    # sem_also_completeness draws 30 of 91 and sem_only_other 13 of 18: 1/p is not a whole
    # number, and round(1/p) * sampled reported 90 and 13.
    man = _frame_manifest(FRAME_SIZES, TARGETS)
    labels = {m["anon_id"]: "ok" for m in man}
    res = estimate(man, adjudicate(labels, labels, None), labels, labels)
    assert {s: d["population_est"] for s, d in res["per_stratum"].items()} == {
        "struct_degenerate_bbox": 1,
        "novel_multiple": 46,
        "novel_not_the_organism": 31,
        "novel_sub_part": 2,
        "sem_also_completeness": 91,
        "sem_only_other": 18,
        "admitted": None,
    }


def test_population_estimate_of_a_whole_number_weight_is_unchanged():
    man = [
        {
            "anon_id": f"c{i:03d}",
            "stratum": "novel_multiple",
            "inclusion_prob": "0.250000",
            "set": "main",
        }
        for i in range(5)
    ]
    labels = {m["anon_id"]: "multiple" for m in man}
    res = estimate(man, adjudicate(labels, labels, None), labels, labels)
    assert res["per_stratum"]["novel_multiple"]["population_est"] == 20
    assert res["per_stratum"]["novel_sub_part"]["population_est"] == 0


# --- --structural scope ----------------------------------------------------------------------


def _man_rows():
    return [
        {
            "anon_id": "c001",
            "stratum": "struct_degenerate_bbox",
            "inclusion_prob": "1.0",
            "set": "main",
        },
        {"anon_id": "c002", "stratum": "novel_multiple", "inclusion_prob": "1.0", "set": "main"},
        {"anon_id": "c003", "stratum": "admitted", "inclusion_prob": "0.5", "set": "main"},
        {
            "anon_id": "c004",
            "stratum": "struct_degenerate_bbox",
            "inclusion_prob": "0.0",
            "set": "calibration",
        },
    ]


def test_structural_labels_override_only_struct_items():
    # The flag's help: "labels for struct_* items; override r1/r2/r3 there". Every id in the file
    # used to override, so passing the 40-item sensitivity sheet's labels rewrote 40 consensus labels.
    final = {
        "c001": {"label": "unresolved", "source": "unresolved"},
        "c002": {"label": "multiple", "source": "agree"},
        "c003": {"label": "ok", "source": "agree"},
    }
    ignored = cprime_ingest.apply_structural(
        final,
        {"c999": "ok", "c001": "ok", "c004": "ok", "c002": "ok", "c003": "sub_part"},
        _man_rows(),
    )
    assert ignored == ["c002", "c003", "c004", "c999"]
    assert final == {
        "c001": {"label": "ok", "source": "structural_rater"},
        "c002": {"label": "multiple", "source": "agree"},
        "c003": {"label": "ok", "source": "agree"},
    }


def test_structural_label_fills_a_struct_item_no_main_rater_labelled():
    final: dict[str, dict] = {}
    assert cprime_ingest.apply_structural(final, {"c001": "not_the_organism"}, _man_rows()) == []
    assert final == {"c001": {"label": "not_the_organism", "source": "structural_rater"}}


# --- CLI ---------------------------------------------------------------------------------------


def _csv_file(path: Path, fields: list[str], rows: list[dict]) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def _cli_dir(tmp_path: Path, novel_labels: list[str], admitted_labels: list[str]):
    man = [
        {
            "anon_id": "c001",
            "stratum": "struct_degenerate_bbox",
            "inclusion_prob": "1.000000",
            "set": "main",
        }
    ]
    for i, _ in enumerate(novel_labels):
        man.append(
            {
                "anon_id": f"n{i:03d}",
                "stratum": "novel_multiple",
                "inclusion_prob": "1.000000",
                "set": "main",
            }
        )
    for i, _ in enumerate(admitted_labels):
        man.append(
            {
                "anon_id": f"a{i:03d}",
                "stratum": "admitted",
                "inclusion_prob": "0.500000",
                "set": "main",
            }
        )
    man.append(
        {
            "anon_id": "k001",
            "stratum": "admitted",
            "inclusion_prob": "0.000000",
            "set": "calibration",
        }
    )
    _csv_file(tmp_path / "manifest.csv", ["anon_id", "stratum", "inclusion_prob", "set"], man)
    rows = [{"anon_id": "c001", "label": "ok"}]
    rows += [{"anon_id": f"n{i:03d}", "label": lab} for i, lab in enumerate(novel_labels)]
    rows += [{"anon_id": f"a{i:03d}", "label": lab} for i, lab in enumerate(admitted_labels)]
    r1 = _csv_file(tmp_path / "r1.csv", ["anon_id", "label"], rows)
    r2 = _csv_file(tmp_path / "r2.csv", ["anon_id", "label"], rows)
    return r1, r2


def _run_main(monkeypatch, argv: list[str]) -> int:
    monkeypatch.setattr(sys, "argv", ["cprime_ingest.py", *argv])
    return cprime_ingest.main()


def test_main_go_writes_both_files_and_exits_zero(tmp_path, monkeypatch, capsys):
    r1, r2 = _cli_dir(tmp_path, ["multiple"] * 9 + ["ok"], ["ok"] * 10)
    code = _run_main(monkeypatch, ["--dir", str(tmp_path), "--r1", str(r1), "--r2", str(r2)])
    out = capsys.readouterr()
    assert code == 0
    assert out.out == "GO: novel PPV 0.900 >= 0.8 and admitted FN 0.000 < 0.1\n"
    assert out.err == ""
    res = json.loads((tmp_path / "results.json").read_text())
    assert res["go"] is True and res["n_main"] == 21 and res["n_calibration"] == 1
    assert res["structural_ignored"] == []
    assert (tmp_path / "results.md").read_text() == render_markdown(
        {k: v for k, v in res.items() if k != "structural_ignored"}
    )


def test_main_no_go_exits_one(tmp_path, monkeypatch, capsys):
    r1, r2 = _cli_dir(tmp_path, ["multiple"] * 5 + ["ok"] * 5, ["ok"] * 10)
    code = _run_main(monkeypatch, ["--dir", str(tmp_path), "--r1", str(r1), "--r2", str(r2)])
    assert code == 1
    assert capsys.readouterr().out == "NO-GO: novel PPV 0.500 < 0.8 and admitted FN 0.000 < 0.1\n"


def test_main_structural_overrides_struct_items_and_reports_the_rest(tmp_path, monkeypatch, capsys):
    r1, r2 = _cli_dir(tmp_path, ["multiple"] * 10, ["ok"] * 10)
    s = _csv_file(
        tmp_path / "struct.csv",
        ["anon_id", "label"],
        [{"anon_id": "c001", "label": "sub_part"}, {"anon_id": "n000", "label": "ok"}],
    )
    code = _run_main(
        monkeypatch,
        ["--dir", str(tmp_path), "--r1", str(r1), "--r2", str(r2), "--structural", str(s)],
    )
    out = capsys.readouterr()
    assert code == 0
    assert out.err == (
        "warning: --structural labels for 1 item(s) that are not struct_* main items were "
        "ignored: n000\n"
    )
    res = json.loads((tmp_path / "results.json").read_text())
    assert res["structural_ignored"] == ["n000"]
    assert res["per_stratum"]["struct_degenerate_bbox"]["inadmissible"] == 1
    assert res["novel_ppv"] == {"k": 10, "n": 10, "ppv": 1.0, "ci": res["novel_ppv"]["ci"]}


def test_main_with_rater_three_settles_disagreements(tmp_path, monkeypatch, capsys):
    r1, _ = _cli_dir(tmp_path, ["multiple"] * 10, ["ok"] * 10)
    rows = [dict(r) for r in csv.DictReader(open(r1, newline="", encoding="utf-8"))]
    rows[1]["label"] = "ok"  # rater 2 disagrees on n000
    r2 = _csv_file(tmp_path / "r2.csv", ["anon_id", "label"], rows)
    r3 = _csv_file(
        tmp_path / "r3.csv", ["anon_id", "label"], [{"anon_id": "n000", "label": "multiple"}]
    )
    args = ["--dir", str(tmp_path), "--r1", str(r1), "--r2", str(r2)]
    assert _run_main(monkeypatch, args) == 1
    assert capsys.readouterr().out == "1 unresolved disagreement(s); adjudicate before deciding\n"
    assert _run_main(monkeypatch, [*args, "--r3", str(r3)]) == 0
    res = json.loads((tmp_path / "results.json").read_text())
    assert res["agreement"]["raw"] == pytest.approx(20 / 21)
    assert res["agreement"]["alpha_all3"] is not None


def _resource_warnings(fn) -> list[str]:
    """The ResourceWarnings raised while `fn` runs and its garbage is collected, and no others.

    Garbage left by earlier tests is collected first: a connection an earlier test leaked in a
    reference cycle is otherwise finalized by the collection below and blamed on `fn`."""
    gc.collect()  # garbage from earlier tests is not this run's
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        fn()
        gc.collect()
    return [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)]


def test_main_closes_the_manifest(tmp_path, monkeypatch, capsys):
    r1, r2 = _cli_dir(tmp_path, ["multiple"] * 10, ["ok"] * 10)
    argv = ["--dir", str(tmp_path), "--r1", str(r1), "--r2", str(r2)]
    assert _resource_warnings(lambda: _run_main(monkeypatch, argv)) == []


def test_the_leak_check_does_not_blame_garbage_left_before_it():
    """An earlier test's unclosed sqlite connection, still uncollected in a cycle, failed
    test_main_closes_the_manifest in CI although main() opens no database. Automatic collection
    is held off so the cycle is still there when the check starts, as it was in that run."""
    gc.disable()
    try:
        cycle = [sqlite3.connect(":memory:")]
        cycle.append(cycle)
        del cycle
        assert _resource_warnings(lambda: None) == []
    finally:
        gc.enable()


def test_the_leak_check_still_sees_a_leak_made_inside_it(tmp_path):
    """Positive control: a file opened and dropped inside the check is reported."""
    (tmp_path / "f.txt").write_text("x")
    leaked = _resource_warnings(lambda: open(tmp_path / "f.txt"))  # noqa: SIM115
    assert len(leaked) == 1 and leaked[0].startswith("unclosed file")


def test_go_no_go_names_missing_cells():
    res = {"novel_ppv": {"ppv": None}, "admitted_fn": {"rate": 0.0}, "n_unresolved": 0}
    assert go_no_go(res) == (False, "missing labels for the novel stratum or the admitted cell")


def test_main_structural_with_only_struct_items_warns_nothing(tmp_path, monkeypatch, capsys):
    r1, r2 = _cli_dir(tmp_path, ["multiple"] * 10, ["ok"] * 10)
    s = _csv_file(
        tmp_path / "struct.csv", ["anon_id", "label"], [{"anon_id": "c001", "label": "ok"}]
    )
    args = ["--dir", str(tmp_path), "--r1", str(r1), "--r2", str(r2), "--structural", str(s)]
    assert _run_main(monkeypatch, args) == 0
    assert capsys.readouterr().err == ""
    assert json.loads((tmp_path / "results.json").read_text())["structural_ignored"] == []
