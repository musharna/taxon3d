"""Feasibility probe: which mechanism (generic-CLIP zero-shot, BioCLIP, completeness-VLM) best
detects each reference-image defect (fruit_only, wrong_species, poor_exemplar) — across
IN-DOMAIN real photos and OUT-OF-DOMAIN 3D-render sheets.

Reads a hand-labeled manifest (docs/superpowers/probe_labels.json), runs the applicable
mechanisms per item, aggregates a per-(mechanism, defect) confusion matrix via the pure
`confusion()` function, writes a markdown + CSV report, and prints a decision table:

  - in-domain (photo) defects: which mechanism (clip / bioclip / vlm) wins per defect.
  - render species-separation GO/NO-GO for Component #3 (wrong_species-on-renders revival):
    read off the "wrong_species" row of the bioclip confusion matrix over RENDER items only
    (see MECHANISM DESIGN below) — a strong precision+recall there is a GO for building the
    render-based wrong-species detector; weak/near-chance is a NO-GO (component stays dead, per
    the plan's Global Constraints / Task 5).

MECHANISM DESIGN (main() runs only on a GPU with the paid VLM; its tests replace both):

  photo-domain items run THREE mechanisms:
    - pred_clip:    generic OpenCLIP 2-way zero-shot, COMPOSITION framing ("whole organism" vs
                    "a close-up of only a single isolated fruit/organ") -> {"good","fruit_only"}.
                    Structurally cannot predict wrong_species/poor_exemplar (always FN there) —
                    that is itself the probe's point: composition-only signal is fruit_only-scoped.
    - pred_bioclip: BioCLIP `species_rep_score` (does this read as a clear, identifiable photo
                    of the CLAIMED species?), thresholded at this module's `SPECIES_REP_MIN`.
                    Below threshold -> "poor_exemplar" (BioCLIP has one scalar signal — it cannot
                    itself distinguish "wrong species" from "genuinely bad photo"; both count as
                    poor_exemplar predictions, which the confusion matrix will expose as noisy
                    FP/FN on the OTHER photo defects if BioCLIP is in fact conflating them).
    - pred_vlm:     `reference_qa.assess_organ_coverage` (completeness-VLM reused with a
                    photo-framed prompt) -> "fruit_only" iff `fruit_only is True`, else "good".
                    `fruit_only is None` (single-required-organ body plans: fungi/gourd — see
                    app/reference_qa.py) is treated as "good" (undetermined defers to CLIP, per
                    reference_qa's documented behavior).

  render-domain items run ONE mechanism (pred_bioclip only — this domain-shift check is the
  entire point of the render arm):
    - `claimed` = item["shown_as"] if present and not null else item["taxon"] (a
      "right_species" item has no shown_as: its claim IS the truth, so the test becomes a
      specificity/no-false-alarm check).
    - `species_rep_score(bioclip_bundle, png, common=<claimed's common name>, taxon=claimed)`,
      thresholded at SPECIES_REP_MIN -> "right_species" (render visually matches its claim) or
      "wrong_species" (render does NOT match its claim — a mismatch was detected).
    - This reuses the already-shipped, Task-1-tested `species_rep_score` directly rather than
      inventing a new true-vs-foil zero-shot pair.

Each domain's decision rows are computed from that domain's items alone: photo BioCLIP can
never predict wrong_species, so a combined matrix would count every photo labelled
wrong_species as a render-arm FN, and render TPs as an in-domain photo result. The written
report keeps the combined per-mechanism matrix.

One item that cannot be read or scored (missing asset, VLM error, a manifest record missing a
field) is that item's failure: it is named on stderr, left out of the matrix, listed under
"Items that failed" in the markdown report, and the run exits 1 once the reports are written.
`--runid` is checked before any model loads, since it only becomes a file name at the end.

No DB access (read-only over labeled asset files). Any Anthropic client is constructed lazily
inside main() (never at import time) so importing this module for `confusion()` stays cheap for
the unit test."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.organ_inventory import inventory_for  # noqa: E402
from app.storage import get_storage  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "docs" / "superpowers"

# The binary species-representativeness gate (`reference_qa.SPECIES_REP_MIN`) was retired at
# e2982b9 in favour of the multi-class `species_matches`; this probe is the study that compared
# the mechanisms, so it keeps the retired threshold locally rather than importing a name that
# no longer exists. Value unchanged from the gate (probe-tuned, Task 5).
SPECIES_REP_MIN = 0.5
LABELS_PATH = RESULTS_DIR / "probe_labels.json"

# Composition zero-shot labels (generic CLIP): whole-organism vs isolated-organ close-up.
_COMPOSITION_LABELS = {
    "good": "a clear photograph of the entire living organism, whole body visible",
    "fruit_only": (
        "a close-up photograph showing only a single detached fruit, pod, cap, or isolated "
        "reproductive organ, with no vegetative body visible"
    ),
}


def confusion(records: list[dict]) -> dict:
    """Pure aggregation: for each (mechanism, defect) pair, one-vs-rest TP/FP/TN/FN counts.

    `records` is a list of dicts each carrying a `"true"` label and zero or more `"pred_<mech>"`
    keys (a record missing a given mechanism's key is excluded from that mechanism's counts —
    this is how photo-only mechanisms and render-only mechanisms coexist in one dataset).
    `mechs` and `defects` are both derived from the data, not hardcoded, so this generalizes to
    however many mechanisms/labels a given probe run actually exercises. "good" is the sole
    non-defect sentinel (render domain's non-defect label is "right_species", which therefore
    appears as its own one-vs-rest column too — read its row directly for the GO/NO-GO call).
    """
    out = {}
    mechs = sorted({k[5:] for r in records for k in r if k.startswith("pred_")})
    defects = sorted({r["true"] for r in records if r["true"] != "good"})
    for m in mechs:
        out[m] = {}
        for d in defects:
            tp = fp = tn = fn = 0
            for r in records:
                pred = r.get(f"pred_{m}")
                if pred is None:
                    continue
                actual_pos, pred_pos = (r["true"] == d), (pred == d)
                tp += actual_pos and pred_pos
                fp += (not actual_pos) and pred_pos
                fn += actual_pos and (not pred_pos)
                tn += (not actual_pos) and (not pred_pos)
            out[m][d] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
    return out


def _common_for(taxon: str, items: list[dict]) -> str:
    """Best-effort common name for a taxon that may only appear as a `shown_as` foil (no
    dedicated `common` field of its own) — reuse another labeled item's common name if one
    names the same taxon, else fall back to the SPECIES_COMMON registry, else the taxon itself."""
    for it in items:
        if it.get("taxon") == taxon and it.get("common"):
            return it["common"]
    try:
        from app.commission import SPECIES_COMMON

        if taxon in SPECIES_COMMON:
            return SPECIES_COMMON[taxon]
    except ImportError:
        pass
    return taxon


def _photo_preds(clip_bundle, bioclip_bundle, client, png: bytes, item: dict) -> dict:
    from app import species_id
    from app.reference_qa import assess_organ_coverage

    preds = {}

    labels = list(_COMPOSITION_LABELS.values())
    key_by_text = {v: k for k, v in _COMPOSITION_LABELS.items()}
    probs = species_id.zero_shot(clip_bundle, png, labels)
    winner = max(probs, key=probs.get)
    preds["pred_clip"] = key_by_text[winner]

    score = species_id.species_rep_score(
        bioclip_bundle, png, common=item["common"], taxon=item["taxon"]
    )
    preds["pred_bioclip"] = "good" if score >= SPECIES_REP_MIN else "poor_exemplar"

    inv = inventory_for(item["taxon"])
    if inv is None:
        print(
            f"WARN: no organ_inventory for taxon={item['taxon']!r} ({item['path']}) — skipping vlm"
        )
    else:
        res = assess_organ_coverage(client, png, inventory=inv)
        preds["pred_vlm"] = "fruit_only" if res["fruit_only"] is True else "good"

    return preds


def _render_preds(bioclip_bundle, png: bytes, item: dict, all_items: list[dict]) -> dict:
    from app.species_id import species_rep_score

    # JSON null means "not shown as anything else", exactly like an absent key.
    shown_as = item.get("shown_as")
    claimed = item["taxon"] if shown_as is None else shown_as
    claimed_common = _common_for(claimed, all_items)
    score = species_rep_score(bioclip_bundle, png, common=claimed_common, taxon=claimed)
    pred = "right_species" if score >= SPECIES_REP_MIN else "wrong_species"
    return {"pred_bioclip": pred}


def _load_items() -> list[dict]:
    return json.loads(LABELS_PATH.read_text())


_REPORT_PREFIX = "probe_results_"
_NAME_MAX = 255  # bytes in one path component on every filesystem the probe runs on


def _runid(value: str) -> str:
    """argparse type for --runid: it becomes part of ONE file name in RESULTS_DIR, and that file
    is only written after every item has been through the models and the paid VLM call."""
    if any(sep and sep in value for sep in (os.sep, os.altsep, "\0")):
        raise argparse.ArgumentTypeError(
            f"{value!r} must be a plain name: no path separator or NUL byte"
        )
    try:
        # The id is also written into the UTF-8 markdown report's title; bytes that are not
        # UTF-8 arrive from argv as lone surrogates, which that write cannot encode.
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise argparse.ArgumentTypeError(f"{value!r} is not valid UTF-8") from None
    longest = f"{_REPORT_PREFIX}{value}.csv"
    if len(longest.encode("utf-8")) > _NAME_MAX:
        raise argparse.ArgumentTypeError(
            f"{value!r} is too long: {longest!r} would exceed {_NAME_MAX} bytes"
        )
    return value


def _item_label(item, index: int) -> tuple[str, str]:
    """(name for the report table, name for the stderr line) of a manifest record: its path if
    it has one, else its position in the manifest."""
    path = item.get("path") if isinstance(item, dict) else None
    if isinstance(path, str) and path:
        return path, repr(path)
    return f"#{index}", f"#{index}"


def _md_cell(text: str) -> str:
    """One markdown table cell: an exception message may carry a `|` or a newline."""
    return " ".join(text.split()).replace("|", "\\|")


def _write_reports(
    records: list[dict], mat: dict, runid: str, failures: list[tuple[str, str]] = ()
) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = RESULTS_DIR / f"{_REPORT_PREFIX}{runid}.md"
    csv_path = RESULTS_DIR / f"{_REPORT_PREFIX}{runid}.csv"

    lines = [
        f"# CLIP/BioCLIP feasibility probe — run `{runid}`",
        "",
        f"{len(records)} labeled items.",
        "",
    ]
    for mech in sorted(mat):
        lines.append(f"## Mechanism: {mech}")
        lines.append("")
        lines.append("| defect | tp | fp | tn | fn | precision | recall |")
        lines.append("|---|---|---|---|---|---|---|")
        for defect in sorted(mat[mech]):
            c = mat[mech][defect]
            prec = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else float("nan")
            rec = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else float("nan")
            lines.append(
                f"| {defect} | {c['tp']} | {c['fp']} | {c['tn']} | {c['fn']} | {prec:.2f} | {rec:.2f} |"
            )
        lines.append("")
    if failures:
        lines += ["## Items that failed", "", "| item | error |", "|---|---|"]
        lines += [f"| {_md_cell(name)} | {_md_cell(err)} |" for name, err in failures]
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mechanism", "defect", "tp", "fp", "tn", "fn"])
        for mech in sorted(mat):
            for defect in sorted(mat[mech]):
                c = mat[mech][defect]
                w.writerow([mech, defect, c["tp"], c["fp"], c["tn"], c["fn"]])

    return md_path, csv_path


def _print_decision_table(photo_mat: dict, render_mat: dict) -> None:
    """`photo_mat` / `render_mat` are `confusion()` over that domain's records ONLY: a combined
    matrix scores the render GO/NO-GO with photo items, which photo BioCLIP can never call
    wrong_species, and the in-domain rows with render TPs."""
    print("\n=== Decision table ===")
    mat = photo_mat
    photo_defects = {"fruit_only", "wrong_species", "poor_exemplar"} & {
        d for mech in mat for d in mat[mech]
    }
    for defect in sorted(photo_defects):
        best_mech, best_f1 = None, -1.0
        for mech in mat:
            c = mat[mech].get(defect)
            if c is None:
                continue
            prec = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
            rec = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            if f1 > best_f1:
                best_mech, best_f1 = mech, f1
        print(f"  in-domain defect={defect!r}: chosen mechanism={best_mech!r} (f1={best_f1:.2f})")

    wrong = render_mat.get("bioclip", {}).get("wrong_species")
    if wrong is None:
        print("  render species-separation (#3): NO DATA (no wrong_species render items labeled)")
    else:
        prec = wrong["tp"] / (wrong["tp"] + wrong["fp"]) if (wrong["tp"] + wrong["fp"]) else 0.0
        rec = wrong["tp"] / (wrong["tp"] + wrong["fn"]) if (wrong["tp"] + wrong["fn"]) else 0.0
        go = prec >= 0.7 and rec >= 0.7
        print(
            f"  render species-separation (#3): precision={prec:.2f} recall={rec:.2f} -> "
            f"{'GO' if go else 'NO-GO'}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runid", default="latest", type=_runid, help="suffix for output report filenames"
    )
    args = ap.parse_args()

    items = _load_items()
    store = get_storage()

    from app import species_id

    if not species_id.available():
        print("ERROR: open_clip not installed — cannot run the probe.", file=sys.stderr)
        return 1

    clip_bundle = species_id.load_model("clip")
    bioclip_bundle = species_id.load_model("bioclip")

    client = None
    if any(isinstance(it, dict) and it.get("domain") == "photo" for it in items):
        from app.llm import anthropic_client

        client = anthropic_client()

    records = []
    failures: list[tuple[str, str]] = []
    for i, item in enumerate(items):
        # One item's missing asset, VLM error or malformed record is that item's failure: it is
        # named and left out, and the run (already paid for up to here) still writes its report.
        try:
            png = store.read(item["path"])
            domain = item.get("domain")
            rec = {"true": item["label"], "path": item["path"], "domain": domain}
            if domain == "photo":
                rec.update(_photo_preds(clip_bundle, bioclip_bundle, client, png, item))
            elif domain == "render":
                rec.update(_render_preds(bioclip_bundle, png, item, items))
            else:
                print(f"WARN: unknown domain {domain!r} for {item['path']} — skipped")
                continue
        except Exception as e:  # scoped to this item: named here, listed in the report, exit 1
            name, shown = _item_label(item, i)
            err = f"{type(e).__name__}: {e}"
            print(f"ERROR: item {shown} failed ({err}) — left out of the matrix", file=sys.stderr)
            failures.append((name, err))
            continue
        records.append(rec)

    mat = confusion(records)
    md_path, csv_path = _write_reports(records, mat, args.runid, failures)
    print(f"Wrote {md_path}")
    print(f"Wrote {csv_path}")
    _print_decision_table(
        confusion([r for r in records if r["domain"] == "photo"]),
        confusion([r for r in records if r["domain"] == "render"]),
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
