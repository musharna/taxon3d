"""`scripts/probe_clip_bioclip.py` end to end, with every model and API call replaced.

`main()` loads two CLIP models, calls the Anthropic VLM once per photo item and reads every
labelled asset from storage, so a run costs GPU time and money. Here `species_id`,
`assess_organ_coverage`, `anthropic_client`, `inventory_for` and the storage backend are fakes
that read the scenario out of the item's bytes, and the reports go to `tmp_path`. Each test
compares the whole printed decision line or the whole written row, not a substring of it.
"""

from __future__ import annotations

import csv
import json
import sys

import pytest

import scripts.probe_clip_bioclip as probe

# Fake asset bytes are b"<clip winner>|<bioclip score>|<vlm fruit_only>", so one item's bytes say
# what every mechanism will predict for it.
_COMP = probe._COMPOSITION_LABELS


def _png(clip="good", score=0.9, fruit=False) -> bytes:
    return f"{clip}|{score}|{fruit}".encode()


class _Store:
    def __init__(self, blobs: dict[str, bytes], broken: dict[str, Exception] | None = None):
        self.blobs = blobs
        self.broken = broken or {}
        self.reads: list[str] = []

    def read(self, rel_path: str) -> bytes:
        self.reads.append(rel_path)
        if rel_path in self.broken:
            raise self.broken[rel_path]
        return self.blobs[rel_path]


class _Calls:
    def __init__(self):
        self.load_model: list[str] = []
        self.rep: list[dict] = []
        self.vlm: list[bytes] = []
        self.client = 0


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """Point the probe at `tmp_path` and replace every model, API and storage call."""
    from app import llm, reference_qa, species_id

    calls = _Calls()
    results = tmp_path / "results"
    monkeypatch.setattr(probe, "RESULTS_DIR", results)
    monkeypatch.setattr(probe, "LABELS_PATH", tmp_path / "labels.json")

    def zero_shot(bundle, png, labels):
        assert bundle == "bundle:clip"
        assert labels == list(_COMP.values())
        winner = _COMP[png.decode().split("|")[0]]
        return {lab: (0.8 if lab == winner else 0.2) for lab in labels}

    def species_rep_score(bundle, png, *, common, taxon):
        assert bundle == "bundle:bioclip"
        calls.rep.append({"common": common, "taxon": taxon})
        return float(png.decode().split("|")[1])

    def load_model(kind):
        calls.load_model.append(kind)
        return f"bundle:{kind}"

    def assess_organ_coverage(client, png, *, inventory):
        assert client == "client" and inventory == "inv"
        calls.vlm.append(png)
        flag = png.decode().split("|")[2]
        if flag == "raise":
            raise RuntimeError("VLM refused the photo")
        return {"fruit_only": {"True": True, "False": False, "None": None}[flag]}

    def anthropic_client():
        calls.client += 1
        return "client"

    monkeypatch.setattr(species_id, "available", lambda: True)
    monkeypatch.setattr(species_id, "load_model", load_model)
    monkeypatch.setattr(species_id, "zero_shot", zero_shot)
    monkeypatch.setattr(species_id, "species_rep_score", species_rep_score)
    monkeypatch.setattr(reference_qa, "assess_organ_coverage", assess_organ_coverage)
    monkeypatch.setattr(llm, "anthropic_client", anthropic_client)
    monkeypatch.setattr(probe, "inventory_for", lambda taxon: None if taxon == "Nullus" else "inv")

    def run(items, blobs, *, argv=(), broken=None):
        probe.LABELS_PATH.write_text(json.dumps(items))
        store = _Store(blobs, broken)
        monkeypatch.setattr(probe, "get_storage", lambda: store)
        monkeypatch.setattr(sys, "argv", ["probe_clip_bioclip.py", *argv])
        rc = probe.main()
        return rc, store

    run.calls = calls
    run.results = results
    return run


def _photo(path, label, taxon="Rosa canina", common="dog rose"):
    return {"path": path, "label": label, "domain": "photo", "taxon": taxon, "common": common}


def _render(path, label, taxon="Rosa canina", shown_as=None, **extra):
    item = {"path": path, "label": label, "domain": "render", "taxon": taxon, **extra}
    if shown_as is not None:
        item["shown_as"] = shown_as
    return item


def _decision(out: str) -> list[str]:
    lines = out.split("=== Decision table ===\n", 1)[1].splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def _csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.reader(f))


# --- the decision table reads each domain off its own items --------------------------------


def test_render_go_no_go_ignores_photo_wrong_species_items(harness, capsys):
    """Photo BioCLIP can only say good/poor_exemplar, so a photo labelled wrong_species is an FN
    in the combined bioclip/wrong_species row. The render GO/NO-GO is documented as the render
    arm's species separation; reading it off the combined row turned a perfect render result
    (1 TP, 1 TN, 0 FP, 0 FN) into recall 0.50 and a NO-GO."""
    items = [
        _photo("p/ws.png", "wrong_species"),
        _render("r/foil.png", "wrong_species", shown_as="Malus domestica"),
        _render("r/true.png", "right_species"),
    ]
    blobs = {
        "p/ws.png": _png(score=0.1),
        "r/foil.png": _png(score=0.1),
        "r/true.png": _png(score=0.9),
    }
    rc, _ = harness(items, blobs)
    assert rc == 0
    assert _decision(capsys.readouterr().out)[-1] == (
        "render species-separation (#3): precision=1.00 recall=1.00 -> GO"
    )


def test_render_go_no_go_is_no_data_without_render_items(harness, capsys):
    """With no render items at all there is no render result to call. A photo labelled
    wrong_species used to put a wrong_species column in the bioclip matrix, and the probe
    printed a NO-GO for a render arm it never ran."""
    items = [_photo("p/ws.png", "wrong_species"), _photo("p/ok.png", "good")]
    blobs = {"p/ws.png": _png(score=0.1), "p/ok.png": _png(score=0.9)}
    rc, _ = harness(items, blobs)
    assert rc == 0
    assert _decision(capsys.readouterr().out)[-1] == (
        "render species-separation (#3): NO DATA (no wrong_species render items labeled)"
    )


def test_in_domain_decision_ignores_render_items(harness, capsys):
    """The in-domain rows pick a mechanism for PHOTO defects. Render items' bioclip TPs on
    wrong_species used to count, giving bioclip f1=0.67 on a photo defect it cannot detect."""
    items = [
        _photo("p/ws.png", "wrong_species"),
        _photo("p/ok.png", "good"),
        _render("r/foil.png", "wrong_species", shown_as="Malus domestica"),
    ]
    blobs = {
        "p/ws.png": _png(score=0.1),
        "p/ok.png": _png(score=0.9),
        "r/foil.png": _png(score=0.1),
    }
    harness(items, blobs)
    lines = _decision(capsys.readouterr().out)
    assert lines[0] == "in-domain defect='wrong_species': chosen mechanism='bioclip' (f1=0.00)"


def test_decision_table_reads_each_domain_when_both_are_present(harness, capsys):
    """Each domain's own numbers come through when both are present, and a render-only label
    (wrong_species on renders) is no longer printed as an in-domain photo row."""
    items = [
        _photo("p/fruit.png", "fruit_only"),
        _photo("p/ok.png", "good"),
        _photo("p/poor.png", "poor_exemplar"),
        _render("r/foil.png", "wrong_species", shown_as="Malus domestica"),
        _render("r/true.png", "right_species"),
    ]
    blobs = {
        "p/fruit.png": _png(clip="good", score=0.9, fruit=True),  # vlm TP, clip FN
        "p/ok.png": _png(clip="fruit_only", score=0.9, fruit=False),  # clip FP
        "p/poor.png": _png(clip="good", score=0.2, fruit=False),  # bioclip TP
        "r/foil.png": _png(score=0.1),
        "r/true.png": _png(score=0.7),
    }
    rc, _ = harness(items, blobs)
    assert rc == 0
    assert _decision(capsys.readouterr().out) == [
        "in-domain defect='fruit_only': chosen mechanism='vlm' (f1=1.00)",
        "in-domain defect='poor_exemplar': chosen mechanism='bioclip' (f1=1.00)",
        "render species-separation (#3): precision=1.00 recall=1.00 -> GO",
    ]


def test_render_no_go_when_bioclip_misses_the_foil(harness, capsys):
    """A render-only run prints the render call alone: no in-domain row for a photo defect
    that no photo carries."""
    items = [
        _render("r/foil.png", "wrong_species", shown_as="Malus domestica"),
        _render("r/true.png", "right_species"),
    ]
    blobs = {"r/foil.png": _png(score=0.9), "r/true.png": _png(score=0.9)}
    harness(items, blobs)
    assert _decision(capsys.readouterr().out) == [
        "render species-separation (#3): precision=0.00 recall=0.00 -> NO-GO"
    ]


# --- one bad item is that item's failure, not the run's --------------------------------------


def test_one_unreadable_item_does_not_abort_the_run(harness, capsys):
    """An asset missing from storage raised out of main() after every earlier item had been
    through two CLIP models and a paid VLM call, and no report was written. It is now named,
    left out of the matrix, listed in the report, and the run exits 1."""
    items = [
        _photo("p/ok.png", "good"),
        _photo("p/missing.png", "fruit_only"),
        _photo("p/fruit.png", "fruit_only"),
    ]
    blobs = {"p/ok.png": _png(), "p/fruit.png": _png(fruit=True)}
    broken = {"p/missing.png": FileNotFoundError("no such asset: p/missing.png")}
    rc, store = harness(items, blobs, broken=broken)
    assert rc == 1
    assert store.reads == ["p/ok.png", "p/missing.png", "p/fruit.png"]
    err = capsys.readouterr().err
    assert (
        "ERROR: item 'p/missing.png' failed (FileNotFoundError: no such asset: p/missing.png)"
        " — left out of the matrix" in err.splitlines()
    )
    md = (harness.results / "probe_results_latest.md").read_text(encoding="utf-8")
    assert "2 labeled items." in md.splitlines()
    assert md.endswith(
        "## Items that failed\n\n"
        "| item | error |\n"
        "|---|---|\n"
        "| p/missing.png | FileNotFoundError: no such asset: p/missing.png |\n"
    )
    assert _csv_rows(harness.results / "probe_results_latest.csv") == [
        ["mechanism", "defect", "tp", "fp", "tn", "fn"],
        ["bioclip", "fruit_only", "0", "0", "1", "1"],
        ["clip", "fruit_only", "0", "0", "1", "1"],
        ["vlm", "fruit_only", "1", "0", "1", "0"],
    ]


def test_a_vlm_error_on_one_item_is_scoped_to_that_item(harness, capsys):
    items = [_photo("p/boom.png", "fruit_only"), _photo("p/fruit.png", "fruit_only")]
    blobs = {"p/boom.png": _png(fruit="raise"), "p/fruit.png": _png(fruit=True)}
    rc, _ = harness(items, blobs)
    assert rc == 1
    out = capsys.readouterr()
    assert (
        "ERROR: item 'p/boom.png' failed (RuntimeError: VLM refused the photo)"
        " — left out of the matrix" in out.err.splitlines()
    )
    assert harness.calls.vlm == [_png(fruit="raise"), _png(fruit=True)]
    rows = _csv_rows(harness.results / "probe_results_latest.csv")
    assert ["vlm", "fruit_only", "1", "0", "0", "0"] in rows


def test_an_item_missing_a_field_is_named_by_index(harness, capsys):
    """A record with no `path` or no `domain` is the manifest's error for that record: it used
    to raise KeyError before the first item ran (`domain`) or mid-run (`path`, `label`)."""
    items = [
        {"label": "good", "domain": "photo", "taxon": "Rosa canina", "common": "dog rose"},
        {"path": "p/nodomain.png", "label": "good", "taxon": "Rosa canina"},
        _photo("p/ok.png", "good"),
    ]
    rc, store = harness(items, {"p/ok.png": _png(), "p/nodomain.png": _png()})
    assert rc == 1
    out = capsys.readouterr()
    assert "ERROR: item #0 failed (KeyError: 'path') — left out of the matrix" in (
        out.err.splitlines()
    )
    assert "WARN: unknown domain None for p/nodomain.png — skipped" in out.out.splitlines()
    md = (harness.results / "probe_results_latest.md").read_text(encoding="utf-8")
    assert "1 labeled items." in md.splitlines()
    assert "| #0 | KeyError: 'path' |" in md.splitlines()


def test_a_clean_run_exits_0_and_lists_no_failures(harness, capsys):
    items = [_photo("p/ok.png", "good"), _photo("p/fruit.png", "fruit_only")]
    rc, _ = harness(items, {"p/ok.png": _png(), "p/fruit.png": _png(fruit=True)})
    assert rc == 0
    assert capsys.readouterr().err == ""
    md = (harness.results / "probe_results_latest.md").read_text(encoding="utf-8")
    assert "Items that failed" not in md


# --- the run id is checked before the run, not after it --------------------------------------


@pytest.mark.parametrize("runid", ["a/b", "../x", "a\0b", "x" * 300, "ü" * 120, "run\udcff"])
def test_a_runid_that_cannot_name_a_report_is_refused_before_any_model_loads(
    harness, capsys, runid
):
    """`--runid a/b` used to run every item through the models and the paid VLM, then raise
    FileNotFoundError writing `probe_results_a/b.md`; NUL, an id over 255 bytes, and an id that is
    not UTF-8 (bash `--runid $'\\xff'` arrives as a lone surrogate) failed the same way at the
    very end."""
    items = [_photo("p/ok.png", "good")]
    with pytest.raises(SystemExit) as exc:
        harness(items, {"p/ok.png": _png()}, argv=["--runid", runid])
    assert exc.value.code == 2
    assert harness.calls.load_model == []
    assert harness.calls.client == 0
    assert "--runid" in capsys.readouterr().err


@pytest.mark.parametrize("runid", ["latest", "2026-12-15_rerun", "", "ü-run", "x" * 200])
def test_a_plain_runid_names_the_reports(harness, runid):
    items = [_photo("p/ok.png", "good")]
    rc, _ = harness(items, {"p/ok.png": _png()}, argv=["--runid", runid])
    assert rc == 0
    names = sorted(p.name for p in harness.results.iterdir())
    assert names == [f"probe_results_{runid}.csv", f"probe_results_{runid}.md"]


# --- render claim ------------------------------------------------------------------------------


def test_render_item_with_null_shown_as_is_scored_against_its_own_taxon(harness):
    """`shown_as: null` means "not shown as anything else". `item.get("shown_as", taxon)`
    returned None, so BioCLIP was asked whether the render was "None (None)"."""
    items = [
        _photo("p/ok.png", "good"),
        _render("r/true.png", "right_species", shown_as=None, common="x"),
    ]
    items[1]["shown_as"] = None
    harness(items, {"p/ok.png": _png(), "r/true.png": _png()})
    assert harness.calls.rep[-1] == {"common": "dog rose", "taxon": "Rosa canina"}


def test_render_item_shown_as_a_foil_is_scored_against_the_foil(harness):
    items = [
        _photo("p/apple.png", "good", taxon="Malus domestica", common="apple"),
        _render("r/foil.png", "wrong_species", shown_as="Malus domestica"),
    ]
    harness(items, {"p/apple.png": _png(), "r/foil.png": _png(score=0.1)})
    assert harness.calls.rep[-1] == {"common": "apple", "taxon": "Malus domestica"}


# --- the rest of main() ------------------------------------------------------------------------


def test_main_refuses_without_open_clip(harness, monkeypatch, capsys):
    from app import species_id

    monkeypatch.setattr(species_id, "available", lambda: False)
    rc, store = harness([_photo("p/ok.png", "good")], {"p/ok.png": _png()})
    assert rc == 1
    assert capsys.readouterr().err == "ERROR: open_clip not installed — cannot run the probe.\n"
    assert store.reads == [] and harness.calls.load_model == []


def test_render_only_run_never_builds_an_anthropic_client(harness):
    rc, _ = harness([_render("r/true.png", "right_species")], {"r/true.png": _png()})
    assert rc == 0
    assert harness.calls.client == 0
    assert harness.calls.load_model == ["clip", "bioclip"]


def test_photo_without_organ_inventory_skips_vlm(harness, capsys):
    items = [_photo("p/x.png", "good", taxon="Nullus")]
    rc, _ = harness(items, {"p/x.png": _png()})
    assert rc == 0
    assert harness.calls.vlm == []
    assert (
        "WARN: no organ_inventory for taxon='Nullus' (p/x.png) — skipping vlm"
        in capsys.readouterr().out.splitlines()
    )


def test_vlm_undetermined_fruit_only_reads_as_good(harness):
    items = [_photo("p/fruit.png", "fruit_only")]
    harness(items, {"p/fruit.png": _png(fruit=None)})
    rows = _csv_rows(harness.results / "probe_results_latest.csv")
    assert ["vlm", "fruit_only", "0", "0", "0", "1"] in rows


def test_report_markdown_whole_text(harness, capsys):
    items = [_photo("p/fruit.png", "fruit_only"), _photo("p/ok.png", "good")]
    blobs = {"p/fruit.png": _png(clip="fruit_only", fruit=True), "p/ok.png": _png()}
    harness(items, blobs, argv=["--runid", "t1"])
    out = capsys.readouterr().out.splitlines()
    md_path = harness.results / "probe_results_t1.md"
    assert f"Wrote {md_path}" in out
    assert md_path.read_text(encoding="utf-8") == (
        "# CLIP/BioCLIP feasibility probe — run `t1`\n"
        "\n"
        "2 labeled items.\n"
        "\n"
        "## Mechanism: bioclip\n"
        "\n"
        "| defect | tp | fp | tn | fn | precision | recall |\n"
        "|---|---|---|---|---|---|---|\n"
        "| fruit_only | 0 | 0 | 1 | 1 | nan | 0.00 |\n"
        "\n"
        "## Mechanism: clip\n"
        "\n"
        "| defect | tp | fp | tn | fn | precision | recall |\n"
        "|---|---|---|---|---|---|---|\n"
        "| fruit_only | 1 | 0 | 1 | 0 | 1.00 | 1.00 |\n"
        "\n"
        "## Mechanism: vlm\n"
        "\n"
        "| defect | tp | fp | tn | fn | precision | recall |\n"
        "|---|---|---|---|---|---|---|\n"
        "| fruit_only | 1 | 0 | 1 | 0 | 1.00 | 1.00 |\n"
    )


def test_a_failure_message_with_a_pipe_or_newline_stays_one_table_row(harness):
    items = [_photo("p/a|b.png", "good"), _photo("p/ok.png", "good")]
    broken = {"p/a|b.png": OSError("line one\nline | two")}
    rc, _ = harness(items, {"p/ok.png": _png()}, broken=broken)
    assert rc == 1
    md = (harness.results / "probe_results_latest.md").read_text(encoding="utf-8")
    assert md.splitlines()[-1] == r"| p/a\|b.png | OSError: line one line \| two |"
