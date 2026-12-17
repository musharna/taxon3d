"""Regression and property tests from the 2026-12-15 correctness review of export_hf_dataset.

Three defects, each reproduced on the unfixed code before the fix:

1. The CLI split `--tasks` / `--generators` on bare commas, so `--tasks "Fern, Moss"` asked for
   the task `" Moss"`. `resolve_include_ids` matches titles exactly and ignores names that match
   nothing, so Moss silently fell out of the published corpus and the export reported success.
2. A dry run is the pre-publish preflight, but only the real run looked for the mesh files: a
   cleared output whose asset was missing passed the dry run and then failed the real one.
3. A real run that failed partway (a missing mesh, a full disk) left the meshes it had already
   copied in `--out`. The retry then hit the script's own "non-empty directory" refusal, so the
   operator had to delete by hand a tree that this run alone had written.

Nothing here touches the network, a GPU or a subprocess: the CLI tests replace the session and
the export, and the filesystem tests run against `tmp_path`.
"""

from __future__ import annotations

import errno
import json
import string
import sys
from pathlib import Path

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app import config
from app.models import Generator, ModelOutput, Task
from app.seed import seed_all
from scripts import export_hf_dataset as hf

PROPS = settings(max_examples=150, derandomize=True, database=None, deadline=None)


def setup_module(_module):
    seed_all(force=True)


def _all_titles_and_slugs(db_session):
    titles = [t.title for t in db_session.execute(select(Task)).scalars()]
    slugs = [g.slug for g in db_session.execute(select(Generator)).scalars()]
    return titles, slugs


def _shipping_ids(db_session) -> list[int]:
    titles, slugs = _all_titles_and_slugs(db_session)
    inc = hf.resolve_hf_include(db_session, task_titles=titles, generator_slugs=slugs)
    return sorted(inc.output_ids)


def _mirror_assets(db_session, oids, root: Path, *, skip=()) -> None:
    """Copy each output's real asset under `root`, leaving out the ids in `skip`."""
    for oid in oids:
        if oid in skip:
            continue
        rel = db_session.get(ModelOutput, oid).asset_path
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((Path(config.ASSET_DIR) / rel).read_bytes())


def _export(db_session, out, **kw):
    titles, slugs = _all_titles_and_slugs(db_session)
    return hf.export_hf(db_session, task_titles=titles, generator_slugs=slugs, out_dir=out, **kw)


# --- 1. CLI name lists --------------------------------------------------------------------------


class _FakeSession:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


@pytest.fixture
def cli(monkeypatch):
    """Run `main()` with a fake session and a recording `export_hf`; no DB, no disk."""
    calls: list[dict] = []
    sessions: list[_FakeSession] = []

    def fake_session():
        s = _FakeSession()
        sessions.append(s)
        return s

    def fake_export(db, **kw):
        calls.append(kw)
        return {"version": 1, "counts": {"outputs": 1}}

    monkeypatch.setattr(hf, "SessionLocal", fake_session)
    monkeypatch.setattr(hf, "export_hf", fake_export)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["export_hf_dataset.py", *argv])
        return hf.main()

    run.calls = calls
    run.sessions = sessions
    return run


def test_cli_strips_whitespace_around_names(cli):
    """`"Fern, Moss"` must ask for Moss, not for `" Moss"`, which matches no task and vanishes."""
    assert cli("--tasks", "Fern, Moss", "--generators", "gen-a , gen-b", "--out", "x") == 0
    kw = cli.calls[-1]
    assert kw["task_titles"] == ["Fern", "Moss"]
    assert kw["generator_slugs"] == ["gen-a", "gen-b"]


def test_cli_drops_empty_names(cli):
    """A trailing or doubled comma is a typo, not a request for the task titled ``""``."""
    cli("--tasks", "Fern,,Moss,", "--generators", ",gen-a", "--out", "x")
    kw = cli.calls[-1]
    assert kw["task_titles"] == ["Fern", "Moss"]
    assert kw["generator_slugs"] == ["gen-a"]


def test_cli_passes_clean_names_through_unchanged(cli, capsys):
    """POSITIVE CONTROL: the plain form is untouched, and the manifest is printed."""
    assert cli("--tasks", "Fern,Moss", "--generators", "gen-a", "--out", "o", "--dry-run") == 0
    kw = cli.calls[-1]
    assert kw["task_titles"] == ["Fern", "Moss"]
    assert kw["generator_slugs"] == ["gen-a"]
    assert kw["out_dir"] == "o"
    assert kw["dry_run"] is True
    assert json.loads(capsys.readouterr().out) == {"version": 1, "counts": {"outputs": 1}}
    assert cli.sessions[-1].closed


def test_cli_closes_the_session_when_the_export_raises(cli, monkeypatch):
    def boom(db, **kw):
        raise RuntimeError("gate refused")

    monkeypatch.setattr(hf, "export_hf", boom)
    with pytest.raises(RuntimeError, match="gate refused"):
        cli("--tasks", "Fern", "--generators", "gen-a", "--out", "x")
    assert cli.sessions[-1].closed


_NAME_CHARS = string.ascii_letters + string.digits + " -_()'.é"
_names = st.text(alphabet=_NAME_CHARS, min_size=1, max_size=12).map(str.strip).filter(bool)
_pad = st.text(alphabet=" \t", max_size=3)


@PROPS
@given(
    names=st.lists(_names, max_size=6),
    pads=st.lists(st.tuples(_pad, _pad), min_size=6, max_size=6),
    empties=st.lists(st.booleans(), min_size=7, max_size=7),
)
def test_split_names_recovers_every_name_in_order(names, pads, empties):
    """Whatever whitespace and stray commas surround them, the names come back exactly."""
    parts: list[str] = []
    for i, name in enumerate(names):
        if empties[i]:
            parts.append(pads[i][0])
        parts.append(pads[i][0] + name + pads[i][1])
    if empties[-1]:
        parts.append("")
    assert hf._split_names(",".join(parts)) == names


# --- 2 & 3. Missing meshes, dry-run parity, and no partial tree ---------------------------------


def test_dry_run_refuses_a_missing_mesh_like_the_real_run(db_session, tmp_path, monkeypatch):
    oids = _shipping_ids(db_session)
    assert len(oids) >= 2, "seed ships fewer than two outputs; the test needs a gone and a kept"
    gone = oids[len(oids) // 2]
    root = tmp_path / "assets"
    _mirror_assets(db_session, oids, root, skip={gone})
    monkeypatch.setattr(hf, "_asset_root", lambda: root)

    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError, match=rf"output {gone}\b"):
        _export(db_session, out, dry_run=True)
    assert not out.exists()

    # The real run refuses the same tree for the same reason.
    with pytest.raises(FileNotFoundError, match=rf"output {gone}\b"):
        _export(db_session, out)


def test_dry_run_passes_when_every_mesh_is_present(db_session, tmp_path, monkeypatch):
    """POSITIVE CONTROL: the new preflight check does not refuse a complete asset tree."""
    oids = _shipping_ids(db_session)
    root = tmp_path / "assets"
    _mirror_assets(db_session, oids, root)
    monkeypatch.setattr(hf, "_asset_root", lambda: root)

    manifest = _export(db_session, tmp_path / "out", dry_run=True)
    assert manifest["dry_run"] is True
    assert manifest["counts"]["outputs"] == len(oids)


def test_every_missing_mesh_is_named_and_nothing_is_written(db_session, tmp_path, monkeypatch):
    """One refusal names every missing asset, so the operator fixes them in one pass, and it
    comes before the first byte is written."""
    oids = _shipping_ids(db_session)
    gone = {oids[0], oids[-1]}
    root = tmp_path / "assets"
    _mirror_assets(db_session, oids, root, skip=gone)
    monkeypatch.setattr(hf, "_asset_root", lambda: root)

    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError) as exc:
        _export(db_session, out)
    for oid in gone:
        assert f"output {oid} " in str(exc.value), str(exc.value)
    assert not out.exists(), "the refusal came after the export had started writing"


def test_missing_mesh_list_is_capped(db_session, tmp_path, monkeypatch):
    """An asset root that is simply wrong misses every mesh; the message stays readable."""
    oids = _shipping_ids(db_session)
    monkeypatch.setattr(hf, "_asset_root", lambda: tmp_path / "nowhere")
    titles, slugs = _all_titles_and_slugs(db_session)
    inc = hf.resolve_hf_include(db_session, task_titles=titles, generator_slugs=slugs)
    with pytest.raises(FileNotFoundError) as exc:
        hf.copy_meshes(db_session, inc, tmp_path / "out")
    msg = str(exc.value)
    assert f"{len(oids)} cleared output" in msg
    if len(oids) > hf._MISSING_LISTED:
        assert f"and {len(oids) - hf._MISSING_LISTED} more" in msg
    assert not (tmp_path / "out" / "meshes").exists()


def test_a_directory_at_the_asset_path_is_a_missing_mesh(db_session, tmp_path, monkeypatch):
    """`exists()` is true for a directory, which `copyfile` then fails on with IsADirectoryError
    after earlier meshes were copied; a directory is not a mesh."""
    oids = _shipping_ids(db_session)
    root = tmp_path / "assets"
    _mirror_assets(db_session, oids, root, skip={oids[0]})
    (root / db_session.get(ModelOutput, oids[0]).asset_path).mkdir(parents=True)
    monkeypatch.setattr(hf, "_asset_root", lambda: root)
    with pytest.raises(FileNotFoundError, match=rf"output {oids[0]}\b"):
        _export(db_session, tmp_path / "out")


def _copy_fails_on_call(monkeypatch, n: int):
    """Make the n-th mesh copy fail as a full disk would, after earlier copies succeeded."""
    real = hf.shutil.copyfile
    seen = {"n": 0}

    def flaky(src, dst, *a, **kw):
        seen["n"] += 1
        if seen["n"] == n:
            raise OSError(errno.ENOSPC, "No space left on device", str(dst))
        return real(src, dst, *a, **kw)

    monkeypatch.setattr(hf.shutil, "copyfile", flaky)
    return real


def test_failed_export_leaves_no_partial_tree(db_session, tmp_path, monkeypatch):
    out = tmp_path / "release"
    real = _copy_fails_on_call(monkeypatch, 2)

    with pytest.raises(OSError, match="No space left"):
        _export(db_session, out)
    assert not out.exists(), f"partial tree left behind: {sorted(out.rglob('*'))}"
    assert list(tmp_path.iterdir()) == [], "the failed run left something beside --out"

    # POSITIVE CONTROL: the retry needs no manual cleanup and produces the full tree.
    monkeypatch.setattr(hf.shutil, "copyfile", real)
    manifest = _export(db_session, out)
    assert (out / "manifest.json").exists()
    assert len(list((out / "meshes").glob("*.glb"))) == manifest["counts"]["meshes"]


def test_failed_export_keeps_the_callers_empty_directory(db_session, tmp_path, monkeypatch):
    """An --out that already existed (empty) is emptied of OUR files, not deleted: removing a
    directory the caller named is not this script's decision."""
    out = tmp_path / "release"
    out.mkdir()
    _copy_fails_on_call(monkeypatch, 2)

    with pytest.raises(OSError):
        _export(db_session, out)
    assert out.is_dir()
    assert list(out.iterdir()) == []


def test_failure_after_the_meshes_removes_the_tables_too(db_session, tmp_path, monkeypatch):
    """A failure while writing the card, after every mesh and table is on disk, cleans up too."""
    out = tmp_path / "release"

    def broken_cards(*a, **kw):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(hf, "write_cards", broken_cards)
    with pytest.raises(OSError, match="I/O error"):
        _export(db_session, out)
    assert not out.exists()


def test_cleanup_never_touches_a_file_this_run_did_not_write(tmp_path):
    """The cleanup removes only the names the export writes; anything else in --out stays."""
    out = tmp_path / "release"
    (out / "meshes").mkdir(parents=True)
    (out / "meshes" / "7.glb").write_bytes(b"ours")
    (out / "meshes" / "8.glb").write_bytes(b"not ours: 8 was not in this export")
    (out / "outputs.jsonl").write_text("ours")
    (out / "notes.txt").write_text("not ours")

    hf._remove_partial_export(out, oids=[7], table_names=["outputs"], created_out=True)

    assert (out / "meshes" / "8.glb").read_bytes() == b"not ours: 8 was not in this export"
    assert (out / "notes.txt").read_text() == "not ours"
    assert not (out / "meshes" / "7.glb").exists()
    assert not (out / "outputs.jsonl").exists()


def test_cleanup_failure_does_not_mask_the_original_error(db_session, tmp_path, monkeypatch):
    """If removing the partial tree itself fails, the export's own error still surfaces, with a
    note naming what was left behind."""
    out = tmp_path / "release"
    _copy_fails_on_call(monkeypatch, 2)

    def cannot_clean(*a, **kw):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(hf, "_remove_partial_export", cannot_clean)
    with pytest.raises(OSError, match="No space left") as exc:
        _export(db_session, out)
    notes = " ".join(getattr(exc.value, "__notes__", []))
    assert str(out) in notes and "Permission denied" in notes


# --- Criterion / category resolution ------------------------------------------------------------


def test_criterion_slug_refuses_none_and_dangling_ids(db_session):
    with pytest.raises(RuntimeError, match="criterion None"):
        hf._criterion_slug(db_session, None)
    with pytest.raises(RuntimeError, match="criterion 987654321"):
        hf._criterion_slug(db_session, 987654321)


def test_category_slug_null_is_the_all_kingdoms_board_and_dangling_raises(db_session):
    assert hf._category_slug(db_session, None) is None
    with pytest.raises(RuntimeError, match="category 987654321"):
        hf._category_slug(db_session, 987654321)


# --- Properties of the pure helpers -------------------------------------------------------------

_count = st.integers(min_value=0, max_value=10_000)


@PROPS
@given(_count, _count, _count, _count, _count, st.integers(-3, 3))
def test_accounting_check_holds_exactly_when_the_reasons_sum_to_the_pool(
    shipped, withdrawn, gold, restricted, not_admitted, skew
):
    total = shipped + withdrawn + gold + restricted + not_admitted
    acct = hf.ExportAccounting(
        candidates=total + skew,
        shipped=shipped,
        withdrawn=withdrawn,
        gold=gold,
        restricted_license=restricted,
        not_admitted=not_admitted,
    )
    if skew == 0:
        acct.check()
    else:
        with pytest.raises(RuntimeError, match="does not reconcile"):
            acct.check()


_REASON_LABELS = {
    "restricted_license": "under commercial-API terms",
    "withdrawn": "withdrawn from publication",
    "gold": "attention-check decoys",
    "not_admitted": "not admitted by the rubric",
}


@PROPS
@given(_count, _count, _count, _count, _count)
def test_withheld_summary_names_exactly_the_reasons_that_removed_something(
    shipped, withdrawn, gold, restricted, not_admitted
):
    acct = hf.ExportAccounting(
        candidates=shipped + withdrawn + gold + restricted + not_admitted,
        shipped=shipped,
        withdrawn=withdrawn,
        gold=gold,
        restricted_license=restricted,
        not_admitted=not_admitted,
    )
    text = hf._withheld_summary(acct)
    reasons = {k: getattr(acct, k) for k in _REASON_LABELS}
    for field, label in _REASON_LABELS.items():
        if reasons[field]:
            assert f"{reasons[field]} {label}" in text
        else:
            assert label not in text, f"claimed an exclusion ({field}) that removed nothing"
    if any(reasons.values()):
        withheld = acct.candidates - acct.shipped
        assert f"**{shipped} of {acct.candidates} candidate outputs ship here; {withheld}" in text
    else:
        assert text == f"**All {acct.candidates} candidate outputs ship.** Nothing was withheld."


def test_withheld_summary_without_accounting_is_empty():
    assert hf._withheld_summary(None) == ""


_measured_row = st.one_of(
    # closed: no open edges, watertight or not
    st.fixed_dictionaries(
        {"open_edge_fraction": st.just(0.0), "watertight": st.booleans()},
        optional={"kingdom": st.sampled_from(["plantae", "animalia", "fungi", None])},
    ),
    # open: some boundary, therefore never watertight
    st.fixed_dictionaries(
        {
            "open_edge_fraction": st.floats(min_value=1e-6, max_value=1.0),
            "watertight": st.just(False),
        },
        optional={"kingdom": st.sampled_from(["plantae", "animalia", "fungi", None])},
    ),
    # unmeasured
    st.fixed_dictionaries({"open_edge_fraction": st.none(), "watertight": st.none()}),
)


@PROPS
@given(st.lists(_measured_row, max_size=40))
def test_topology_summary_counts_match_the_rows(rows):
    text = hf._topology_summary(rows)
    measured = [r for r in rows if r["open_edge_fraction"] is not None]
    if not measured:
        assert text == "Topology could not be measured for any mesh in this release."
        return
    closed = sum(1 for r in measured if r["open_edge_fraction"] == 0.0)
    watertight = sum(1 for r in measured if r["watertight"])
    assert f"**{closed} of {len(measured)} meshes" in text
    assert f"Only {watertight} (" in text
    assert f"{closed - watertight} mesh" in text
    kingdoms = {r.get("kingdom") or "unknown" for r in measured}
    assert ("Closed-surface share by kingdom" in text) == (len(kingdoms) > 1)


@PROPS
@given(st.integers(min_value=-5, max_value=5))
def test_plural_agrees_with_its_count(n):
    assert hf._plural(n, "mesh", "meshes") == (f"{n} mesh" if n == 1 else f"{n} meshes")


_table_name = st.text(alphabet=string.ascii_lowercase + "_", min_size=1, max_size=12)


@PROPS
@given(st.lists(_table_name, unique=True, max_size=8), st.booleans())
def test_viewer_configs_declare_one_config_per_table(names, with_default):
    names = [n for n in names if n != hf._DEFAULT_CONFIG]
    if with_default:
        names.insert(len(names) // 2, hf._DEFAULT_CONFIG)
    block = hf._viewer_configs({n: [] for n in names})
    parsed = yaml.safe_load(block)
    configs = parsed["configs"] or []
    assert [c["config_name"] for c in configs] == names
    assert all(c["data_files"] == f"{c['config_name']}.jsonl" for c in configs)
    defaults = [c["config_name"] for c in configs if c.get("default")]
    assert defaults == ([hf._DEFAULT_CONFIG] if with_default else [])


_json_scalar = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(2**53), max_value=2**53),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(),
)
_json_row = st.dictionaries(st.text(max_size=8), _json_scalar, max_size=6)


@PROPS
@given(st.lists(_json_row, max_size=8))
def test_jsonl_round_trips_one_row_per_line(tmp_path_factory, rows):
    """Any text, including newlines, quotes and non-ASCII, stays inside its own line."""
    path = tmp_path_factory.mktemp("jsonl") / "t.jsonl"
    hf._write_jsonl(path, rows)
    raw = path.read_bytes().decode("utf-8")
    lines = raw.split("\n")
    assert lines[-1] == ""
    assert [json.loads(line) for line in lines[:-1]] == rows
