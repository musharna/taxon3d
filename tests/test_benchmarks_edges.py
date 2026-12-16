"""Edge-input regression tests for app/benchmarks.py (manifest parsing and per-entry scoping).

Every case here was seen to fail on the unfixed loader: a non-object entry crashed with a bare
TypeError (or, as a string, passed validation by substring match), a UTF-8 BOM or a non-UTF-8
locale made a valid manifest unreadable, a `file` outside assets_dir was read and registered,
and one bad entry aborted the whole load after its Task and Generator rows were already in the
session that seed_all then commits.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select

from app import benchmarks, ingest
from app.database import SessionLocal
from app.models import Generator, ModelOutput, Task
from app.molec_gen import build_molecule_sdf
from app.seed import seed_all

ROOT = Path(__file__).resolve().parent.parent


def setup_module(_module):
    seed_all(force=True)  # the "molecules" category exists


def _entry(path: str, **over) -> dict:
    tag = uuid.uuid4().hex[:8]
    e = {
        "task_slug": f"edge-{tag}",
        "category": "molecules",
        "title": f"Edge benchmark {tag}",
        "prompt": "An edge-case benchmark entry.",
        "generator_slug": f"edge-gen-{tag}",
        "file": path,
        "format": "sdf",
    }
    e.update(over)
    return e


def _write(tmp_path: Path, entries) -> Path:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries))
    return manifest


def _assets(tmp_path: Path, n: int = 2) -> Path:
    assets = tmp_path / "assets"
    assets.mkdir()
    for i in range(n):
        build_molecule_sdf(i + 1, assets / f"m{i}.sdf")
    return assets


# --- load_manifest: entry shape -------------------------------------------------------------


@pytest.mark.parametrize("bad", [None, 1, 2.5, True, ["task_slug"], []])
def test_load_manifest_names_a_non_object_entry(tmp_path, bad):
    manifest = _write(tmp_path, [bad])
    with pytest.raises(ingest.IngestError, match=r"entry 0 .*not an object"):
        benchmarks.load_manifest(manifest)


def test_load_manifest_does_not_accept_a_string_entry_by_substring(tmp_path):
    # `field in "..."` is a substring test, so this string passed the required-field check
    # and only failed later, as a TypeError, at entry["file"].
    s = "task_slug category title prompt generator_slug file format"
    manifest = _write(tmp_path, [s])
    with pytest.raises(ingest.IngestError, match=r"entry 0 .*not an object"):
        benchmarks.load_manifest(manifest)


@pytest.mark.parametrize("field", ["file", "format", "category", "title"])
@pytest.mark.parametrize("value", [None, 5, ["x"], {"a": 1}])
def test_load_manifest_names_a_non_string_required_field(tmp_path, field, value):
    manifest = _write(tmp_path, [_entry("assets/m0.sdf", **{field: value})])
    with pytest.raises(ingest.IngestError, match=rf"entry 0 .*{field}"):
        benchmarks.load_manifest(manifest)


def test_load_manifest_still_names_missing_fields(tmp_path):
    manifest = _write(tmp_path, [_entry("assets/m0.sdf"), {"task_slug": "x"}])
    with pytest.raises(ingest.IngestError, match=r"entry 1 missing fields"):
        benchmarks.load_manifest(manifest)


@pytest.mark.parametrize("doc", [{}, "x", 3, None])
def test_load_manifest_rejects_a_non_list_document(tmp_path, doc):
    manifest = _write(tmp_path, doc)
    with pytest.raises(ingest.IngestError, match="JSON list"):
        benchmarks.load_manifest(manifest)


# --- load_manifest: encoding ----------------------------------------------------------------


def test_load_manifest_reads_a_utf8_bom(tmp_path):
    # Windows editors save UTF-8 with a BOM; json.loads on text refuses it.
    entries = [_entry("assets/m0.sdf", title="Cœur — été")]
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b"\xef\xbb\xbf" + json.dumps(entries, ensure_ascii=False).encode())
    assert benchmarks.load_manifest(manifest)[0]["title"] == "Cœur — été"


def test_load_manifest_reads_utf8_under_an_ascii_locale(tmp_path):
    # read_text() with no encoding decodes with the locale's encoding, so a non-ASCII title
    # (fetch_benchmarks' own PDB_SOURCES titles carry an em dash) is unreadable under a C
    # locale with UTF-8 mode off.
    entries = [_entry("assets/m0.sdf", title="Ubiquitin — real fold")]
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(json.dumps(entries, ensure_ascii=False).encode("utf-8"))
    env = {
        **os.environ,
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
        "PYTHONPATH": str(ROOT),
    }
    code = (
        "import sys; from app.benchmarks import load_manifest; "
        "t = load_manifest(sys.argv[1])[0]['title']; "
        "sys.stdout.buffer.write(t.encode('utf-8'))"
    )
    r = subprocess.run(  # noqa: S603 — fixed interpreter and argv, no shell
        [sys.executable, "-X", "utf8=0", "-c", code, str(manifest)],
        capture_output=True,
        env=env,
        cwd=ROOT,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    assert r.stdout.decode("utf-8") == "Ubiquitin — real fold"


# --- register_benchmark_entry: the file stays inside assets_dir -----------------------------


def test_an_absolute_file_outside_assets_dir_is_refused(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    build_molecule_sdf(7, outside / "secret.sdf")
    assets_dir = tmp_path / "bench"
    assets_dir.mkdir()
    entry = _entry(str(outside / "secret.sdf"))
    with SessionLocal() as db:
        with pytest.raises(ingest.IngestError, match="outside"):
            benchmarks.register_benchmark_entry(db, entry, assets_dir)
        db.rollback()


def test_a_dotdot_file_outside_assets_dir_is_refused(tmp_path):
    build_molecule_sdf(8, tmp_path / "secret.sdf")
    assets_dir = tmp_path / "bench"
    assets_dir.mkdir()
    entry = _entry("../secret.sdf")
    with SessionLocal() as db:
        with pytest.raises(ingest.IngestError, match="outside"):
            benchmarks.register_benchmark_entry(db, entry, assets_dir)
        db.rollback()


def test_a_dotdot_that_stays_inside_assets_dir_still_loads(tmp_path):
    # Positive control: `..` is refused only when it leaves assets_dir.
    _assets(tmp_path, 1)
    entry = _entry("assets/../assets/m0.sdf")
    with SessionLocal() as db:
        out_id, created = benchmarks.register_benchmark_entry(db, entry, tmp_path)
        assert created and out_id
        db.rollback()


# --- load_benchmarks: one bad entry is that entry's failure ---------------------------------


def _titles(db, titles) -> set[str]:
    return set(db.execute(select(Task.title).where(Task.title.in_(titles))).scalars())


def test_a_bad_asset_is_scoped_to_its_entry_and_strands_no_rows(tmp_path):
    assets = _assets(tmp_path, 2)
    (assets / "bad.sdf").write_bytes(b"not a molfile")
    good1, bad, good2 = _entry("assets/m0.sdf"), _entry("assets/bad.sdf"), _entry("assets/m1.sdf")
    manifest = _write(tmp_path, [good1, bad, good2])
    with SessionLocal() as db:
        summary = benchmarks.load_benchmarks(db, manifest, tmp_path)
        titles = _titles(db, [good1["title"], bad["title"], good2["title"]])
        bad_gen = db.execute(
            select(Generator).where(Generator.slug == bad["generator_slug"])
        ).scalar_one_or_none()
        db.rollback()
    assert summary["outputs"] == 2
    assert summary["tasks"] == 2
    assert [f["index"] for f in summary["failed"]] == [1]
    assert summary["failed"][0]["file"] == "assets/bad.sdf"
    assert "SDF" in summary["failed"][0]["error"]
    # The bad entry's Task and Generator were rolled back with it, not left for a commit.
    assert titles == {good1["title"], good2["title"]}
    assert bad_gen is None


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "task_slug category title prompt generator_slug file format",
        {"task_slug": "only"},
        "MISSING_FILE",
        "ESCAPES",
        "BAD_FORMAT",
        "UNKNOWN_EXT",
        "DIRECTORY",
    ],
)
def test_one_bad_entry_does_not_break_the_batch(tmp_path, bad):
    _assets(tmp_path, 2)
    build_molecule_sdf(9, tmp_path.parent / f"{tmp_path.name}-outside.sdf")
    if bad == "MISSING_FILE":
        bad = _entry("assets/nope.sdf")
    elif bad == "ESCAPES":
        bad = _entry(f"../{tmp_path.name}-outside.sdf")
    elif bad == "BAD_FORMAT":
        bad = _entry("assets/m0.sdf", format=7)
    elif bad == "UNKNOWN_EXT":
        bad = _entry("assets/m0.sdf", format="stl")
    elif bad == "DIRECTORY":
        bad = _entry("assets")
    good1, good2 = _entry("assets/m0.sdf"), _entry("assets/m1.sdf")
    manifest = _write(tmp_path, [good1, bad, good2])
    with SessionLocal() as db:
        summary = benchmarks.load_benchmarks(db, manifest, tmp_path)
        n = (
            db.query(ModelOutput)
            .join(Task, ModelOutput.task_id == Task.id)
            .filter(Task.title.in_([good1["title"], good2["title"]]))
            .count()
        )
        db.rollback()
    assert summary["outputs"] == 2 and n == 2
    assert [f["index"] for f in summary["failed"]] == [1]
    assert summary["failed"][0]["error"]


def test_failed_entries_are_logged_at_error(tmp_path, caplog):
    _assets(tmp_path, 1)
    manifest = _write(tmp_path, [_entry("assets/nope.sdf")])
    with SessionLocal() as db, caplog.at_level("ERROR", logger="app.benchmarks"):
        summary = benchmarks.load_benchmarks(db, manifest, tmp_path)
        db.rollback()
    assert summary["outputs"] == 0 and len(summary["failed"]) == 1
    assert any("entry 0" in r.getMessage() and "nope.sdf" in r.getMessage() for r in caplog.records)


def test_a_clean_manifest_reports_no_failures(tmp_path):
    # Positive control: the summary keeps its three counts and gains an empty failure list.
    _assets(tmp_path, 2)
    manifest = _write(tmp_path, [_entry("assets/m0.sdf"), _entry("assets/m1.sdf")])
    with SessionLocal() as db:
        summary = benchmarks.load_benchmarks(db, manifest, tmp_path)
        db.rollback()
    assert summary == {"tasks": 2, "outputs": 2, "skipped": 0, "failed": []}


def test_a_manifest_that_is_not_a_list_still_raises(tmp_path):
    # The whole document is malformed, not one record: there is no batch to scope to.
    manifest = _write(tmp_path, {"entries": []})
    with SessionLocal() as db:
        with pytest.raises(ingest.IngestError):
            benchmarks.load_benchmarks(db, manifest, tmp_path)
        db.rollback()
