"""Hypothesis property tests for app/benchmarks.py.

Properties the module documents:

- load_manifest either returns the parsed list unchanged or raises IngestError, whatever JSON
  it is given ("Raises on malformed entries"), and reads UTF-8 with or without a BOM.
- entry["file"] is resolved relative to assets_dir and never reaches outside it.
- load_benchmarks partitions the manifest: every entry is counted once, as a new output, a
  dedup skip or a failure; failures are exactly the bad entries; "tasks" counts the distinct
  titles that loaded; and a failed entry leaves no Task behind.

Derandomized, bounded, no example database: the same run every time. No network, GPU,
Blender or subprocess; the DB is the suite's throwaway SQLite, rolled back per example.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app import benchmarks, ingest
from app.database import SessionLocal
from app.models import Task
from app.molec_gen import build_molecule_sdf
from app.seed import seed_all


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(300)
SLOW = _settings(40)

_leaf = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-3, 70),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=12),
)
_json = st.recursive(
    _leaf,
    lambda kids: (
        st.lists(kids, max_size=4) | st.dictionaries(st.text(max_size=8), kids, max_size=4)
    ),
    max_leaves=20,
)
# Entries that are sometimes valid: every required field present, each one a string or not.
_maybe_entry = st.fixed_dictionaries(
    {f: st.one_of(st.text(max_size=10), _leaf) for f in benchmarks.REQUIRED_FIELDS},
    optional={"source": st.text(max_size=8), "license": st.text(max_size=8)},
)
_valid_entry = st.fixed_dictionaries({f: st.text(max_size=16) for f in benchmarks.REQUIRED_FIELDS})


@pytest.fixture(scope="module", autouse=True)
def _seeded():
    seed_all(force=True)


@pytest.fixture(scope="module")
def bench_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("bench")
    (root / "assets").mkdir()
    for i in range(3):
        build_molecule_sdf(i + 1, root / "assets" / f"good{i}.sdf")
    (root / "assets" / "bad.sdf").write_bytes(b"not a molfile")
    build_molecule_sdf(9, root.parent / f"{root.name}-outside.sdf")
    return root


def _write(dirpath: Path, doc, *, encoding: str = "utf-8", ensure_ascii: bool = True) -> Path:
    path = dirpath / f"manifest-{uuid.uuid4().hex}.json"
    path.write_bytes(json.dumps(doc, ensure_ascii=ensure_ascii).encode(encoding))
    return path


# --- load_manifest --------------------------------------------------------------------------


@FAST
@given(doc=st.one_of(_json, st.lists(st.one_of(_maybe_entry, _json), max_size=4)))
def test_load_manifest_returns_the_list_or_raises_ingest_error(bench_dir, doc):
    path = _write(bench_dir, doc)
    try:
        got = benchmarks.load_manifest(path)
    except ingest.IngestError:
        ok = isinstance(doc, list) and all(
            isinstance(e, dict)
            and all(isinstance(e.get(f), str) for f in benchmarks.REQUIRED_FIELDS)
            for e in doc
        )
        assert not ok, "a manifest of valid entries was refused"
        return
    finally:
        path.unlink()
    assert got == doc
    for e in got:
        assert isinstance(e, dict)
        assert all(isinstance(e[f], str) for f in benchmarks.REQUIRED_FIELDS)


@FAST
@given(
    entries=st.lists(_valid_entry, max_size=3),
    encoding=st.sampled_from(["utf-8", "utf-8-sig"]),
    ensure_ascii=st.booleans(),
)
def test_load_manifest_round_trips_any_text_in_utf8(bench_dir, entries, encoding, ensure_ascii):
    path = _write(bench_dir, entries, encoding=encoding, ensure_ascii=ensure_ascii)
    try:
        assert benchmarks.load_manifest(path) == entries
    finally:
        path.unlink()


# --- the asset path stays inside assets_dir -------------------------------------------------

_segment = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="/\x00"),
    min_size=1,
    max_size=6,
).filter(lambda s: s not in (".", ".."))
_any_file = st.one_of(
    st.text(alphabet=st.characters(blacklist_characters="\x00"), max_size=24),
    st.lists(st.sampled_from(["..", ".", "a", "b", "", "/"]), max_size=8).map("/".join),
)


@FAST
@given(file=_any_file, base=st.sampled_from(["ABS", "app/data/benchmarks", ".", "x/../y"]))
def test_asset_path_never_leaves_assets_dir(bench_dir, file, base):
    assets_dir = bench_dir if base == "ABS" else Path(base)
    root = os.path.abspath(assets_dir)
    try:
        path = benchmarks._asset_path(assets_dir, file)
    except ingest.IngestError as exc:
        assert "outside the assets directory" in str(exc)
        return
    assert os.path.commonpath([root, str(path)]) == root


@FAST
@given(parts=st.lists(_segment, min_size=1, max_size=4))
def test_a_plain_relative_file_resolves_under_assets_dir(bench_dir, parts):
    rel = "/".join(parts)
    assert benchmarks._asset_path(bench_dir, rel) == bench_dir / rel


# --- load_benchmarks partitions the manifest ------------------------------------------------

GOOD = ("good0", "good1", "good2")
BAD = ("bad_asset", "missing", "escape", "not_object", "missing_field", "not_string", "dir")


@SLOW
@given(
    plan=st.lists(
        st.tuples(
            st.sampled_from(GOOD + BAD),
            st.integers(0, 2),  # title pool index: shared titles group into one Task
            st.integers(0, 1),  # generator pool index: dedup is per (task, generator)
        ),
        max_size=6,
    )
)
def test_load_benchmarks_counts_every_entry_once(bench_dir, plan):
    tag = uuid.uuid4().hex[:8]

    def entry(kind: str, t: int, g: int):
        title = f"prop {tag} {'good' if kind in GOOD else 'bad'} {t}"
        e = {
            "task_slug": f"prop-{tag}-{t}",
            "category": "molecules",
            "title": title,
            "prompt": "property benchmark",
            "generator_slug": f"prop-gen-{tag}-{g}",
            "file": f"assets/{kind}.sdf",
            "format": "sdf",
        }
        if kind == "bad_asset":
            e["file"] = "assets/bad.sdf"
        elif kind == "missing":
            e["file"] = "assets/nope.sdf"
        elif kind == "escape":
            e["file"] = f"../{bench_dir.name}-outside.sdf"
        elif kind == "not_object":
            return [title]
        elif kind == "missing_field":
            del e["format"]
        elif kind == "not_string":
            e["format"] = 3
        elif kind == "dir":
            e["file"] = "assets"
        return e

    entries = [entry(*p) for p in plan]
    manifest = _write(bench_dir, entries)
    good_idx = [i for i, (k, _, _) in enumerate(plan) if k in GOOD]
    bad_idx = [i for i, (k, _, _) in enumerate(plan) if k in BAD]
    distinct_outputs = {(plan[i][0], plan[i][1], plan[i][2]) for i in good_idx}
    good_titles = {entries[i]["title"] for i in good_idx}
    bad_titles = {f"prop {tag} bad {t}" for t in range(3)}
    try:
        with SessionLocal() as db:
            summary = benchmarks.load_benchmarks(db, manifest, bench_dir)
            present = set(
                db.execute(
                    select(Task.title).where(Task.title.in_(good_titles | bad_titles))
                ).scalars()
            )
            db.rollback()
    finally:
        manifest.unlink()

    assert summary["outputs"] + summary["skipped"] + len(summary["failed"]) == len(entries)
    assert [f["index"] for f in summary["failed"]] == bad_idx
    assert all(f["error"] for f in summary["failed"])
    assert summary["outputs"] == len(distinct_outputs)
    assert summary["tasks"] == len(good_titles)
    assert present == good_titles  # no failed entry left a Task behind
