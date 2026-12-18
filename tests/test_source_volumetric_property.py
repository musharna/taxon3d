"""Property tests for scripts/source_volumetric.py.

The batch is driven with a fake session and a fake `ingest.register_output`, so each generated
case runs in microseconds and touches no database, storage or converter. Derandomized, as in
tests/test_property_fuzz.py, so a failure reproduces on every run.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.sourcing import VOLUMETRIC_DATASETS
from app.volume_convert import VolumeConvertError
from scripts import source_volumetric
from scripts.source_volumetric import (
    VOLUME_SUFFIXES,
    _volume_id,
    find_volumes,
    ingest_volumetric,
)

PROPS = settings(max_examples=150, derandomize=True, deadline=None)

# What happens to one item of the batch.
OUTCOMES = ("ok", "unconvertible", "convert_crash", "register_crash", "not_a_path", "score_crash")


class FakeDB:
    """Just enough of a Session for ingest_volumetric: the task lookup, commit and rollback."""

    def __init__(self, task=True):
        self.task = NS(id=7) if task else None
        self.commits = 0
        self.rollbacks = 0

    def execute(self, _stmt):
        task = self.task
        return NS(scalars=lambda: NS(first=lambda: task))

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _run(outcomes, *, dataset, modality, depiction, limit, score=True):
    """Run the batch over one item per outcome; return (report, db, register calls, converted)."""
    paths = [None if o == "not_a_path" else f"/v/{i}_{o}.nii.gz" for i, o in enumerate(outcomes)]
    by_path = dict(zip(paths, outcomes))
    converted, registered, scored = [], [], []

    def to_glb(path):
        converted.append(path)
        o = by_path[path]
        if o == "unconvertible":
            raise VolumeConvertError("no surface")
        if o == "convert_crash":
            raise RuntimeError("converter bug")
        return f"glb:{path}".encode()

    def register_output(db, **kw):
        registered.append(kw)
        if by_path[kw["data"].decode()[4:]] == "register_crash":
            raise ValueError("invalid asset")
        return NS(id=len(registered)), True

    def score_fn(db, out):
        scored.append(out.id)
        if by_path[registered[out.id - 1]["data"].decode()[4:]] == "score_crash":
            raise RuntimeError("scorer down")

    db = FakeDB()
    with mock.patch.object(source_volumetric.ingest, "register_output", register_output):
        report = ingest_volumetric(
            db,
            paths,
            dataset=dataset,
            to_glb=to_glb,
            score_fn=score_fn if score else None,
            task_title="t",
            modality=modality,
            depiction=depiction,
            limit=limit,
        )
    return report, db, registered, converted, scored, paths


batches = st.lists(st.sampled_from(OUTCOMES), max_size=8)
datasets = st.sampled_from(sorted(VOLUMETRIC_DATASETS))
modalities = st.one_of(st.none(), st.sampled_from(["MRI", "CT", "X-ray", "μCT"]))
depictions = st.sampled_from(["root_system", "whole_plant", "leaf"])
limits = st.one_of(st.none(), st.integers(min_value=0, max_value=10))


@PROPS
@given(batches, datasets, modalities, depictions, limits)
def test_every_attempted_volume_is_counted_exactly_once(outcomes, dataset, modality, dep, limit):
    report, db, registered, converted, _scored, paths = _run(
        outcomes, dataset=dataset, modality=modality, depiction=dep, limit=limit
    )
    attempted = outcomes[:limit]
    assert report["hosted"] + report["skipped"] + report["errors"] == len(attempted)
    assert report["skipped"] == attempted.count("unconvertible")
    assert report["errors"] == sum(
        attempted.count(o) for o in ("convert_crash", "register_crash", "not_a_path")
    )
    # A scorer failure never un-hosts the volume.
    assert report["hosted"] == attempted.count("ok") + attempted.count("score_crash")
    assert sum(report["by_depiction"].values()) == report["hosted"]
    assert set(report["by_depiction"]) <= {dep}
    # Only the first `limit` items are converted, in order; a non-path is never handed over.
    assert converted == [p for p in paths[:limit] if p is not None]
    assert len(registered) == len(converted) - attempted.count("unconvertible") - attempted.count(
        "convert_crash"
    )


@PROPS
@given(batches, datasets, modalities, depictions, limits)
def test_commits_and_rollbacks_match_the_report(outcomes, dataset, modality, dep, limit):
    report, db, *_ = _run(outcomes, dataset=dataset, modality=modality, depiction=dep, limit=limit)
    attempted = outcomes[:limit]
    scored = dep == "whole_plant"
    score_ok = attempted.count("ok") if scored else 0
    score_failed = attempted.count("score_crash") if scored else 0
    assert db.commits == report["hosted"] + score_ok
    assert db.rollbacks == report["errors"] + score_failed


@PROPS
@given(batches, datasets, modalities, depictions, limits)
def test_scorer_runs_only_on_hosted_whole_plants(outcomes, dataset, modality, dep, limit):
    report, _db, _reg, _conv, scored, _paths = _run(
        outcomes, dataset=dataset, modality=modality, depiction=dep, limit=limit
    )
    assert len(scored) == (report["hosted"] if dep == "whole_plant" else 0)


@PROPS
@given(batches, datasets, modalities, depictions, limits)
def test_every_registration_carries_the_one_source(outcomes, dataset, modality, dep, limit):
    _report, _db, registered, *_ = _run(
        outcomes, dataset=dataset, modality=modality, depiction=dep, limit=limit
    )
    meta_d = VOLUMETRIC_DATASETS[dataset]
    expected_modality = modality if modality is not None else meta_d["modality"]
    source = f"{expected_modality.lower()}:{dataset}"
    for kw in registered:
        assert kw["source"] == kw["generator_slug"] == source
        assert kw["generator_name"] == meta_d["name"]
        assert kw["ext"] == "glb"
        assert kw["meta"]["modality"] == expected_modality
        assert kw["meta"]["dataset"] == dataset
        assert kw["meta"]["depiction"] == dep
        assert kw["title"].startswith(f"{meta_d['name']} — ")
        assert not kw["title"].lower().endswith((".nii", ".gz"))


@PROPS
@given(st.integers(max_value=-1), batches)
def test_a_negative_limit_converts_nothing_and_raises(limit, outcomes):
    with pytest.raises(ValueError, match="limit"):
        _run(outcomes, dataset="ipk-barley-mri", modality=None, depiction="x", limit=limit)


def test_unknown_task_raises_before_any_conversion():
    db = FakeDB(task=False)
    seen = []
    with pytest.raises(RuntimeError, match="subject task not found"):
        ingest_volumetric(
            db,
            ["/v/a.nii"],
            dataset="ipk-barley-mri",
            to_glb=seen.append,
            task_title="nope",
        )
    assert seen == [] and db.commits == 0


def test_unknown_dataset_raises_before_any_conversion():
    seen = []
    with pytest.raises(KeyError):
        ingest_volumetric(
            FakeDB(), ["/v/a.nii"], dataset="no-such", to_glb=seen.append, task_title="t"
        )
    assert seen == []


# --- volume ids and discovery -------------------------------------------------------------------

stems = st.text(
    alphabet=st.characters(
        whitelist_categories=("L", "N"), whitelist_characters="_-. ", max_codepoint=0x2FFF
    ),
    min_size=1,
    max_size=20,
).filter(lambda s: s.strip(". ") == s and s not in {".", ".."})


def _any_case(draw_bools, suffix):
    return "".join(c.upper() if b else c for c, b in zip(suffix, draw_bools))


@PROPS
@given(stems, st.sampled_from(VOLUME_SUFFIXES), st.lists(st.booleans(), min_size=7, max_size=7))
def test_volume_id_strips_exactly_the_volume_extension(stem, suffix, case):
    # Only the one volume extension goes, in whatever case: never a dot inside the stem
    # ('v1.2'), never a second extension ('x.nii.nii.gz' -> 'x.nii').
    assert _volume_id(f"/data/scans/{stem}{_any_case(case, suffix)}") == stem


@PROPS
@given(stems, st.sampled_from([".obj", ".glb", ".txt", ""]))
def test_volume_id_of_a_non_volume_is_its_stem(stem, ext):
    assert _volume_id(f"/x/{stem}{ext}") == Path(f"/x/{stem}{ext}").stem


names = st.tuples(
    stems,
    st.sampled_from([*VOLUME_SUFFIXES, ".TIF", ".NII.GZ", ".Nii", ".obj", ".gz", ".txt", ""]),
).map("".join)


@settings(max_examples=60, derandomize=True, deadline=None)
@given(st.sets(names, max_size=8), st.booleans())
def test_find_volumes_is_every_volume_once_in_order(file_names, nested):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        base = root / "sub" if nested else root
        base.mkdir(exist_ok=True)
        for n in file_names:
            (base / n).write_bytes(b"x")
        found = find_volumes(root)
    expected = sorted(str(base / n) for n in file_names if n.lower().endswith(VOLUME_SUFFIXES))
    assert found == expected
    assert len(found) == len(set(found))
