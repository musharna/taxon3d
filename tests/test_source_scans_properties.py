"""Hypothesis properties of scripts/source_scans.py.

`ingest_scans` runs here against a recording stand-in for the session and for
`ingest.register_output`, so each example is pure Python: no database, no storage, no scorer.
The properties are the module's contract: every file in the first `limit` lands in exactly one
report bucket, in order; one file's failure, whatever it is and whatever its name, never ends
the batch; a hosted file carries its dataset's provenance; and its title fits the column.
`main()`'s discovery runs on real temporary directories with the ingest itself stubbed.

Derandomized and bounded with no example database, like tests/test_property_fuzz.py.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.ingest import IngestError
from app.mesh_convert import MeshConvertError
from app.points_convert import PointsConvertError
from app.sourcing import SCAN_DATASETS
from scripts import source_scans
from scripts.source_scans import _TITLE_WIDTH, _log, _non_negative_int, _text, ingest_scans

PROPS = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

# Lone surrogates included: that is how a non-UTF-8 file name reaches Python on Linux.
ANY_CHAR = st.characters(exclude_categories=())
NAME_CHAR = st.characters(exclude_categories=(), exclude_characters="/\x00")

OUTCOMES = ("ok", "cloud", "convert_error", "register_error", "commit_error", "score_error")
BUCKET = {
    "ok": "hosted",
    "score_error": "hosted",
    "cloud": "skipped_pointcloud",
    "convert_error": "errors",
    "register_error": "errors",
    "commit_error": "errors",
}


class _Session:
    """Records commits and rollbacks; the provenance commit of a scripted path raises."""

    def __init__(self, task, fail_commit_for):
        self.task = task
        self.events = []
        self.current = None
        self.fail_commit_for = fail_commit_for

    def execute(self, _stmt):
        return NS(scalars=lambda: NS(first=lambda: self.task))

    def commit(self):
        self.events.append(("commit", self.current))
        if self.current in self.fail_commit_for:
            self.fail_commit_for.discard(self.current)
            raise RuntimeError(f"commit refused for {self.current}")

    def rollback(self):
        self.events.append(("rollback", self.current))


def _strict_utf8_stdout():
    return contextlib.redirect_stdout(
        io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict", write_through=True)
    )


@st.composite
def batches(draw):
    n = draw(st.integers(0, 8))
    names = draw(st.lists(st.text(NAME_CHAR, min_size=1, max_size=260), min_size=n, max_size=n))
    exts = draw(
        st.lists(st.sampled_from([".ply", ".OBJ", ".xyz", ".glb", ""]), min_size=n, max_size=n)
    )
    paths = [f"/data/{i}/{name}{ext}" for i, (name, ext) in enumerate(zip(names, exts))]
    outcomes = draw(st.lists(st.sampled_from(OUTCOMES), min_size=n, max_size=n))
    limit = draw(st.one_of(st.none(), st.integers(0, 10)))
    return paths, outcomes, limit


@PROPS
@given(
    batch=batches(),
    dataset=st.sampled_from(sorted(SCAN_DATASETS)),
    render=st.sampled_from(["mesh", "points"]),
    scored=st.booleans(),
)
def test_every_file_lands_in_one_bucket_and_none_ends_the_batch(batch, dataset, render, scored):
    paths, outcomes, limit = batch
    plan = dict(zip(paths, outcomes))
    # Two paths of one batch can coincide only by index, which the generator rules out.
    assert len(plan) == len(paths)
    taken = paths if limit is None else paths[:limit]
    task = NS(id=7)
    db = _Session(task, {p for p in taken if plan[p] == "commit_error"})
    converted, registered, scored_titles = [], [], []

    def to_glb(path):
        converted.append(path)
        db.current = path
        kind = plan[path]
        if kind == "cloud":
            raise MeshConvertError(f"{path}: point-cloud / no faces")
        if kind == "convert_error":
            raise PointsConvertError(f"{path}: no vertices \udcff")
        return f"glb:{path}".encode("utf-8", "surrogatepass")

    def register_output(_db, **kw):
        registered.append(kw)
        if plan[db.current] == "register_error":
            raise IngestError(f"{db.current}: invalid asset")
        return NS(id=len(registered), path=db.current, **{"source": None}), True

    def score_fn(_db, out):
        scored_titles.append(out.path)
        if plan[out.path] == "score_error":
            raise RuntimeError(f"scorer down for {out.path}")

    with (
        mock.patch.object(source_scans.ingest, "register_output", register_output),
        _strict_utf8_stdout(),
    ):
        report = ingest_scans(
            db,
            paths,
            dataset=dataset,
            to_glb=to_glb,
            score_fn=score_fn if scored else None,
            limit=limit,
            render_kind=render,
        )

    expected = {"hosted": 0, "skipped_pointcloud": 0, "errors": 0}
    for p in taken:
        expected[BUCKET[plan[p]]] += 1
    hosted = expected["hosted"]
    assert report == {**expected, "by_depiction": {"whole_plant": hosted} if hosted else {}}
    assert converted == taken  # the first `limit` files, in order, each once
    hosted_paths = [p for p in taken if BUCKET[plan[p]] == "hosted"]
    assert scored_titles == (hosted_paths if scored else [])

    reached = [p for p in taken if plan[p] not in ("cloud", "convert_error")]
    assert len(registered) == len(reached)
    meta_d = SCAN_DATASETS[dataset]
    for p, kw in zip(reached, registered):
        scan_id = _text(Path(p).stem)
        assert kw["task_id"] == 7
        assert kw["generator_slug"] == f"scan:{dataset}"
        assert kw["generator_name"] == meta_d["name"]
        assert kw["ext"] == "glb"
        assert kw["data"] == f"glb:{p}".encode("utf-8", "surrogatepass")
        assert kw["meta"] == {
            "depiction": "whole_plant",
            "dataset": dataset,
            "scan_id": scan_id,
            "render": render,
        }
        assert kw["title"] == scan_id[:_TITLE_WIDTH]
        assert 1 <= len(kw["title"]) <= _TITLE_WIDTH
        kw["title"].encode("utf-8")  # storable: no lone surrogate reaches the database

    # Every failed file was rolled back, and so was every failed score.
    rolled_back = [p for kind, p in db.events if kind == "rollback"]
    assert rolled_back == [
        p
        for p in taken
        if plan[p] in ("convert_error", "register_error", "commit_error")
        or (scored and plan[p] == "score_error")
    ]


@PROPS
@given(dataset=st.sampled_from(sorted(SCAN_DATASETS)), n=st.integers(1, 4))
def test_a_hosted_output_carries_its_datasets_provenance(dataset, n):
    outs = []

    def register_output(_db, **kw):
        outs.append(NS(id=len(outs) + 1))
        return outs[-1], True

    with mock.patch.object(source_scans.ingest, "register_output", register_output):
        report = ingest_scans(
            _Session(NS(id=1), set()),
            [f"/d/s{i}.ply" for i in range(n)],
            dataset=dataset,
            to_glb=lambda p: b"glb",
        )
    assert report["hosted"] == n
    meta_d = SCAN_DATASETS[dataset]
    for out in outs:
        assert (out.source, out.license, out.attribution, out.external_url) == (
            dataset,
            meta_d["license"],
            meta_d["attribution"],
            meta_d["url"],
        )


@PROPS
@given(limit=st.integers(max_value=-1))
def test_any_negative_limit_is_refused_before_any_file_is_read(limit):
    calls = []
    with pytest.raises(ValueError, match=rf"^limit must be >= 0, got {limit}$"):
        ingest_scans(
            _Session(NS(id=1), set()),
            ["/a.ply"],
            dataset="plant3d",
            to_glb=calls.append,
            limit=limit,
        )
    assert calls == []


def test_an_unknown_task_is_refused_before_any_file_is_read():
    calls = []
    db = _Session(None, set())
    with pytest.raises(RuntimeError, match=r"^subject task not found: 'Nope'$"):
        ingest_scans(db, ["/a.ply"], dataset="plant3d", to_glb=calls.append, task_title="Nope")
    assert calls == [] and db.events == []


# --- the text helpers ------------------------------------------------------------------------


@PROPS
@given(s=st.text(ANY_CHAR, max_size=50))
def test_text_is_total_idempotent_and_always_storable(s):
    t = _text(s)
    t.encode("utf-8")
    assert _text(t) == t


@PROPS
@given(s=st.text(st.characters(), max_size=50))
def test_text_leaves_valid_unicode_unchanged(s):
    assert _text(s) == s


@PROPS
@given(raw=st.binary(max_size=40))
def test_text_of_a_file_name_decodes_what_is_utf8_and_escapes_the_rest(raw):
    t = _text(os.fsdecode(raw))
    try:
        assert t == raw.decode("utf-8")
    except UnicodeDecodeError:
        assert "\\udc" in t


@PROPS
@given(
    s=st.text(ANY_CHAR, max_size=50),
    enc=st.sampled_from(["utf-8", "ascii", "latin-1", "cp1252"]),
)
def test_log_never_raises_whatever_stdout_can_encode(s, enc):
    buf = io.BytesIO()
    stream = io.TextIOWrapper(buf, encoding=enc, write_through=True)  # held: GC would close buf
    with contextlib.redirect_stdout(stream):
        _log(s)
    out = buf.getvalue().decode(enc)
    assert out.endswith("\n")
    try:
        s.encode(enc)
    except UnicodeEncodeError:
        return
    assert out == s + "\n"  # text stdout can hold is printed as it is


@PROPS
@given(n=st.integers(-(10**6), 10**6))
def test_non_negative_int_accepts_exactly_the_counts(n):
    if n >= 0:
        assert _non_negative_int(str(n)) == n
    else:
        with pytest.raises(argparse.ArgumentTypeError, match=rf"^must be >= 0, got {n}$"):
            _non_negative_int(str(n))


@pytest.mark.parametrize("value", ["", "1.5", "ten", "0x10", "--"])
def test_non_negative_int_refuses_a_non_integer_like_int_does(value):
    with pytest.raises(argparse.ArgumentTypeError, match=r"^invalid int value: "):
        _non_negative_int(value)


# --- main(): discovery ------------------------------------------------------------------------

SCAN_EXTS = {"mesh": {".obj", ".ply", ".glb"}, "points": {".ply", ".xyz"}}


@st.composite
def trees(draw):
    stems = draw(
        st.lists(st.text("abcxyz", min_size=1, max_size=4), min_size=0, max_size=6, unique=True)
    )
    files = []
    for stem in stems:
        ext = draw(st.sampled_from([".obj", ".ply", ".glb", ".xyz", ".txt", ".pcd", ""]))
        ext = "".join(c.upper() if draw(st.booleans()) else c for c in ext)
        sub = draw(st.sampled_from(["", "d1/", "d1/d2/"]))
        files.append(f"{sub}{stem}{ext}")
    return files


@settings(PROPS, max_examples=60)
@given(files=trees(), render=st.sampled_from(["mesh", "points"]), limit=st.integers(0, 20))
def test_main_hands_on_every_scan_file_once_in_sorted_order(files, render, limit):
    seen = {}

    def fake_ingest(db, meshes, **kw):
        seen.update(meshes=list(meshes), **kw)
        return {"hosted": 0}

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for f in files:
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_bytes(b"")
        argv = ["source_scans.py", "--dataset", "plant3d", "--dir", d, "--no-score"]
        argv += ["--render", render, "--limit", str(limit)]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(source_scans, "ingest_scans", fake_ingest),
            mock.patch("app.database.SessionLocal", lambda: NS(close=lambda: None)),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            rc = source_scans.main()
        expected = sorted(
            str(root / f) for f in files if Path(f).suffix.lower() in SCAN_EXTS[render]
        )
    if expected:
        assert rc == 0
        assert seen["meshes"] == expected
        assert (seen["limit"], seen["render_kind"], seen["score_fn"]) == (limit, render, None)
        assert seen["task_title"] == source_scans.TOMATO_TITLE
        assert out.getvalue() == "{'hosted': 0}\n"
    else:
        assert rc == 1 and seen == {}
        assert out.getvalue().startswith("no ")
