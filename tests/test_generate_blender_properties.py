"""Property tests for `scripts.generate_blender.ingest_blender`'s batch accounting.

The database and `ingest.register_output` are replaced by recording stand-ins, so each example
runs in microseconds and the invariants are about the loop itself: every path in the window is
reported exactly once, one bad path never touches another, and every hosted output is registered
with Blender's provenance under its file's stem.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.mesh_convert import MeshConvertError
from scripts import generate_blender
from scripts.generate_blender import BLENDER_LICENSE, BLENDER_URL, ingest_blender

PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# What happens to one path: hosted; skipped by the converter; an error in the converter, in
# registration or in the provenance commit; hosted with a scorer that raises; or no path at all.
OUTCOMES = ["ok", "convert", "read_error", "register_error", "commit_error", "score_error", "none"]

# Filenames: arbitrary unicode stems (no separators, no leading dot) with a .glb suffix.
STEMS = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="/\x00."),
    min_size=1,
    max_size=12,
)


class FakeDB:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.commits = 0
        self.rollbacks = 0
        self.current = None  # the outcome of the path being ingested
        self.task_lookups = 0

    def execute(self, _stmt):
        self.task_lookups += 1
        return NS(scalars=lambda: NS(first=lambda: NS(id=7)))

    def commit(self):
        if self.current == "commit_error":
            self.current = None
            raise RuntimeError("commit failed")
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _run(paths, outcomes, limit, variant="tomato"):
    db = FakeDB(outcomes)
    registered = []
    scored = []
    window = list(zip(paths, outcomes))[:limit]
    # The converter's script: a None path never reaches it.
    queue = [o for p, o in window if p is not None]

    def to_glb(p):
        o = queue.pop(0)
        db.current = o
        if o == "convert":
            raise MeshConvertError("not a mesh")
        if o == "read_error":
            raise OSError("unreadable")
        return b"glb:" + Path(p).stem.encode()

    def register_output(db_, **kw):
        assert db_ is db
        if db.current == "register_error":
            raise ValueError("refused")
        out = NS(id=len(registered) + 1, outcome=db.current, **kw)
        registered.append(out)
        return out, True

    def score_fn(db_, out):
        scored.append(out.id)
        if out.outcome == "score_error":
            raise RuntimeError("scorer down")

    with mock.patch.object(generate_blender.ingest, "register_output", register_output):
        report = ingest_blender(
            db, paths, to_glb=to_glb, score_fn=score_fn, variant=variant, limit=limit
        )
    return report, db, registered, scored, window


@st.composite
def batches(draw):
    n = draw(st.integers(0, 8))
    outcomes = draw(st.lists(st.sampled_from(OUTCOMES), min_size=n, max_size=n))
    stems = draw(st.lists(STEMS, min_size=n, max_size=n))
    paths = [None if o == "none" else f"/out/{s}.glb" for o, s in zip(outcomes, stems)]
    limit = draw(st.one_of(st.none(), st.integers(0, n + 2)))
    return paths, outcomes, limit


@PROPS
@given(batches(), STEMS)
def test_every_path_in_the_window_is_reported_exactly_once(batch, variant):
    paths, outcomes, limit = batch
    report, db, registered, scored, window = _run(paths, outcomes, limit, variant)
    kinds = [o for _p, o in window]
    hosted = sum(k in ("ok", "score_error") for k in kinds)
    skipped = kinds.count("convert")
    errors = len(kinds) - hosted - skipped
    assert report == {
        "hosted": hosted,
        "skipped": skipped,
        "errors": errors,
        "by_variant": {variant: hosted} if hosted else {},
    }
    assert db.task_lookups == 1
    # The scorer runs once per hosted output, in order, and nowhere else.
    hosted_ids = [o.id for o in registered if o.outcome in ("ok", "score_error")]
    assert scored == hosted_ids
    # Every failure after the converter is followed by exactly one rollback.
    assert db.rollbacks == sum(
        k in ("read_error", "register_error", "commit_error", "score_error", "none") for k in kinds
    )
    # Provenance is committed for each hosted output, and the score too when it succeeds.
    assert db.commits == 2 * kinds.count("ok") + kinds.count("score_error")


@PROPS
@given(batches())
def test_every_registration_carries_blender_provenance_under_its_stem(batch):
    paths, outcomes, limit = batch
    _report, _db, registered, _scored, window = _run(paths, outcomes, limit)
    # Registration is reached by every path the converter accepts; one it refuses is not stored.
    stored = [Path(p).stem for p, o in window if o in ("ok", "score_error", "commit_error")]
    assert [o.title for o in registered] == stored
    for o in registered:
        assert o.data == b"glb:" + o.title.encode()
        assert o.task_id == 7
        assert o.generator_slug == "blender"
        assert o.ext == "glb"
        assert o.source == "procedural:blender"
        assert o.meta == {"depiction": "whole_plant", "variant": "tomato", "render": "mesh"}
    for o in registered:
        if o.outcome in ("ok", "score_error"):
            assert (o.license, o.external_url) == (BLENDER_LICENSE, BLENDER_URL)


@PROPS
@given(st.lists(STEMS, max_size=5), st.integers(max_value=-1))
def test_a_negative_limit_is_refused_before_anything_is_read(stems, limit):
    db = FakeDB([])
    to_glb = mock.Mock()
    with pytest.raises(ValueError, match=f"limit must be >= 0 or None, got {limit}"):
        ingest_blender(db, [f"{s}.glb" for s in stems], to_glb=to_glb, limit=limit)
    assert db.task_lookups == 0
    to_glb.assert_not_called()


@pytest.mark.parametrize(
    "limit, expected",
    [(None, 12), (0, 0), (1, 1), (10, 10), (11, 11), (12, 12), (13, 12)],
)
def test_limit_boundaries_table(limit, expected):
    paths = [f"/out/t{i}.glb" for i in range(12)]
    report, *_ = _run(paths, ["ok"] * 12, limit)
    assert report["hosted"] == expected


def test_default_limit_is_ten():
    paths = [f"/out/t{i}.glb" for i in range(12)]
    db = FakeDB([])
    with mock.patch.object(
        generate_blender.ingest,
        "register_output",
        lambda db_, **kw: (NS(id=1, **kw), True),
    ):
        report = ingest_blender(db, paths, to_glb=lambda p: b"x")
    assert report["hosted"] == 10
