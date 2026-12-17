"""Invariants of `scripts/generate_partcrafter.py`: the batch report, the crop registry, and the
Blender decimate script.

`ingest_partcrafter` promises "one asset never aborts the batch". The property test drives it with
a fake session and a fake `register_output` over arbitrary sequences of per-item outcomes and
checks that every item is counted exactly once, that only committed items count as hosted, and
that every failure is rolled back. The real-DB tests at the end pin the edges against SQLite.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path, PurePosixPath
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import trimesh
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app import ingest
from app.database import SessionLocal, init_db
from app.mesh_convert import MeshConvertError
from app.models import Category, ModelOutput, Task
from scripts import generate_partcrafter as gp

PROPS = settings(
    max_examples=200,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

OUTCOMES = (
    "ok",  # hosted, scored
    "convert_skip",  # to_glb raises MeshConvertError → skipped
    "convert_crash",  # to_glb raises something else → error
    "register_fail",  # register_output raises → error
    "commit_fail",  # provenance commit raises → error
    "score_fail",  # scoring raises → still hosted
    "malformed",  # the item itself is not a (path, n_parts) pair → error
)
MALFORMED = (None, ("only-one",), ("a", 1, "extra"), 7)


class FakeDB:
    def __init__(self, task_found=True):
        self.task = SimpleNamespace(id=1) if task_found else None
        self.pending = None
        self.commits = 0
        self.rollbacks = 0

    def execute(self, _stmt):
        task = self.task
        return SimpleNamespace(scalars=lambda: SimpleNamespace(first=lambda: task))

    def commit(self):
        if self.pending == "commit_fail":
            raise RuntimeError("database is locked")
        self.commits += 1

    def rollback(self):
        self.pending = None
        self.rollbacks += 1


def _run(outcomes, variant="v", score=True, db=None):
    db = db or FakeDB()
    items = [
        MALFORMED[i % len(MALFORMED)] if k == "malformed" else (f"{i}:{k}", i + 1)
        for i, k in enumerate(outcomes)
    ]
    hosted_outs = []

    def to_glb(path):
        kind = path.split(":", 1)[1]
        if kind == "convert_skip":
            raise MeshConvertError("not a mesh")
        if kind == "convert_crash":
            raise OSError("unreadable")
        return kind.encode()

    def register_output(db_, **kw):
        kind = kw["data"].decode()
        if kind == "register_fail":
            raise ValueError("validate_asset rejected it")
        db_.pending = kind
        out = SimpleNamespace(id=len(hosted_outs) + 100, kind=kind, meta=kw["meta"], kw=kw)
        hosted_outs.append(out)
        return out, True

    def score_fn(db_, out):
        if out.kind == "score_fail":
            raise RuntimeError("scorer unreachable")

    with mock.patch.object(ingest, "register_output", register_output):
        report = gp.ingest_partcrafter(
            db,
            items,
            to_glb=to_glb,
            score_fn=score_fn if score else None,
            variant=variant,
        )
    return report, db, hosted_outs


@PROPS
@given(st.lists(st.sampled_from(OUTCOMES), max_size=12), st.text(max_size=20), st.booleans())
def test_every_item_is_counted_exactly_once(outcomes, variant, score):
    report, db, outs = _run(outcomes, variant=variant, score=score)
    n = len(outcomes)
    hosted = sum(k in ("ok", "score_fail") for k in outcomes)
    skipped = outcomes.count("convert_skip")
    assert report["hosted"] + report["skipped"] + report["errors"] == n
    assert report["hosted"] == hosted
    assert report["skipped"] == skipped
    assert report["errors"] == n - hosted - skipped
    assert report["by_variant"] == ({variant: hosted} if hosted else {})
    # Each failure past the convert step is rolled back (a scoring failure included).
    rolled = sum(
        k in ("convert_crash", "register_fail", "commit_fail", "score_fail", "malformed")
        for k in outcomes
    )
    if not score:
        rolled -= outcomes.count("score_fail")
    assert db.rollbacks == rolled


@PROPS
@given(st.lists(st.sampled_from(OUTCOMES), max_size=12))
def test_hosted_items_carry_partcrafter_provenance(outcomes):
    _report, _db, outs = _run(outcomes)
    for out in outs:
        if out.kind == "commit_fail":
            continue
        assert out.source == "frontier:partcrafter"
        assert out.license == gp.PARTCRAFTER_LICENSE
        assert out.external_url == gp.PARTCRAFTER_URL
        n_parts = out.meta["n_parts"]
        assert f"({n_parts} parts)" in out.attribution
        assert out.kw["title"] == f"PartCrafter recon ({n_parts} parts)"
        assert out.kw["generator_slug"] == "partcrafter" and out.kw["ext"] == "glb"
        assert out.meta["self_hosted"] is True and out.meta["modality"] == "part-based"


@pytest.mark.parametrize("bad", MALFORMED, ids=repr)
def test_a_malformed_item_does_not_abort_the_batch(bad):
    """Regression: the (path, n_parts) unpack ran outside the per-item guard, so one bad entry
    raised out of the loop and every later item was never hosted."""
    db = FakeDB()
    seen = []

    def register_output(db_, **kw):
        seen.append(kw["data"])
        return SimpleNamespace(id=1), True

    with mock.patch.object(ingest, "register_output", register_output):
        report = gp.ingest_partcrafter(
            db, [bad, ("good.glb", 3)], to_glb=lambda p: p.encode(), variant="v"
        )
    assert seen == [b"good.glb"]  # positive control: the valid item after it is hosted
    assert report == {"hosted": 1, "skipped": 0, "errors": 1, "by_variant": {"v": 1}}


def test_missing_task_raises_before_touching_any_item():
    calls = []
    with pytest.raises(RuntimeError, match="subject task not found"):
        gp.ingest_partcrafter(
            FakeDB(task_found=False), iter([("x", 1)]), to_glb=calls.append, task_title="nope"
        )
    assert calls == []


def test_items_may_be_a_one_shot_iterator():
    report, _db, _outs = _run([])
    assert report == {"hosted": 0, "skipped": 0, "errors": 0, "by_variant": {}}
    with mock.patch.object(
        ingest, "register_output", lambda db_, **kw: (SimpleNamespace(id=1), True)
    ):
        report = gp.ingest_partcrafter(
            FakeDB(), (p for p in [("a", 1), ("b", 2)]), to_glb=str.encode, variant="v"
        )
    assert report["hosted"] == 2


# --- the crop registry ---------------------------------------------------------------------------


@pytest.mark.parametrize("crop", sorted(gp.CROPS))
def test_crop_entries_are_well_formed(crop):
    entry = gp.CROPS[crop]
    assert set(entry) == {"task_title", "image", "tag"}
    # tag names the output subdir PartCrafter writes into, under the work dir.
    tag = entry["tag"]
    assert tag and PurePosixPath(tag).name == tag and tag not in (".", "..")
    image = PurePosixPath(entry["image"])
    assert not image.is_absolute() and ".." not in image.parts
    assert image.parts[:3] == ("data", "assets", "reference")
    assert entry["task_title"].endswith("— single-image → 3D reconstruction")


def test_crop_tags_and_titles_are_unique():
    tags = [c["tag"] for c in gp.CROPS.values()]
    titles = [c["task_title"] for c in gp.CROPS.values()]
    assert len(set(tags)) == len(tags)
    assert len(set(titles)) == len(titles)


# --- the Blender decimate script, run against a fake bpy ----------------------------------------


def _run_decimate(face_counts, max_faces=None):
    meshes = [
        SimpleNamespace(type="MESH", data=SimpleNamespace(polygons=[0] * n), mods=[])
        for n in face_counts
    ]
    empties = [SimpleNamespace(type="EMPTY")]
    for o in meshes:
        o.modifiers = SimpleNamespace(new=lambda name, kind, o=o: _mod(o, kind))
    calls = []
    bpy = ModuleType("bpy")
    bpy.data = SimpleNamespace(objects=meshes + empties)
    bpy.ops = SimpleNamespace(
        wm=SimpleNamespace(read_factory_settings=lambda **kw: calls.append(("reset", kw))),
        import_scene=SimpleNamespace(gltf=lambda **kw: calls.append(("import", kw))),
        export_scene=SimpleNamespace(gltf=lambda **kw: calls.append(("export", kw))),
    )
    a = {"src": "/w/in.glb", "out": "/w/out.glb"}
    if max_faces is not None:
        a["max_faces"] = max_faces
    argv = ["blender", "-b", "-P", "dec.py", "--", json.dumps(a)]
    with mock.patch.dict(sys.modules, {"bpy": bpy}), mock.patch.object(sys, "argv", argv):
        exec(compile(gp._DECIMATE, "dec.py", "exec"), {"__name__": "__main__"})
    return meshes, calls


def _mod(o, kind):
    m = SimpleNamespace(kind=kind, ratio=None)
    o.mods.append(m)
    return m


@PROPS
@given(
    st.lists(st.integers(min_value=0, max_value=500_000), max_size=6),
    st.one_of(st.none(), st.integers(min_value=1, max_value=200_000)),
)
def test_decimate_brings_a_mesh_to_budget_or_the_floor(face_counts, max_faces):
    meshes, calls = _run_decimate(face_counts, max_faces)
    budget = 60000 if max_faces is None else max_faces
    total = sum(face_counts)
    assert [c[0] for c in calls] == ["reset", "import", "export"]
    assert calls[1][1] == {"filepath": "/w/in.glb"}
    assert calls[2][1]["filepath"] == "/w/out.glb" and calls[2][1]["export_format"] == "GLB"
    assert calls[2][1]["export_apply"] is True
    if total <= budget:
        assert all(o.mods == [] for o in meshes)
        return
    ratios = {m.ratio for o in meshes for m in o.mods}
    assert all(len(o.mods) == 1 and o.mods[0].kind == "DECIMATE" for o in meshes)
    (ratio,) = ratios  # one ratio for every part keeps their relative detail
    assert 0.02 <= ratio < 1
    assert total * ratio <= budget + 1e-6 or ratio == 0.02


# --- real database edges -------------------------------------------------------------------------

# The tasks the existing partcrafter tests already write to: no new rows in the shared test DB.
TOMATO = gp.TOMATO_TITLE
MAIZE = gp.MAIZE_TITLE


def setup_module(_m):
    init_db()


def _ensure_task(db, title):
    if db.query(Task).filter_by(title=title).first():
        return
    cat = db.query(Category).filter_by(slug="plants").first() or Category(
        slug="plants", name="Plants"
    )
    db.add(cat)
    db.flush()
    db.add(Task(category_id=cat.id, title=title, prompt="p"))
    db.commit()


def _box(scale):
    return lambda _p: trimesh.creation.box(extents=(scale, 1, 1)).export(file_type="glb")


def test_db_unicode_variant_round_trips(tmp_path):
    db = SessionLocal()
    try:
        _ensure_task(db, TOMATO)
        report = gp.ingest_partcrafter(
            db,
            [(str(tmp_path / "u.glb"), 4)],
            to_glb=_box(1.37),
            variant="tomate-🍅",
            task_title=TOMATO,
        )
        assert report["hosted"] == 1 and report["by_variant"] == {"tomate-🍅": 1}
        rows = db.execute(
            select(ModelOutput).where(ModelOutput.source == "frontier:partcrafter")
        ).scalars()
        (row,) = [r for r in rows if json.loads(r.meta_json).get("variant") == "tomate-🍅"]
        assert json.loads(row.meta_json)["variant"] == "tomate-🍅"
        assert row.source == "frontier:partcrafter"
    finally:
        db.close()


def test_db_same_bytes_twice_store_one_row(tmp_path):
    """register_output is idempotent per (task, generator, sha256): re-ingesting the same GLB
    must not add a second gallery row."""
    title = TOMATO
    db = SessionLocal()
    try:
        _ensure_task(db, title)
        task = db.execute(select(Task).where(Task.title == title)).scalars().first()
        before = len(
            db.execute(select(ModelOutput).where(ModelOutput.task_id == task.id)).scalars().all()
        )
        items = [(str(tmp_path / "a.glb"), 3), (str(tmp_path / "b.glb"), 3)]
        report = gp.ingest_partcrafter(
            db, items, to_glb=_box(2.71), variant="pcDup", task_title=title
        )
        after = db.execute(select(ModelOutput).where(ModelOutput.task_id == task.id)).scalars()
        assert len(after.all()) == before + 1
        assert report["errors"] == 0 and report["skipped"] == 0
    finally:
        db.close()


def test_db_an_invalid_glb_is_an_error_and_the_next_item_still_lands(tmp_path):
    title = MAIZE
    db = SessionLocal()
    try:
        _ensure_task(db, title)
        good = _box(3.14)

        def to_glb(p):
            return b"not a glb at all" if Path(p).name == "bad.glb" else good(p)

        report = gp.ingest_partcrafter(
            db,
            [(str(tmp_path / "bad.glb"), 3), (str(tmp_path / "good.glb"), 3)],
            to_glb=to_glb,
            variant="pcMixed",
            task_title=title,
        )
        assert report["hosted"] == 1 and report["errors"] == 1
    finally:
        db.close()


class RollbackRaises(FakeDB):
    def rollback(self):
        self.rollbacks += 1
        raise RuntimeError("connection gone")


def test_a_failing_rollback_does_not_abort_the_batch():
    """Both rollback guards (after a scoring failure and after an item error) swallow a rollback
    that raises, so the remaining items are still attempted and counted."""
    db = RollbackRaises()
    report, db, _outs = _run(["score_fail", "register_fail", "ok"], db=db)
    assert report == {"hosted": 2, "skipped": 0, "errors": 1, "by_variant": {"v": 2}}
    assert db.rollbacks == 2
