"""Regressions for `scripts/source_objaverse.py`: each bad input beside the valid path it must not
disturb. Real DB and storage (the conftest temp dir); the Objaverse fetches are injected fakes, so
nothing here touches the network, a GPU or Blender.
"""

from __future__ import annotations

import sys
import types
import uuid

import pytest

from app import config
from app.assets_gen import build_asset
from app.database import SessionLocal, init_db
from app.models import Category, ModelOutput, Task
from scripts import source_objaverse
from scripts.source_objaverse import ingest_found


def setup_module(_m):
    init_db()


def _task(db) -> str:
    """A fresh subject task per test, so dedup against another test's rows cannot leak in."""
    title = f"objaverse-review {uuid.uuid4().hex}"
    cat = db.query(Category).filter_by(slug="plants").first()
    if cat is None:
        cat = Category(slug="plants", name="Plants")
        db.add(cat)
        db.flush()
    db.add(Task(category_id=cat.id, title=title, prompt="p"))
    db.commit()
    return title


@pytest.fixture(scope="module")
def glbs(tmp_path_factory):
    """Three GLBs with distinct bytes, so register_output's sha256 dedup keeps them apart."""
    d = tmp_path_factory.mktemp("objaverse_glbs")
    paths = []
    for seed in (1, 2, 3):
        p = d / f"obj{seed}.glb"
        build_asset("flower", seed, p)
        paths.append(str(p))
    return paths


def _ann(name="Tomato plant", license="by", **extra):
    return {"name": name, "license": license, "viewerUrl": f"https://v/{name}", **extra}


def _run(db, title, annotations, paths, uids=None, **kw):
    path_of = dict(zip(annotations, paths))
    fetched = []

    def fetch_objects(us):
        fetched.extend(us)
        return {u: path_of[u] for u in us if u in path_of}

    report = ingest_found(
        db,
        list(annotations) if uids is None else uids,
        fetch_annotations=lambda us: {u: annotations[u] for u in us if u in annotations},
        fetch_objects=fetch_objects,
        task_title=title,
        **kw,
    )
    return report, fetched


def _rows(db, title):
    task = db.query(Task).filter_by(title=title).one()
    return db.query(ModelOutput).filter(ModelOutput.task_id == task.id).all()


def _upload_files() -> set:
    root = config.ASSET_DIR / "uploads"
    return set(root.iterdir()) if root.exists() else set()


# --- a one-shot iterator of uids --------------------------------------------------------------


def test_uids_from_a_generator_are_all_ingested(glbs):
    """The annotation fetch used to spend a one-shot iterator, so the loop saw no uids at all."""
    db = SessionLocal()
    try:
        title = _task(db)
        anns = {"g1": _ann("Tomato plant one"), "g2": _ann("Tomato plant two")}
        report, _ = _run(db, title, anns, glbs, uids=(u for u in anns))
        assert report["hosted"] == 2, report
        assert sorted(o.title for o in _rows(db, title)) == ["Tomato plant one", "Tomato plant two"]
    finally:
        db.close()


def test_uids_from_a_list_are_all_ingested(glbs):
    """Positive control for the generator case: the same two uids as a list."""
    db = SessionLocal()
    try:
        title = _task(db)
        anns = {"l1": _ann("Tomato plant one"), "l2": _ann("Tomato plant two")}
        report, _ = _run(db, title, anns, glbs)
        assert report["hosted"] == 2, report
        assert len(_rows(db, title)) == 2
    finally:
        db.close()


# --- a uid listed twice -----------------------------------------------------------------------


def test_a_repeated_uid_is_ingested_counted_and_scored_once(glbs):
    """Overlapping LVIS categories can list one uid twice; it was registered, counted as two hosted
    objects and scored twice."""
    db = SessionLocal()
    try:
        title = _task(db)
        anns = {"d1": _ann("Tomato plant"), "d2": _ann("Tomato vine")}
        scored = []
        report, fetched = _run(
            db,
            title,
            anns,
            glbs,
            uids=["d1", "d2", "d1"],
            score_fn=lambda _db, out: scored.append(out.id),
        )
        assert report["hosted"] == 2, report
        assert report["by_depiction"] == {"whole_plant": 2}, report
        assert fetched == ["d1", "d2"]
        assert len(scored) == 2 and len(set(scored)) == 2
        assert len(_rows(db, title)) == 2
    finally:
        db.close()


# --- an annotation whose `user` is null ---------------------------------------------------------


def test_a_null_user_is_hosted_and_leaves_no_orphan_upload(glbs):
    """`"user": null` crashed reading the attribution AFTER register_output had written the bytes to
    storage, so the object was dropped and its upload was left with no row pointing at it."""
    db = SessionLocal()
    try:
        title = _task(db)
        before = _upload_files()
        anns = {"n1": _ann("Tomato plant", license="by-sa", user=None)}
        report, _ = _run(db, title, anns, glbs)
        rows = _rows(db, title)
        assert report["hosted"] == 1, report
        assert len(_upload_files() - before) == len(rows) == 1
        (out,) = rows
        assert (out.source, out.license, out.attribution) == ("objaverse", "by-sa", None)
        assert out.external_url == "https://v/Tomato plant"
    finally:
        db.close()


def test_a_user_display_name_is_the_attribution(glbs):
    """Positive control: a real annotation's `user.displayName` is stored as the attribution, and
    an `author` field wins over it."""
    db = SessionLocal()
    try:
        title = _task(db)
        anns = {
            "a1": _ann("Tomato plant", user={"displayName": "Ana"}, uri="https://api/a1"),
            "a2": _ann("Tomato vine", user={"displayName": "Bo"}, author="Cy"),
        }
        anns["a1"].pop("viewerUrl")
        report, _ = _run(db, title, anns, glbs)
        assert report["hosted"] == 2, report
        by_title = {o.title: o for o in _rows(db, title)}
        assert by_title["Tomato plant"].attribution == "Ana"
        assert by_title["Tomato plant"].external_url == "https://api/a1"
        assert by_title["Tomato vine"].attribution == "Cy"
    finally:
        db.close()


# --- failures are reported, and one bad record does not stop the batch ------------------------


def test_a_failed_download_is_counted_in_the_report(glbs):
    """A download that fails was only printed, so the report's counts did not add up to the uids
    it was given and the operator could not see that an object was lost."""
    db = SessionLocal()
    try:
        title = _task(db)
        anns = {"f1": _ann("Tomato plant"), "f2": _ann("Tomato vine")}
        report, _ = _run(db, title, anns, glbs[:1])  # no path for f2
        assert report["hosted"] == 1, report
        assert report["failed"] == 1, report
        total = report["hosted"] + report["excluded"] + report["off_subject"] + report["failed"]
        assert total == 2
    finally:
        db.close()


@pytest.mark.parametrize(
    "bad",
    [
        ["not", "an", "object"],  # annotation is a list
        {"name": 123, "license": "by"},  # name is not text
        {"name": "Tomato plant", "license": ["by"]},  # license is not text
    ],
    ids=["annotation-list", "name-int", "license-list"],
)
def test_one_malformed_annotation_does_not_abort_the_batch(glbs, bad):
    """The relevance and license checks ran outside the per-object try, so one malformed annotation
    raised out of ingest_found and every object after it was never ingested."""
    db = SessionLocal()
    try:
        title = _task(db)
        anns = {"bad": bad, "good": _ann("Tomato plant")}
        report, _ = _run(db, title, anns, glbs[1:])
        assert report["hosted"] == 1, report
        assert report["failed"] == 1, report
        assert [o.title for o in _rows(db, title)] == ["Tomato plant"]
    finally:
        db.close()


def test_a_score_failure_keeps_the_object_hosted(glbs, capsys):
    """Positive control for the best-effort scorer: it raising leaves the object hosted, not failed."""
    db = SessionLocal()
    try:
        title = _task(db)
        anns = {"s1": _ann("Tomato plant")}

        def boom(_db, _out):
            raise RuntimeError("scorer down")

        report, _ = _run(db, title, anns, glbs, score_fn=boom)
        assert (report["hosted"], report["failed"]) == (1, 0), report
        (out,) = _rows(db, title)
        assert f"score failed for {out.id}: scorer down" in capsys.readouterr().out
    finally:
        db.close()


def test_a_missing_subject_task_raises():
    db = SessionLocal()
    try:
        with pytest.raises(RuntimeError, match="subject task not found"):
            ingest_found(
                db,
                ["x"],
                fetch_annotations=lambda us: {},
                fetch_objects=lambda us: {},
                task_title=f"no such task {uuid.uuid4().hex}",
            )
    finally:
        db.close()


# --- main(): the CLI --------------------------------------------------------------------------


class _FakeSession:
    closed = False

    def close(self):
        self.closed = True


@pytest.fixture
def cli(monkeypatch):
    """main() with a fake `objaverse` package, DB session and ingest; records what it was given."""
    seen: dict = {}
    lvis = {"tomato": ["a", "b", "c"], "cherry_tomato": ["a", "d"], "apple": ["z"]}
    fake = types.ModuleType("objaverse")
    fake.load_lvis_annotations = lambda: lvis
    fake.load_annotations = lambda us: {}
    fake.load_objects = lambda us: {}
    monkeypatch.setitem(sys.modules, "objaverse", fake)
    session = _FakeSession()
    monkeypatch.setattr("app.database.SessionLocal", lambda: session)

    def fake_ingest(db, uids, **kw):
        seen.update(db=db, uids=list(uids), **kw)
        return {"hosted": 0}

    monkeypatch.setattr(source_objaverse, "ingest_found", fake_ingest)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["source_objaverse.py", *argv])
        return source_objaverse.main()

    return run, seen, session, lvis


def test_main_pulls_every_matching_category_up_to_the_limit(cli):
    run, seen, session, _ = cli
    assert run("--limit", "3") == 0
    assert seen["uids"] == ["a", "b", "c"]
    assert seen["task_title"] == source_objaverse.TOMATO_TITLE
    assert seen["score_fn"] is not None
    assert session.closed


def test_main_counts_a_uid_in_two_categories_once_against_the_limit(cli):
    """`a` is in both `tomato` and `cherry_tomato`; the limit was spent on the repeat, so --limit 4
    pulled three distinct objects instead of four."""
    run, seen, _, _ = cli
    run("--limit", "4")
    assert seen["uids"] == ["a", "b", "c", "d"]


@pytest.mark.parametrize("limit", ["0", "-1", "-3"])
def test_main_refuses_a_limit_below_one(cli, limit, capsys):
    """A negative --limit sliced from the END (`-1` pulled every uid but the last), and 0 reported
    "no LVIS category uids found" for a category that has them."""
    run, seen, _, _ = cli
    with pytest.raises(SystemExit) as exc:
        run("--limit", limit)
    assert exc.value.code == 2
    assert "--limit" in capsys.readouterr().err
    assert seen == {}


def test_main_refuses_a_limit_that_is_not_an_integer(cli, capsys):
    run, seen, _, _ = cli
    with pytest.raises(SystemExit) as exc:
        run("--limit", "ten")
    assert exc.value.code == 2
    assert "not an integer: 'ten'" in capsys.readouterr().err
    assert seen == {}


def test_main_maize_wires_the_crop_config_and_no_score(cli):
    run, seen, _, lvis = cli
    lvis["Edible_Corn"] = ["m1"]
    run("--crop", "maize", "--no-score")
    m = source_objaverse.CROPS["maize"]
    assert seen["uids"] == ["m1"]
    assert seen["score_fn"] is None
    assert (seen["task_title"], seen["name_includes"], seen["name_excludes"]) == (
        m["task_title"],
        m["name_includes"],
        m["name_excludes"],
    )
    assert (seen["require_public_safe"], seen["depiction_override"]) == (True, "fruit")


def test_main_with_no_matching_category_ingests_nothing(cli, capsys):
    run, seen, session, lvis = cli
    lvis.clear()
    assert run() == 0
    assert "no 'tomato' LVIS category uids found" in capsys.readouterr().out
    assert seen == {} and not session.closed
