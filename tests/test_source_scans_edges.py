"""Edge inputs for scripts/source_scans.py: each regression beside the valid path it must keep.

Nothing here reaches the recon scorer: `ingest_scans` gets `score_fn=None` or a stub, and
`main()` runs with `--no-score`. Meshes are built in the test with trimesh, each with its own
extents, so the shared test database never dedups one test's bytes against another's.
"""

from __future__ import annotations

import io
import json
import os
import sys
import uuid

import numpy as np
import pytest
import trimesh
from sqlalchemy import select

from app.database import SessionLocal, init_db
from app.mesh_convert import MeshConvertError, to_glb
from app.models import Category, ModelOutput, Task
from app.points_convert import points_to_glb
from scripts import source_scans
from scripts.source_scans import TOMATO_TITLE, ingest_scans

TITLE_WIDTH = ModelOutput.__table__.c.title.type.length


def setup_module(_m):
    init_db()


@pytest.fixture
def db():
    s = SessionLocal()
    cat = s.query(Category).filter_by(slug="plants").first()
    if cat is None:
        cat = Category(slug="plants", name="Plants")
        s.add(cat)
        s.flush()
    if s.execute(select(Task).where(Task.title == TOMATO_TITLE)).scalars().first() is None:
        s.add(Task(category_id=cat.id, title=TOMATO_TITLE, prompt="p"))
    s.commit()
    try:
        yield s
    finally:
        s.close()


def _unique_box(path):
    """A box whose extents no other test uses, so its GLB bytes are new to the shared DB."""
    n = uuid.uuid4().int % 10_000
    trimesh.creation.box(extents=(1.0 + n / 1e4, 2.0, 3.0)).export(str(path))
    return str(path)


def _strict_stdout(monkeypatch):
    """stdout as a UTF-8 console has it: `errors="strict"` (only a C/POSIX locale escapes)."""
    buf = io.BytesIO()
    stream = io.TextIOWrapper(buf, encoding="utf-8", errors="strict", write_through=True)
    monkeypatch.setattr(sys, "stdout", stream)
    return buf


# --- a file name that is not valid UTF-8 --------------------------------------------------


def test_a_non_utf8_file_name_is_hosted_under_a_readable_scan_id(db, tmp_path):
    """A zip unpacked on Linux keeps its non-UTF-8 name bytes; Python hands them over as lone
    surrogates. Stored as the title they made the database refuse a valid scan. (The points
    path, `--render points`: trimesh's own mesh loader fails on such a name, see the PR.)"""
    raw = tmp_path / os.fsdecode(b"plant\xff01.ply")
    n = uuid.uuid4().int % 10_000
    trimesh.PointCloud(np.random.RandomState(n).rand(50, 3)).export(str(raw))
    report = ingest_scans(
        db, [str(raw)], dataset="icrisat-legume", to_glb=points_to_glb, render_kind="points"
    )
    assert report == {
        "hosted": 1,
        "skipped_pointcloud": 0,
        "errors": 0,
        "by_depiction": {"whole_plant": 1},
    }
    out = db.execute(select(ModelOutput).order_by(ModelOutput.id.desc())).scalars().first()
    assert out.title == "plant\\udcff01"
    assert json.loads(out.meta_json)["scan_id"] == "plant\\udcff01"


def test_a_non_utf8_name_in_an_error_line_does_not_abort_the_batch(db, tmp_path, monkeypatch):
    """The except that keeps one bad mesh from aborting the batch printed the raw path; on a
    strict UTF-8 stdout that print raised from inside the handler and ended the run there."""
    buf = _strict_stdout(monkeypatch)
    bad = str(tmp_path / os.fsdecode(b"bad\xfe.obj"))
    good = _unique_box(tmp_path / "good.obj")

    def fake(path):
        if path == bad:
            raise ValueError(f"{path}: cannot read")
        return to_glb(path)

    report = ingest_scans(db, [bad, good], dataset="icrisat-legume", to_glb=fake)
    assert report == {
        "hosted": 1,
        "skipped_pointcloud": 0,
        "errors": 1,
        "by_depiction": {"whole_plant": 1},
    }
    assert (
        buf.getvalue().decode("utf-8")
        == "  error bad\\udcfe: "
        + bad.encode("utf-8", "backslashreplace").decode("utf-8")
        + ": cannot read\n"
    )


def test_a_non_utf8_name_in_a_skip_line_does_not_abort_the_batch(db, tmp_path, monkeypatch):
    buf = _strict_stdout(monkeypatch)
    cloud = str(tmp_path / os.fsdecode(b"cloud\xfe.ply"))
    good = _unique_box(tmp_path / "good.obj")

    def fake(path):
        if path == cloud:
            raise MeshConvertError(f"{path}: point-cloud / no faces, not renderable")
        return to_glb(path)

    report = ingest_scans(db, [cloud, good], dataset="icrisat-legume", to_glb=fake)
    assert (report["hosted"], report["skipped_pointcloud"], report["errors"]) == (1, 1, 0)
    assert buf.getvalue().decode("utf-8").startswith("  skip (point-cloud) cloud\\udcfe: ")


def test_a_non_utf8_name_in_a_score_failure_does_not_abort_the_batch(db, tmp_path, monkeypatch):
    buf = _strict_stdout(monkeypatch)
    a = _unique_box(tmp_path / "a.obj")
    b = _unique_box(tmp_path / "b.obj")
    seen = []

    def score(_db, out):
        seen.append(out.title)
        raise RuntimeError("scorer said \udcff")

    report = ingest_scans(db, [a, b], dataset="icrisat-legume", to_glb=to_glb, score_fn=score)
    assert seen == ["a", "b"]
    assert (report["hosted"], report["errors"]) == (2, 0)
    assert buf.getvalue().decode("utf-8").count("scorer said \\udcff") == 2


def test_a_utf8_name_is_kept_as_is(db, tmp_path):
    """Positive control: a valid Unicode name is not escaped."""
    p = _unique_box(tmp_path / "Solanum_lycopersicum_植物_é.obj")
    report = ingest_scans(db, [p], dataset="icrisat-legume", to_glb=to_glb)
    assert report["hosted"] == 1
    out = db.execute(select(ModelOutput).order_by(ModelOutput.id.desc())).scalars().first()
    assert out.title == "Solanum_lycopersicum_植物_é"


# --- a file name longer than the title column -----------------------------------------------


def test_a_long_file_name_fits_the_title_column_and_keeps_its_scan_id(db, tmp_path):
    """`model_output.title` is VARCHAR(200): SQLite ignores the width, Postgres refuses the row.
    A file name may run to 255 bytes, so the stem has to be fitted to the column."""
    stem = "p" * 240
    p = _unique_box(tmp_path / f"{stem}.obj")
    report = ingest_scans(db, [p], dataset="icrisat-legume", to_glb=to_glb)
    assert report["hosted"] == 1
    out = db.execute(select(ModelOutput).order_by(ModelOutput.id.desc())).scalars().first()
    assert len(out.title) <= TITLE_WIDTH
    assert out.title == stem[:TITLE_WIDTH]
    assert json.loads(out.meta_json)["scan_id"] == stem


def test_a_name_exactly_the_title_width_is_not_cut(db, tmp_path):
    stem = "q" * TITLE_WIDTH
    p = _unique_box(tmp_path / f"{stem}.obj")
    ingest_scans(db, [p], dataset="icrisat-legume", to_glb=to_glb)
    out = db.execute(select(ModelOutput).order_by(ModelOutput.id.desc())).scalars().first()
    assert out.title == stem


# --- limit ------------------------------------------------------------------------------------


def test_a_negative_limit_is_refused_rather_than_dropping_the_last_files(db):
    calls = []
    with pytest.raises(ValueError, match="limit must be >= 0, got -1"):
        ingest_scans(db, ["a", "b", "c"], dataset="icrisat-legume", to_glb=calls.append, limit=-1)
    assert calls == []


@pytest.mark.parametrize(("limit", "expected"), [(0, []), (2, ["a", "b"]), (None, ["a", "b", "c"])])
def test_limit_takes_the_first_files_in_order(db, limit, expected):
    """Positive control: 0 converts nothing, N the first N, None every file."""
    calls = []

    def fake(path):
        calls.append(path)
        raise MeshConvertError("cloud")

    report = ingest_scans(db, ["a", "b", "c"], dataset="icrisat-legume", to_glb=fake, limit=limit)
    assert calls == expected
    assert report["skipped_pointcloud"] == len(expected)


# --- main(): argument checks and file discovery -----------------------------------------------


@pytest.fixture
def run_main(monkeypatch, db):
    """Run main() on argv; record which paths reach the converter instead of converting."""
    seen = []

    def fake_to_glb(path, *, max_faces=None):
        seen.append((os.path.basename(path), max_faces))
        raise MeshConvertError("recorded, not converted")

    monkeypatch.setattr("app.mesh_convert.to_glb", fake_to_glb)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["source_scans.py", *argv])
        return source_scans.main()

    run.seen = seen
    return run


def test_main_refuses_a_negative_limit(run_main, tmp_path, capsys):
    _unique_box(tmp_path / "a.obj")
    with pytest.raises(SystemExit) as exc:
        run_main(
            "--dataset", "icrisat-legume", "--dir", str(tmp_path), "--no-score", "--limit", "-1"
        )
    assert exc.value.code == 2
    assert "--limit: must be >= 0, got -1" in capsys.readouterr().err
    assert run_main.seen == []


def test_main_refuses_a_negative_face_budget(run_main, tmp_path, capsys):
    """`--max-faces -5` passed -5 to the decimator, which refuses it for every mesh; the run
    then reported each one as an error and exited 0."""
    _unique_box(tmp_path / "a.obj")
    with pytest.raises(SystemExit) as exc:
        run_main(
            "--dataset", "icrisat-legume", "--dir", str(tmp_path), "--no-score", "--max-faces", "-5"
        )
    assert exc.value.code == 2
    assert "--max-faces: must be >= 0, got -5" in capsys.readouterr().err
    assert run_main.seen == []


@pytest.mark.parametrize(("flag", "expected"), [("0", None), ("1000", 1000)])
def test_main_passes_a_valid_face_budget(run_main, tmp_path, flag, expected):
    """Positive control: 0 still means full resolution, a positive budget is passed through."""
    _unique_box(tmp_path / "a.obj")
    rc = run_main(
        "--dataset", "icrisat-legume", "--dir", str(tmp_path), "--no-score", "--max-faces", flag
    )
    assert rc == 0
    assert run_main.seen == [("a.obj", expected)]


def test_main_finds_scan_files_whatever_the_case_of_their_extension(run_main, tmp_path):
    """`rglob("*.ply")` is case-sensitive on Linux, so `scan.PLY` was silently left out."""
    for name in ("b.PLY", "a.obj", "c.Glb", "d.OBJ"):
        _unique_box(tmp_path / name)
    (tmp_path / "notes.txt").write_text("x")
    rc = run_main("--dataset", "icrisat-legume", "--dir", str(tmp_path), "--no-score")
    assert rc == 0
    assert [n for n, _ in run_main.seen] == ["a.obj", "b.PLY", "c.Glb", "d.OBJ"]


def test_main_does_not_hand_a_directory_named_like_a_scan_to_the_converter(run_main, tmp_path):
    (tmp_path / "plant.obj").mkdir()
    _unique_box(tmp_path / "plant.obj" / "inner.obj")
    rc = run_main("--dataset", "icrisat-legume", "--dir", str(tmp_path), "--no-score")
    assert rc == 0
    assert [n for n, _ in run_main.seen] == ["inner.obj"]


def test_main_points_mode_finds_upper_case_clouds(monkeypatch, run_main, tmp_path):
    seen = []

    def fake_points(path, *, up_axis=None):
        seen.append((os.path.basename(path), up_axis))
        raise MeshConvertError("recorded")

    monkeypatch.setattr("app.points_convert.points_to_glb", fake_points)
    for name in ("a.XYZ", "b.ply", "c.obj"):
        (tmp_path / name).write_text("0 0 0\n")
    rc = run_main(
        "--dataset", "crops3d", "--dir", str(tmp_path), "--no-score",
        "--render", "points", "--up-axis", "z",
    )  # fmt: skip
    assert rc == 0
    assert seen == [("a.XYZ", "z"), ("b.ply", "z")]


def test_main_reports_a_dir_with_no_scan_files(run_main, tmp_path, capsys):
    (tmp_path / "readme.txt").write_text("x")
    assert run_main("--dataset", "icrisat-legume", "--dir", str(tmp_path), "--no-score") == 1
    assert capsys.readouterr().out == f"no .obj/.ply/.glb files under {tmp_path}\n"
    assert run_main.seen == []


def test_main_reports_a_missing_dir(run_main, tmp_path, capsys):
    missing = tmp_path / "nope"
    assert run_main("--dataset", "icrisat-legume", "--dir", str(missing), "--no-score") == 1
    assert capsys.readouterr().out == (
        f"dataset dir not found: {missing} — download the dataset first\n"
    )


def test_main_reports_a_non_utf8_dir_without_crashing(run_main, tmp_path, monkeypatch):
    buf = _strict_stdout(monkeypatch)
    missing = str(tmp_path / os.fsdecode(b"gone\xff"))
    assert run_main("--dataset", "icrisat-legume", "--dir", missing, "--no-score") == 1
    assert "gone\\udcff" in buf.getvalue().decode("utf-8")
