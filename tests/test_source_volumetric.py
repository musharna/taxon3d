import json
from pathlib import Path

import trimesh
from sqlalchemy import select

from app import sourcing
from app.database import SessionLocal, init_db
from app.models import Category, ModelOutput, Task
from scripts.source_volumetric import ingest_volumetric

BARLEY = "Hordeum vulgare — barley root system (3D MRI)"


def setup_module(_m):
    init_db()


def _get_or_create_task(db, title):
    if db.query(Task).filter_by(title=title).first():
        return
    cat = db.query(Category).filter_by(slug="plants").first() or Category(
        slug="plants", name="Plants"
    )
    db.add(cat)
    db.flush()
    db.add(Task(category_id=cat.id, title=title, prompt="p"))
    db.commit()


def _fake_glb(path):
    return trimesh.creation.box().export(file_type="glb")


def test_ingest_volumetric_hosts_with_provenance():
    db = SessionLocal()
    try:
        _get_or_create_task(db, BARLEY)
        report = ingest_volumetric(
            db,
            ["/x/barley_root_01.nii"],
            dataset="ipk-barley-mri",
            to_glb=_fake_glb,
            task_title=BARLEY,
            modality="MRI",
        )
        assert report["hosted"] == 1
        task = db.execute(select(Task).where(Task.title == BARLEY)).scalars().first()
        out = (
            db.execute(
                select(ModelOutput).where(
                    ModelOutput.source == "mri:ipk-barley-mri",
                    ModelOutput.task_id == task.id,
                )
            )
            .scalars()
            .all()
        )
        assert out, "no volumetric output hosted on the barley subject"
        o = out[0]
        assert sourcing.source_class(o.source) == "volumetric"
        assert o.license == "CC-BY 4.0"
        assert "barley" in (o.attribution or "").lower()
    finally:
        db.close()


def test_ingest_volumetric_skips_unconvertible():
    from app.volume_convert import VolumeConvertError

    db = SessionLocal()
    try:
        _get_or_create_task(db, BARLEY)

        def raising(path):
            raise VolumeConvertError("no surface")

        report = ingest_volumetric(
            db,
            ["/x/bad.nii"],
            dataset="ipk-barley-mri",
            to_glb=raising,
            task_title=BARLEY,
            modality="MRI",
        )
        assert report["skipped"] == 1 and report["hosted"] == 0
    finally:
        db.close()


# --- regression tests (2026-12-15 review of scripts/source_volumetric.py) ----------------------

import hashlib  # noqa: E402

import pytest  # noqa: E402

from app import paradigms  # noqa: E402
from app.models import Generator  # noqa: E402
from scripts import source_volumetric  # noqa: E402


def _distinct_glb(path):
    """A valid GLB whose bytes depend on the path, so two volumes never dedupe to one output."""
    h = int(hashlib.sha256(str(path).encode()).hexdigest()[:6], 16)
    return trimesh.creation.box(extents=(1 + h % 97, 2 + h % 89, 3 + h % 83)).export(
        file_type="glb"
    )


def _outputs(db, source, title):
    task = db.execute(select(Task).where(Task.title == title)).scalars().first()
    return (
        db.execute(
            select(ModelOutput).where(ModelOutput.source == source, ModelOutput.task_id == task.id)
        )
        .scalars()
        .all()
    )


def test_volumetric_generator_is_classified_as_a_scan():
    """register_output classifies the generator from the source it is passed; assigning
    out.source afterwards left the generator with no paradigm (off-roster, and not hidden
    as the capture_scan reference it is)."""
    db = SessionLocal()
    try:
        title = "volumetric paradigm subject"
        _get_or_create_task(db, title)
        report = ingest_volumetric(
            db,
            ["/x/paradigm_probe.nii"],
            dataset="ipk-barley-mri",
            to_glb=_distinct_glb,
            task_title=title,
        )
        assert report["hosted"] == 1
        gen = db.execute(
            select(Generator).where(Generator.slug == "mri:ipk-barley-mri")
        ).scalar_one()
        assert gen.paradigm == "capture_scan"
        assert paradigms.classify_paradigm(gen.slug, "model", {"mri:ipk-barley-mri"}) == (
            gen.paradigm
        )
    finally:
        db.close()


def test_default_modality_is_the_datasets_own():
    """rose-x is a CT dataset; with no modality given it was hosted as 'mri:rose-x', which no
    reference-scan or z-up rule knows, so it entered the perceptual vote pool."""
    from app.sourcing import is_reference_scan

    db = SessionLocal()
    try:
        title = "volumetric rose-x subject"
        _get_or_create_task(db, title)
        report = ingest_volumetric(
            db,
            ["/x/rose_default_modality.tif"],
            dataset="rose-x",
            to_glb=_distinct_glb,
            task_title=title,
            depiction="whole_plant",
        )
        assert report["hosted"] == 1
        (out,) = _outputs(db, "ct:rose-x", title)
        assert is_reference_scan(out.source)
        assert json.loads(out.meta_json)["modality"] == "CT"
        assert not _outputs(db, "mri:rose-x", title)
    finally:
        db.close()


def test_explicit_modality_is_still_honoured():
    """Positive control: a caller that names the modality gets exactly that prefix."""
    db = SessionLocal()
    try:
        title = "volumetric explicit modality subject"
        _get_or_create_task(db, title)
        report = ingest_volumetric(
            db,
            ["/x/explicit_modality.nii"],
            dataset="ipk-barley-mri",
            to_glb=_distinct_glb,
            task_title=title,
            modality="MRI",
        )
        assert report["hosted"] == 1
        assert len(_outputs(db, "mri:ipk-barley-mri", title)) == 1
    finally:
        db.close()


def test_negative_limit_is_refused():
    """limit=-1 sliced off the LAST volume and hosted the rest instead of being refused."""
    seen = []

    def to_glb(path):
        seen.append(path)
        return _distinct_glb(path)

    db = SessionLocal()
    try:
        title = "volumetric limit subject"
        _get_or_create_task(db, title)
        with pytest.raises(ValueError, match="limit"):
            ingest_volumetric(
                db,
                ["/x/a.nii", "/x/b.nii"],
                dataset="ipk-barley-mri",
                to_glb=to_glb,
                task_title=title,
                limit=-1,
            )
        assert seen == []
        # Positive control: 0 converts nothing, 1 converts exactly the first.
        assert ingest_volumetric(
            db, ["/x/a.nii"], dataset="ipk-barley-mri", to_glb=to_glb, task_title=title, limit=0
        ) == {"hosted": 0, "skipped": 0, "errors": 0, "by_depiction": {}}
        assert seen == []
        r = ingest_volumetric(
            db,
            ["/x/lim_a.nii", "/x/lim_b.nii"],
            dataset="ipk-barley-mri",
            to_glb=to_glb,
            task_title=title,
            limit=1,
        )
        assert r["hosted"] == 1 and seen == ["/x/lim_a.nii"]
    finally:
        db.close()


def test_one_unusable_path_does_not_abort_the_batch():
    """The volume id was computed outside the per-volume guard, so one path that is not a
    path (None) raised TypeError out of the whole batch and the good volume after it was lost."""
    db = SessionLocal()
    try:
        title = "volumetric bad path subject"
        _get_or_create_task(db, title)
        report = ingest_volumetric(
            db,
            [None, "/x/after_bad_path.nii"],
            dataset="ipk-barley-mri",
            to_glb=_distinct_glb,
            task_title=title,
        )
        assert report["errors"] == 1 and report["hosted"] == 1
        assert len(_outputs(db, "mri:ipk-barley-mri", title)) == 1
    finally:
        db.close()


@pytest.mark.parametrize(
    "path, vid",
    [
        ("/x/root_07.nii.gz", "root_07"),
        ("/x/root_07.NII.GZ", "root_07"),
        ("/x/root_07.nii", "root_07"),
        ("/x/rose.tiff", "rose"),
        ("/x/v1.2.tif", "v1.2"),
    ],
)
def test_title_names_the_volume_without_its_extension(path, vid):
    """A .nii.gz volume was titled '... — root_07.nii': Path.stem drops only the last suffix."""
    db = SessionLocal()
    try:
        title = f"volumetric title subject {vid}"
        _get_or_create_task(db, title)
        report = ingest_volumetric(
            db, [path], dataset="ipk-barley-mri", to_glb=_distinct_glb, task_title=title
        )
        assert report["hosted"] == 1
        outs = [o for o in _outputs(db, "mri:ipk-barley-mri", title)]
        assert [o.title for o in outs][-1] == f"IPK barley root MRI — {vid}"
    finally:
        db.close()


def _run_main(monkeypatch, argv, captured=None):
    """main() with the converter and the report capture faked; the DB is the test DB."""
    import app.volume_convert as vc

    monkeypatch.setattr(vc, "volume_to_glb", lambda path, **kw: _distinct_glb(path))
    if captured is not None:

        def fake_ingest(db, vols, **kw):
            captured.append((list(vols), kw))
            return {"hosted": 0, "skipped": 0, "errors": 0, "by_depiction": {}}

        monkeypatch.setattr(source_volumetric, "ingest_volumetric", fake_ingest)
    monkeypatch.setattr("sys.argv", ["source_volumetric.py", *argv])
    return source_volumetric.main()


def test_main_finds_volumes_whatever_the_case_of_their_extension(tmp_path, monkeypatch):
    """The converter reads .NII.GZ / .TIF; main's glob only matched lowercase, so such a
    directory was reported as holding no volumes."""
    for name in ("A.NII.GZ", "b.TIF", "c.nii", "d.Tiff", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    captured = []
    rc = _run_main(monkeypatch, ["--dir", str(tmp_path), "--limit", "9"], captured)
    assert rc == 0
    (vols, _kw) = captured[0]
    assert sorted(Path(v).name for v in vols) == ["A.NII.GZ", "b.TIF", "c.nii", "d.Tiff"]


def test_main_lowercase_volumes_still_found(tmp_path, monkeypatch):
    """Positive control: the lowercase layout main always handled is found, nested too."""
    (tmp_path / "sub").mkdir()
    for name in ("a.nii.gz", "sub/b.tif", "c.tiff"):
        (tmp_path / name).write_bytes(b"x")
    captured = []
    assert _run_main(monkeypatch, ["--dir", str(tmp_path)], captured) == 0
    vols, kw = captured[0]
    assert vols == sorted(vols)
    assert sorted(Path(v).name for v in vols) == ["a.nii.gz", "b.tif", "c.tiff"]
    assert kw["dataset"] == "ipk-barley-mri" and kw["limit"] == 1


def test_main_rose_x_defaults_to_ct(tmp_path, monkeypatch):
    """`--dataset rose-x` with no --modality hosted 'mri:rose-x'."""
    from app.seed import ROSE_SUBJECT_TITLE

    (tmp_path / "rose_main.tif").write_bytes(b"x")
    rc = _run_main(
        monkeypatch,
        [
            "--dir",
            str(tmp_path),
            "--dataset",
            "rose-x",
            "--task",
            ROSE_SUBJECT_TITLE,
            "--depiction",
            "whole_plant",
        ],
    )
    assert rc == 0
    db = SessionLocal()
    try:
        assert len(_outputs(db, "ct:rose-x", ROSE_SUBJECT_TITLE)) == 1
        assert not _outputs(db, "mri:rose-x", ROSE_SUBJECT_TITLE)
    finally:
        db.close()


def test_main_negative_limit_is_a_usage_error(tmp_path, monkeypatch):
    (tmp_path / "a.nii").write_bytes(b"x")
    with pytest.raises(SystemExit) as e:
        _run_main(monkeypatch, ["--dir", str(tmp_path), "--limit", "-1"], [])
    assert e.value.code == 2


def test_main_missing_dir_returns_1(tmp_path, monkeypatch, capsys):
    assert _run_main(monkeypatch, ["--dir", str(tmp_path / "absent")], []) == 1
    assert "volume dir not found" in capsys.readouterr().out


def test_main_dir_without_volumes_returns_1(tmp_path, monkeypatch, capsys):
    (tmp_path / "readme.txt").write_text("not a volume")
    captured = []
    assert _run_main(monkeypatch, ["--dir", str(tmp_path)], captured) == 1
    assert captured == [] and "no .nii/.nii.gz/.tif volumes" in capsys.readouterr().out
