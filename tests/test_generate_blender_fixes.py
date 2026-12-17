"""Regression tests for `scripts/generate_blender.py` (ingest_blender and the headless `main`).

Every test runs on a private in-memory database, and `main` runs with `subprocess.run` replaced
by an in-process stand-in that writes the GLB Blender would have exported, so no Blender binary,
GPU, scorer or network is touched.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest
import trimesh
from sqlalchemy import select

import app.database
from app import service
from app.mesh_convert import MeshConvertError
from app.models import Generator, ModelOutput
from scripts import generate_blender
from scripts.generate_blender import TOMATO_TITLE, ingest_blender
from tests._service_db import cat, close_db, new_db, task


def _glb(scale: float = 1.0) -> bytes:
    return trimesh.creation.box(extents=(scale, scale, scale)).export(file_type="glb")


@pytest.fixture
def db():
    s = new_db()
    task(s, cat(s, "plants"), title=TOMATO_TITLE)
    s.commit()
    yield s
    close_db(s)


def _blender_gen(db):
    return db.execute(select(Generator).where(Generator.slug == "blender")).scalars().one()


# --- the paradigm: Blender is a procedural expert, and so app-hidden ---------------------------


def test_blender_generator_is_tagged_procedural_expert_and_app_hidden(db):
    report = ingest_blender(db, ["tomato_0.glb"], to_glb=lambda p: _glb())
    assert report == {"hosted": 1, "skipped": 0, "errors": 0, "by_variant": {"tomato": 1}}
    gen = _blender_gen(db)
    assert gen.paradigm == "procedural_expert"
    # config.APP_HIDDEN_PARADIGMS names Blender's paradigm: an untagged row escaped the filter.
    assert gen.id in service.app_hidden_generator_ids(db)
    out = db.execute(select(ModelOutput)).scalars().one()
    assert out.source == "procedural:blender"
    assert out.license == generate_blender.BLENDER_LICENSE
    assert out.external_url == generate_blender.BLENDER_URL
    assert out.attribution == "Authored Blender bpy procedural tomato [tomato]"
    assert out.title == "tomato_0"


def test_an_existing_untagged_blender_generator_is_healed_on_the_next_ingest(db):
    db.add(Generator(slug="blender", name="Blender (procedural)", paradigm=None))
    db.commit()
    ingest_blender(db, ["tomato_0.glb"], to_glb=lambda p: _glb())
    assert _blender_gen(db).paradigm == "procedural_expert"


# --- one bad path is scoped to its own row -----------------------------------------------------


def test_a_none_path_is_one_error_and_the_rest_of_the_batch_is_hosted(db, capsys):
    report = ingest_blender(db, [None, "tomato_1.glb"], to_glb=lambda p: _glb())
    assert report == {"hosted": 1, "skipped": 0, "errors": 1, "by_variant": {"tomato": 1}}
    assert "error None:" in capsys.readouterr().out
    assert [o.title for o in db.execute(select(ModelOutput)).scalars()] == ["tomato_1"]


def test_negative_limit_is_refused_rather_than_dropping_the_last_paths(db):
    with pytest.raises(ValueError, match="limit must be >= 0 or None, got -1"):
        ingest_blender(db, ["a.glb", "b.glb"], to_glb=lambda p: _glb(), limit=-1)
    assert db.execute(select(ModelOutput)).scalars().all() == []


@pytest.mark.parametrize(
    "limit, titles",
    [(0, []), (1, ["a"]), (2, ["a", "b"]), (5, ["a", "b"]), (None, ["a", "b"])],
)
def test_limit_takes_a_prefix_of_the_paths(db, limit, titles):
    sizes = {"a": 1.0, "b": 2.0}
    report = ingest_blender(
        db, ["a.glb", "b.glb"], to_glb=lambda p: _glb(sizes[Path(p).stem]), limit=limit
    )
    assert report["hosted"] == len(titles)
    assert [
        o.title for o in db.execute(select(ModelOutput).order_by(ModelOutput.id)).scalars()
    ] == titles


# --- the batch's other branches ----------------------------------------------------------------


def test_missing_task_raises_naming_the_title():
    s = new_db()
    try:
        with pytest.raises(RuntimeError, match=r"subject task not found: 'nope'"):
            ingest_blender(s, ["a.glb"], to_glb=lambda p: _glb(), task_title="nope")
    finally:
        close_db(s)


def test_mesh_convert_error_is_a_skip_and_other_errors_are_errors(db, capsys):
    def to_glb(p):
        stem = Path(p).stem
        if stem == "bad":
            raise MeshConvertError("not a mesh")
        if stem == "gone":
            raise FileNotFoundError("gone.glb")
        return _glb()

    report = ingest_blender(db, ["bad.glb", "gone.glb", "ok.glb"], to_glb=to_glb, variant="v")
    assert report == {"hosted": 1, "skipped": 1, "errors": 1, "by_variant": {"v": 1}}
    out = capsys.readouterr().out
    assert "  skip bad: not a mesh" in out
    assert "  error gone: gone.glb" in out


def test_score_fn_runs_on_the_hosted_output_and_its_write_is_committed(db):
    seen = []

    def score(db_, out):
        seen.append(out.title)
        out.attribution = "scored"

    ingest_blender(db, ["s.glb"], to_glb=lambda p: _glb(), score_fn=score)
    assert seen == ["s"]
    db.expire_all()
    assert db.execute(select(ModelOutput)).scalars().one().attribution == "scored"


def test_a_scoring_failure_whose_rollback_also_fails_keeps_the_object_hosted(db, capsys):
    real_rollback = db.rollback
    calls = []

    def bad_rollback():
        calls.append(1)
        real_rollback()
        raise RuntimeError("rollback failed too")

    def score(db_, out):
        db.rollback = bad_rollback
        raise RuntimeError("scorer down")

    report = ingest_blender(db, ["s.glb"], to_glb=lambda p: _glb(), score_fn=score)
    db.rollback = real_rollback
    assert report == {"hosted": 1, "skipped": 0, "errors": 0, "by_variant": {"tomato": 1}}
    assert calls == [1]
    assert "score failed for" in capsys.readouterr().out


def test_an_error_whose_rollback_also_fails_is_still_one_error(db):
    real_rollback = db.rollback

    def to_glb(p):
        def bad_rollback():
            real_rollback()
            raise RuntimeError("rollback failed too")

        db.rollback = bad_rollback
        raise OSError("disk")

    report = ingest_blender(db, ["x.glb"], to_glb=to_glb)
    db.rollback = real_rollback
    assert report == {"hosted": 0, "skipped": 0, "errors": 1, "by_variant": {}}


# --- main(): Blender headless, mocked -----------------------------------------------------------


class FakeBlender:
    """Stands in for `subprocess.run`: records each argv and writes the GLB Blender would export.

    `behaviour[seed]` is "ok" (write a GLB, exit 0), "silent" (exit 0, no GLB: Blender's exit
    status when the -P script raises), "fail" (CalledProcessError), "timeout" or "oserror".
    """

    def __init__(self, behaviour=None):
        self.behaviour = behaviour or {}
        self.calls = []

    def __call__(self, argv, check, timeout):
        self.calls.append((argv, check, timeout))
        glb, seed = Path(argv[5]), int(argv[6])
        what = self.behaviour.get(seed, "ok")
        if what == "fail":
            raise subprocess.CalledProcessError(1, argv)
        if what == "timeout":
            raise subprocess.TimeoutExpired(argv, timeout)
        if what == "oserror":
            raise PermissionError(13, "Permission denied", argv[0])
        if what == "ok":
            glb.write_bytes(_glb(1.0 + seed))
        return subprocess.CompletedProcess(argv, 0)


@pytest.fixture
def run_main(monkeypatch, tmp_path):
    """Run `main()` with argv, a fake Blender binary on disk and a private database."""
    binary = tmp_path / "blender"
    binary.write_text("#!/bin/sh\n")
    s = new_db()
    task(s, cat(s, "plants"), title=TOMATO_TITLE)
    s.commit()
    monkeypatch.setattr(s, "close", lambda: None)  # keep it readable after main closes it
    monkeypatch.setattr(app.database, "SessionLocal", lambda: s)

    def go(*argv, fake=None, score=False):
        fake = fake or FakeBlender()
        monkeypatch.setattr(subprocess, "run", fake)
        flags = [] if score else ["--no-score"]
        monkeypatch.setattr(
            "sys.argv", ["generate_blender.py", "--blender", str(binary), *flags, *argv]
        )
        return generate_blender.main(), fake, s

    yield go
    close_db(s)


def _report(out: str) -> dict:
    return ast.literal_eval(out.strip().splitlines()[-1])


def test_main_ingests_every_seed_it_asked_blender_for(run_main, capsys):
    rc, fake, db = run_main("-n", "12")
    assert rc == 0
    assert len(fake.calls) == 12
    assert _report(capsys.readouterr().out)["hosted"] == 12
    assert len(db.execute(select(ModelOutput)).scalars().all()) == 12


def test_main_removes_its_temporary_directory(run_main):
    rc, fake, _db = run_main("-n", "2")
    assert rc == 0
    out_dir = Path(fake.calls[0][0][5]).parent
    assert out_dir.name.startswith("blender_")
    assert not out_dir.exists()


def test_main_removes_its_temporary_directory_when_nothing_was_produced(run_main, capsys):
    rc, fake, _db = run_main("-n", "1", fake=FakeBlender({0: "fail"}))
    assert rc == 1
    assert not Path(fake.calls[0][0][5]).parent.exists()
    assert "no .glb produced" in capsys.readouterr().out


def test_main_removes_its_temporary_directory_when_ingest_raises(run_main, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(generate_blender, "ingest_blender", boom)
    fake = FakeBlender()
    with pytest.raises(RuntimeError, match="db down"):
        run_main("-n", "1", fake=fake)
    assert not Path(fake.calls[0][0][5]).parent.exists()


def test_main_names_a_seed_blender_exited_0_on_without_a_glb(run_main, capsys):
    rc, _fake, _db = run_main("-n", "2", fake=FakeBlender({0: "silent"}))
    out = capsys.readouterr().out
    assert rc == 0
    assert "  blender seed 0 failed: exited 0 but wrote no GLB" in out
    assert "seed 1" not in out
    assert _report(out)["hosted"] == 1


def test_main_scopes_an_os_error_launching_blender_to_its_seed(run_main, capsys):
    rc, _fake, _db = run_main("-n", "2", fake=FakeBlender({0: "oserror"}))
    out = capsys.readouterr().out
    assert rc == 0
    assert "  blender seed 0 failed: [Errno 13] Permission denied" in out
    assert _report(out)["hosted"] == 1


def test_main_scopes_a_timeout_and_a_crash_to_their_seeds(run_main, capsys):
    rc, _fake, _db = run_main("-n", "3", fake=FakeBlender({0: "timeout", 1: "fail"}))
    out = capsys.readouterr().out
    assert rc == 0
    assert "  blender seed 0 failed: Command" in out and "timed out after 300 seconds" in out
    assert "  blender seed 1 failed: Command" in out and "returned non-zero exit status 1" in out
    assert _report(out)["hosted"] == 1


def test_main_runs_blender_headless_with_the_script_glb_and_seed(run_main, tmp_path):
    rc, fake, _db = run_main("-n", "2")
    assert rc == 0
    script = str(Path(generate_blender.__file__).resolve().parent.parent / "blender/gen_tomato.py")
    for seed, (argv, check, timeout) in enumerate(fake.calls):
        assert argv[:5] == [str(tmp_path / "blender"), "-b", "-P", script, "--"]
        assert Path(argv[5]).name == f"tomato_{seed}.glb"
        assert argv[6] == str(seed)
        assert (check, timeout) == (True, 300)


def test_main_refuses_a_missing_blender_binary(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(subprocess, "run", FakeBlender())
    monkeypatch.setattr("sys.argv", ["generate_blender.py", "--blender", str(tmp_path / "nope")])
    assert generate_blender.main() == 1
    assert "Blender binary not found" in capsys.readouterr().out


def test_main_refuses_a_missing_generator_script(monkeypatch, tmp_path, capsys):
    binary = tmp_path / "blender"
    binary.write_text("")
    fake = FakeBlender()
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(
        "sys.argv",
        ["generate_blender.py", "--blender", str(binary), "--script", str(tmp_path / "x.py")],
    )
    assert generate_blender.main() == 1
    assert "Blender generator script not found" in capsys.readouterr().out
    assert fake.calls == []


@pytest.mark.parametrize("score, expected", [(True, ["tomato_0"]), (False, [])])
def test_main_scores_with_recon_service_unless_no_score(run_main, monkeypatch, score, expected):
    from app import recon_service

    scored = []
    monkeypatch.setattr(recon_service, "score_and_store", lambda db, out: scored.append(out.title))
    rc, _fake, _db = run_main("-n", "1", score=score)
    assert rc == 0
    assert scored == expected
