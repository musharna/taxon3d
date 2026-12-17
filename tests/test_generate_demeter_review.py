"""Regression tests for the 2026-12-15 correctness review of `scripts/generate_demeter.py`.

Each defect is reproduced beside a positive control. Every test runs on a private in-memory
database (`tests._service_db`), so a result can be compared whole; `main()` runs with
`subprocess.run` replaced by an in-process stand-in that writes the OBJ Demeter's runner would,
and with no GPU, Demeter checkout or scorer service touched.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import trimesh
from sqlalchemy import select

from app.mesh_convert import MeshConvertError
from app.models import Generator, ModelOutput, Task
from scripts import generate_demeter as gd
from tests._service_db import cat, close_db, new_db

# --- fixtures -------------------------------------------------------------------------------


@pytest.fixture
def db():
    s = new_db()
    c = cat(s, "plants")
    for title in gd.SPECIES_TASKS.values():
        s.add(Task(category_id=c.id, title=title, prompt="p"))
    s.commit()
    yield s
    close_db(s)


def _task_id(db, title: str) -> int:
    return db.execute(select(Task.id).where(Task.title == title)).scalar_one()


def _outputs(db, title: str) -> list[ModelOutput]:
    return list(
        db.execute(
            select(ModelOutput)
            .where(ModelOutput.task_id == _task_id(db, title))
            .order_by(ModelOutput.id)
        ).scalars()
    )


def _box_obj(path: Path, z: float = 1.0) -> str:
    trimesh.creation.box(extents=(0.3, 0.2, z)).export(str(path))
    return str(path)


def _to_glb(path):
    return trimesh.load(path, force="mesh").export(file_type="glb")


class FakeRunner:
    """Stands in for `subprocess.run` of `demeter_runner.py`: records each argv and writes a
    distinct box OBJ (height from the call index, so no two are byte-identical) to the path the
    runner is told to write. `fail` maps a sample name to the exception that launch raises."""

    def __init__(self, fail: dict | None = None):
        self.calls: list[list[str]] = []
        self.fail = fail or {}

    def __call__(self, argv, check, timeout):
        assert check is True and timeout == 600
        self.calls.append(list(argv))
        _py, _runner, _ddir, _species, sample, obj = argv
        if sample in self.fail:
            raise self.fail[sample]
        _box_obj(Path(obj), z=1.0 + 0.1 * len(self.calls))
        return subprocess.CompletedProcess(argv, 0)


@pytest.fixture
def cli(tmp_path, monkeypatch, db):
    """Run `main()` with argv, a fake runner, a valid-looking Demeter checkout/env and the private
    db. Returns (run(argv, runner) -> exit code)."""
    env_py = tmp_path / "envpy"
    env_py.write_text("")
    ddir = tmp_path / "Demeter"
    ddir.mkdir()
    (ddir / "decode.py").write_text("")
    import app.database
    import app.recon_service

    monkeypatch.setattr(app.database, "SessionLocal", lambda: db)
    scored: list[int] = []
    monkeypatch.setattr(app.recon_service, "score_and_store", lambda d, out: scored.append(out.id))

    def run(args, runner):
        monkeypatch.setattr(subprocess, "run", runner)
        monkeypatch.setattr(
            sys,
            "argv",
            ["generate_demeter.py", "--env-python", str(env_py), "--demeter-dir", str(ddir), *args],
        )
        return gd.main()

    run.scored = scored
    run.ddir = ddir
    return run


# --- 1. source is passed to register_output, so the generator gets its paradigm --------------


def test_generator_is_classified_procedural_expert(db, tmp_path):
    report = gd.ingest_demeter(db, [_box_obj(tmp_path / "demeter_maize_a.obj")], to_glb=_to_glb)
    assert report == {"hosted": 1, "skipped": 0, "errors": 0, "by_variant": {"maize": 1}}
    gen = db.execute(select(Generator).where(Generator.slug == "demeter")).scalar_one()
    assert gen.paradigm == "procedural_expert"
    (out,) = _outputs(db, gd.MAIZE_TITLE)
    assert out.source == "procedural:demeter"
    assert out.generator_id == gen.id


def test_a_blank_paradigm_demeter_generator_is_healed(db, tmp_path):
    db.add(Generator(slug="demeter", name="Demeter", paradigm=None))
    db.commit()
    gd.ingest_demeter(db, [_box_obj(tmp_path / "demeter_maize_b.obj")], to_glb=_to_glb)
    gen = db.execute(select(Generator).where(Generator.slug == "demeter")).scalar_one()
    assert gen.paradigm == "procedural_expert"


# --- 2. a face-less mesh is a MeshConvertError (skipped), not a TypeError (error) ------------


def _faceless_obj(path: Path) -> str:
    # trimesh drops the NaN vertex and with it the only face, leaving two loose vertices.
    path.write_text("v nan 0 0\nv 1 0 0\nv 0 1 2\nf 1 2 3\n")
    return str(path)


def test_faceless_mesh_raises_mesh_convert_error(tmp_path):
    with pytest.raises(MeshConvertError, match="no faces"):
        gd.obj_to_glb_yup(_faceless_obj(tmp_path / "nan.obj"))


def test_faceless_mesh_is_skipped_beside_a_good_one(db, tmp_path):
    paths = [_faceless_obj(tmp_path / "nan.obj"), _box_obj(tmp_path / "good.obj")]
    report = gd.ingest_demeter(db, paths, to_glb=gd.obj_to_glb_yup)
    assert report == {"hosted": 1, "skipped": 1, "errors": 0, "by_variant": {"maize": 1}}
    assert [o.title for o in _outputs(db, gd.MAIZE_TITLE)] == ["good"]


# --- 3. a negative limit is refused, not read as "drop the last n" ---------------------------


def test_negative_limit_is_refused(db, tmp_path):
    paths = [_box_obj(tmp_path / "a.obj"), _box_obj(tmp_path / "b.obj", z=2.0)]
    with pytest.raises(ValueError, match="limit"):
        gd.ingest_demeter(db, paths, to_glb=_to_glb, limit=-1)
    assert _outputs(db, gd.MAIZE_TITLE) == []


@pytest.mark.parametrize(("limit", "hosted"), [(0, 0), (1, 1), (2, 2), (5, 2), (None, 2)])
def test_non_negative_limit_caps_the_batch(db, tmp_path, limit, hosted):
    paths = [_box_obj(tmp_path / "a.obj"), _box_obj(tmp_path / "b.obj", z=2.0)]
    report = gd.ingest_demeter(db, paths, to_glb=_to_glb, limit=limit)
    assert report["hosted"] == hosted
    assert [o.title for o in _outputs(db, gd.MAIZE_TITLE)] == ["a", "b"][:hosted]


# --- 4. main(): a species with no subject task is refused before any GPU run ------------------


def test_unknown_species_is_refused_before_running(cli, db, capsys):
    runner = FakeRunner()
    assert cli(["--species", "tobacco", "--no-score"], runner) == 1
    assert runner.calls == []
    assert "tobacco" in capsys.readouterr().out
    assert _outputs(db, gd.MAIZE_TITLE) == []


def test_known_species_attaches_to_its_own_subject(cli, db):
    runner = FakeRunner()
    assert cli(["--species", "soybean", "--samples", "s1", "--no-score"], runner) == 0
    (out,) = _outputs(db, gd.SOYBEAN_TITLE)
    assert out.title == "demeter_soybean_s1"
    assert json.loads(out.meta_json)["variant"] == "soybean"
    assert _outputs(db, gd.MAIZE_TITLE) == []


# --- 5. main(): every generated sample is ingested, not only the first ten -------------------


def test_more_than_ten_samples_are_all_ingested(cli, db):
    names = [f"s{i:02d}" for i in range(12)]
    runner = FakeRunner()
    assert cli(["--samples", ",".join(names), "--no-score"], runner) == 0
    assert len(runner.calls) == 12
    assert [o.title for o in _outputs(db, gd.MAIZE_TITLE)] == [f"demeter_maize_{n}" for n in names]


# --- 6. main(): the temp dir of OBJs is removed, on success and on failure -------------------


def _out_dirs(runner):
    return {Path(c[-1]).parent for c in runner.calls}


def test_temp_dir_is_removed_after_ingest(cli):
    runner = FakeRunner()
    assert cli(["--samples", "a,b", "--no-score"], runner) == 0
    (out_dir,) = _out_dirs(runner)
    assert not out_dir.exists()


def test_temp_dir_is_removed_when_nothing_was_produced(cli):
    runner = FakeRunner(fail={"a": subprocess.CalledProcessError(1, "x")})
    assert cli(["--samples", "a", "--no-score"], runner) == 1
    (out_dir,) = _out_dirs(runner)
    assert not out_dir.exists()


def test_temp_dir_is_removed_when_ingest_raises(cli, db):
    db.query(Task).filter(Task.title == gd.MAIZE_TITLE).delete()
    db.commit()
    runner = FakeRunner()
    with pytest.raises(RuntimeError, match="subject task not found"):
        cli(["--samples", "a", "--no-score"], runner)
    (out_dir,) = _out_dirs(runner)
    assert not out_dir.exists()


# --- 7. main(): sample names reach the runner verbatim, one OBJ each in the temp dir ----------


def test_ordinary_sample_names_run(cli, db):
    runner = FakeRunner()
    names = ["10008da", "a.b", "x-y_z", "ünï"]
    assert cli(["--samples", ",".join(names), "--no-score"], runner) == 0
    assert [c[4] for c in runner.calls] == names
    (out_dir,) = _out_dirs(runner)
    assert [c[5] for c in runner.calls] == [str(out_dir / f"demeter_maize_{n}.obj") for n in names]


# --- 8. main(): a launch OSError fails that sample only -------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        PermissionError(13, "Permission denied"),
        OSError(8, "Exec format error"),
        FileNotFoundError(2, "No such file"),
        subprocess.CalledProcessError(1, "x"),
        subprocess.TimeoutExpired("x", 600),
    ],
)
def test_one_failing_sample_does_not_abort_the_rest(cli, db, capsys, exc):
    runner = FakeRunner(fail={"bad": exc})
    assert cli(["--samples", "bad,good", "--no-score"], runner) == 0
    assert "demeter sample bad failed" in capsys.readouterr().out
    assert [o.title for o in _outputs(db, gd.MAIZE_TITLE)] == ["demeter_maize_good"]


# --- 9. main(): a sample named twice is generated once --------------------------------------


def test_duplicate_sample_is_generated_once(cli, db, capsys):
    runner = FakeRunner()
    assert cli(["--samples", "a, a ,b,,a", "--no-score"], runner) == 0
    assert [c[4] for c in runner.calls] == ["a", "b"]
    assert "'hosted': 2" in capsys.readouterr().out
    assert [o.title for o in _outputs(db, gd.MAIZE_TITLE)] == [
        "demeter_maize_a",
        "demeter_maize_b",
    ]


# --- remaining paths: refusals, scorer wiring, swallowed rollbacks --------------------------


def test_missing_env_python_is_refused(cli, tmp_path, monkeypatch, capsys):
    runner = FakeRunner()
    monkeypatch.setattr(subprocess, "run", runner)
    missing = tmp_path / "no-such-python"
    monkeypatch.setattr(
        sys,
        "argv",
        ["g", "--env-python", str(missing), "--demeter-dir", str(cli.ddir), "--no-score"],
    )
    assert gd.main() == 1
    assert runner.calls == []
    assert capsys.readouterr().out == f"Demeter env python not found: {missing}\n"


def test_missing_checkout_is_refused(cli, tmp_path, capsys):
    (cli.ddir / "decode.py").unlink()
    runner = FakeRunner()
    assert cli(["--no-score"], runner) == 1
    assert runner.calls == []
    assert capsys.readouterr().out == f"Demeter checkout not found at: {cli.ddir}\n"


def test_runner_that_writes_no_obj_is_not_ingested(cli, db, capsys):
    runner = FakeRunner()

    def silent(argv, check, timeout):
        if argv[4] == "quiet":  # exit 0 but no file, as an open3d write that failed
            runner.calls.append(list(argv))
            return subprocess.CompletedProcess(argv, 0)
        return runner(argv, check, timeout)

    assert cli(["--samples", "quiet", "--no-score"], silent) == 1
    assert capsys.readouterr().out == "no Demeter mesh produced\n"
    assert cli(["--samples", "quiet,loud", "--no-score"], silent) == 0
    assert [o.title for o in _outputs(db, gd.MAIZE_TITLE)] == ["demeter_maize_loud"]


def test_default_run_scores_each_output_and_carries_the_default_caveat(cli, db):
    runner = FakeRunner()
    assert cli(["--samples", "a,b"], runner) == 0
    outs = _outputs(db, gd.MAIZE_TITLE)
    assert cli.scored == [o.id for o in outs]
    assert [json.loads(o.meta_json)["caveat"] for o in outs] == [gd.DEMETER_CAVEAT] * 2
    assert [o.attribution for o in outs] == [f"{gd.DEMETER_ATTRIBUTION} [maize]"] * 2


def test_empty_caveat_is_omitted_and_no_score_skips_the_scorer(cli, db):
    runner = FakeRunner()
    assert cli(["--samples", "a", "--caveat", "", "--no-score"], runner) == 0
    (out,) = _outputs(db, gd.MAIZE_TITLE)
    assert "caveat" not in json.loads(out.meta_json)
    assert cli.scored == []


def test_unreadable_path_is_skipped(db, tmp_path):
    missing = str(tmp_path / "gone.obj")
    with pytest.raises(MeshConvertError, match="trimesh load failed"):
        gd.obj_to_glb_yup(missing)
    report = gd.ingest_demeter(
        db, [missing, _box_obj(tmp_path / "ok.obj")], to_glb=gd.obj_to_glb_yup
    )
    assert report == {"hosted": 1, "skipped": 1, "errors": 0, "by_variant": {"maize": 1}}


def test_unknown_subject_task_raises_before_reading_paths(db):
    seen = []
    with pytest.raises(RuntimeError, match="subject task not found: 'Nope'"):
        gd.ingest_demeter(db, ["x.obj"], to_glb=seen.append, task_title="Nope")
    assert seen == []


def test_a_failing_rollback_is_swallowed_and_the_batch_goes_on(db, tmp_path, monkeypatch, capsys):
    """Scorer failure and converter crash both roll back; a rollback that itself raises must not
    abort the batch (the next path is still hosted)."""
    calls = []

    def bad_rollback():
        calls.append("rollback")
        raise RuntimeError("rollback failed")

    monkeypatch.setattr(db, "rollback", bad_rollback)
    a = _box_obj(tmp_path / "a.obj")
    b = _box_obj(tmp_path / "b.obj", z=2.0)

    def to_glb(path):
        if path.endswith("crash.obj"):
            raise RuntimeError("converter crashed")
        return _to_glb(path)

    def score_fn(_db, out):
        if out.title == "a":
            raise RuntimeError("scorer down")

    report = gd.ingest_demeter(
        db, [a, str(tmp_path / "crash.obj"), b], to_glb=to_glb, score_fn=score_fn
    )
    assert report == {"hosted": 2, "skipped": 0, "errors": 1, "by_variant": {"maize": 2}}
    assert calls == ["rollback", "rollback"]
    out = capsys.readouterr().out
    assert "score failed for" in out and "scorer down" in out
    assert "  error crash: converter crashed\n" in out
    assert [o.title for o in _outputs(db, gd.MAIZE_TITLE)] == ["a", "b"]


def test_running_the_file_as_a_script_exits_with_main_status(monkeypatch, capsys):
    import runpy

    monkeypatch.setattr(sys, "argv", ["generate_demeter.py", "--species", "tobacco"])
    monkeypatch.setattr(sys, "path", list(sys.path))  # the script prepends the repo root
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(gd.__file__, run_name="__main__")
    assert exc.value.code == 1
    assert "no subject task for Demeter species 'tobacco'" in capsys.readouterr().out
