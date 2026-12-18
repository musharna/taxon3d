"""`scripts/generate_xfrog.main`: the FBX→GLB conversion loop and its hand-off to ingest.

Blender is never run: `subprocess.run` is replaced by a fake that plays Blender's part (it writes
a GLB to the `out` path in the JSON argument, or does not, or fails), the scorer is a recording
stub, and the "XfrogPlants library" is a tree of empty `.FBX` files under `tmp_path`.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import trimesh
from sqlalchemy import select

from app import recon_service
from app.database import SessionLocal, init_db
from app.models import Category, Generator, ModelOutput, Task
from scripts import generate_xfrog
from scripts.generate_xfrog import CROPS, main

TOMATO = CROPS["tomato"]["task_title"]
MAIZE = CROPS["maize"]["task_title"]


def setup_module(_m):
    init_db()
    db = SessionLocal()
    try:
        cat = db.query(Category).filter_by(slug="plants").first()
        if cat is None:
            cat = Category(slug="plants", name="Plants")
            db.add(cat)
            db.flush()
        for title in (TOMATO, MAIZE):
            if db.query(Task).filter_by(title=title).first() is None:
                db.add(Task(category_id=cat.id, title=title, prompt="p"))
        db.commit()
    finally:
        db.close()


def _glb(stage: int) -> bytes:
    # Distinct bytes per stage, so register_output's content dedup never merges two tests.
    return trimesh.creation.box(extents=(1.0, 1.0 + stage / 1000.0, 2.0)).export(file_type="glb")


class FakeBlender:
    """Stands in for `subprocess.run([...blender, "-b", "-P", script, "--", json])`.

    `behaviour[stage]` is one of: "ok" (write a GLB, exit 0), "silent" (exit 0, write nothing —
    what Blender does by default when the -P script raises), or an exception to raise.
    """

    def __init__(self, behaviour=None):
        self.behaviour = behaviour or {}
        self.calls: list[list[str]] = []

    def __call__(self, argv, **kw):
        self.calls.append(list(argv))
        assert kw.get("check") is True and kw.get("timeout")
        payload = json.loads(argv[argv.index("--") + 1])
        stage = int(Path(payload["src"]).stem.rsplit("_", 1)[1])
        b = self.behaviour.get(stage, "ok")
        if isinstance(b, BaseException):
            raise b
        if b == "ok":
            Path(payload["out"]).write_bytes(_glb(stage))
        return subprocess.CompletedProcess(argv, 0)

    def stages(self):
        return [
            int(Path(json.loads(c[c.index("--") + 1])["src"]).stem.rsplit("_", 1)[1])
            for c in self.calls
        ]

    def workdirs(self):
        return {Path(c[c.index("-P") + 1]).parent for c in self.calls}


@pytest.fixture
def lib(tmp_path):
    """A fake XfrogPlants_Agriculture tree with tomato stages 1..12 and maize 1..9."""
    root = tmp_path / "XfrogPlants_Agriculture"
    for crop, n in (("tomato", 12), ("maize", 9)):
        d = root / CROPS[crop]["model_dir"]
        d.mkdir(parents=True)
        for s in range(1, n + 1):
            (d / f"{CROPS[crop]['ag_code']}_{s}.FBX").write_bytes(b"fbx")
    blender = tmp_path / "blender"
    blender.write_text("#!/bin/sh\n")
    return root, blender


@pytest.fixture
def run_main(monkeypatch, lib):
    root, blender = lib

    def _run(*extra, fake=None, score=None):
        fake = fake or FakeBlender()
        monkeypatch.setattr(subprocess, "run", fake)
        monkeypatch.setattr(
            recon_service, "score_and_store", score or (lambda *_a, **_k: None), raising=True
        )
        argv = ["generate_xfrog.py", "--xfrog-dir", str(root), "--blender", str(blender)]
        monkeypatch.setattr(sys, "argv", argv + list(extra))
        return main(), fake

    return _run


def _outputs(slug):
    db = SessionLocal()
    try:
        return (
            db.execute(select(ModelOutput).join(Generator).where(Generator.slug == slug))
            .scalars()
            .all()
        )
    finally:
        db.close()


def _report(stdout: str) -> dict:
    """The report dict main() prints as its last line."""
    return ast.literal_eval(stdout.strip().splitlines()[-1])


# --- regressions ---------------------------------------------------------------------------


def test_blender_is_told_to_fail_when_the_convert_script_raises(run_main):
    """Blender's -P exits 0 when the script raises unless --python-exit-code is set, so
    `check=True` could never see a failed conversion."""
    rc, fake = run_main("--stages", "2", "--no-score")
    assert rc == 0
    argv = fake.calls[0]
    assert "--python-exit-code" in argv
    code = argv[argv.index("--python-exit-code") + 1]
    assert int(code) != 0
    # The flag is Blender's own, so it must come before the "--" that ends Blender's options.
    assert argv.index("--python-exit-code") < argv.index("--")


def test_stage_that_exits_zero_without_a_glb_is_named(run_main, capsys):
    rc, fake = run_main("--stages", "3,5", "--no-score", fake=FakeBlender({5: "silent"}))
    assert rc == 0
    out = capsys.readouterr().out
    assert "stage 5" in out and "no GLB" in out
    # positive control: the good stage is still hosted, and only it
    assert _report(out)["by_variant"] == {"xfrog-AG15-s3": 1}


def test_os_error_on_one_stage_does_not_abort_the_batch(run_main, capsys):
    fake = FakeBlender({6: PermissionError(13, "Permission denied", "blender")})
    rc, fake = run_main("--stages", "6,7", "--no-score", fake=fake)
    assert rc == 0
    assert fake.stages() == [6, 7]
    out = capsys.readouterr().out
    assert "stage 6 convert failed" in out and "Permission denied" in out
    assert _report(out)["by_variant"] == {"xfrog-AG15-s7": 1}


def test_work_dir_is_removed_after_a_run(run_main):
    rc, fake = run_main("--stages", "4", "--no-score")
    assert rc == 0
    (work,) = fake.workdirs()
    assert work.name.startswith("xfrog_")
    assert not work.exists()


def test_work_dir_is_removed_when_nothing_converts(run_main):
    fake = FakeBlender({4: subprocess.CalledProcessError(1, "blender")})
    rc, fake = run_main("--stages", "4", "--no-score", fake=fake)
    assert rc == 1
    (work,) = fake.workdirs()
    assert not work.exists()


def test_work_dir_is_removed_when_ingest_raises(run_main, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("subject task not found")

    monkeypatch.setattr(generate_xfrog, "ingest_xfrog", boom)
    with pytest.raises(RuntimeError):
        _rc, fake = run_main("--stages", "4", "--no-score")
    # run_main raised before returning the fake; read the one it installed.
    work_dirs = subprocess.run.workdirs()
    assert len(work_dirs) == 1
    assert not next(iter(work_dirs)).exists()


def test_duplicate_stages_are_converted_once(run_main, capsys):
    rc, fake = run_main("--stages", "8,8, 8", "--no-score")
    assert rc == 0
    assert fake.stages() == [8]
    assert _report(capsys.readouterr().out)["by_variant"] == {"xfrog-AG15-s8": 1}


# --- positive paths and every early exit ----------------------------------------------------


def test_default_tomato_arc_is_converted_in_order_and_scored(run_main, capsys):
    scored = []
    rc, fake = run_main(score=lambda db, out: scored.append(out.id))
    assert rc == 0
    assert fake.stages() == CROPS["tomato"]["stages"]
    assert len(scored) == len(CROPS["tomato"]["stages"])
    argv = fake.calls[0]
    assert argv[1] == "-b"
    assert argv[argv.index("-P") + 1].endswith("fbx2glb.py")
    payload = json.loads(argv[-1])
    assert payload["max_faces"] == 45000
    report = _report(capsys.readouterr().out)
    assert report["hosted"] == 4 and report["errors"] == 0
    assert sorted(report["by_variant"]) == sorted(
        f"xfrog-AG15-s{s}" for s in CROPS["tomato"]["stages"]
    )


def test_maize_crop_uses_its_dir_code_and_title(run_main):
    rc, fake = run_main("--crop", "maize", "--stages", "6", "--max-faces", "1234", "--no-score")
    assert rc == 0
    payload = json.loads(fake.calls[0][-1])
    assert Path(payload["src"]).name == "AG20_6.FBX"
    assert Path(payload["src"]).parent.name == CROPS["maize"]["model_dir"]
    assert payload["max_faces"] == 1234
    (out,) = _outputs("xfrog-AG20-s6")
    db = SessionLocal()
    try:
        assert db.get(Task, out.task_id).title == MAIZE
    finally:
        db.close()


def test_no_score_skips_the_scorer(run_main):
    called = []
    rc, _ = run_main("--stages", "9", "--no-score", score=lambda *a: called.append(a))
    assert rc == 0
    assert called == []


def test_missing_fbx_is_named_and_skipped(run_main, capsys):
    rc, fake = run_main("--stages", "10,99", "--no-score")
    assert rc == 0
    assert fake.stages() == [10]
    assert "stage 99: AG15_99.FBX not found" in capsys.readouterr().out


@pytest.mark.parametrize(
    "exc",
    [
        subprocess.CalledProcessError(1, "blender"),
        subprocess.TimeoutExpired("blender", 600),
        FileNotFoundError(2, "No such file", "blender"),
    ],
)
def test_only_failed_conversions_returns_1(run_main, capsys, exc):
    rc, _ = run_main("--stages", "11", "--no-score", fake=FakeBlender({11: exc}))
    assert rc == 1
    out = capsys.readouterr().out
    assert "stage 11 convert failed" in out
    assert "no Xfrog tomato stages converted" in out


def test_missing_xfrog_dir_returns_1(run_main, monkeypatch, capsys, tmp_path):
    root, blender = tmp_path / "nope", tmp_path / "blender"
    fake = FakeBlender()
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(sys, "argv", ["x", "--xfrog-dir", str(root), "--blender", str(blender)])
    assert main() == 1
    assert "XFROG_AGRICULTURE_DIR" in capsys.readouterr().out
    assert fake.calls == []


def test_unset_xfrog_dir_returns_1(monkeypatch, capsys):
    monkeypatch.delenv("XFROG_AGRICULTURE_DIR", raising=False)
    monkeypatch.setattr(sys, "argv", ["x"])
    assert main() == 1
    assert "XFROG_AGRICULTURE_DIR" in capsys.readouterr().out


def test_missing_blender_returns_1(monkeypatch, capsys, lib, tmp_path):
    root, _ = lib
    monkeypatch.setattr(
        sys, "argv", ["x", "--xfrog-dir", str(root), "--blender", str(tmp_path / "no-blender")]
    )
    assert main() == 1
    assert "Blender binary not found" in capsys.readouterr().out


def test_missing_crop_dir_returns_1(monkeypatch, capsys, tmp_path):
    root = tmp_path / "empty-lib"
    root.mkdir()
    blender = tmp_path / "blender"
    blender.write_text("")
    monkeypatch.setattr(sys, "argv", ["x", "--xfrog-dir", str(root), "--blender", str(blender)])
    assert main() == 1
    assert "tomato model dir not found" in capsys.readouterr().out


def test_env_vars_supply_the_defaults(monkeypatch, lib):
    root, blender = lib
    monkeypatch.setenv("XFROG_AGRICULTURE_DIR", str(root))
    monkeypatch.setenv("BLENDER_BIN", str(blender))
    fake = FakeBlender()
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(sys, "argv", ["x", "--stages", "12", "--no-score"])
    assert main() == 0
    assert fake.calls[0][0] == str(blender)


def test_convert_script_is_valid_python():
    compile(generate_xfrog._FBX_CONVERT, "fbx2glb.py", "exec")
