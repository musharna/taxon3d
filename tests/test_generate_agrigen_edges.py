"""Edge, regression and property tests for scripts/generate_agrigen.py.

`main()` is driven end to end with subprocess, the AgriGen venv, the DB session and the GLB
post-processing all faked: no AgriGen checkout, no Blender, no GPU, no scorer service, no network.
`ingest_agrigen` is driven against the isolated test DB (conftest) or a fake session.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import trimesh
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app import ingest
from app.database import SessionLocal, init_db
from app.mesh_convert import MeshConvertError
from app.models import Category, Generator, ModelOutput, Task
from scripts import generate_agrigen as ga

TOMATO = ga.TOMATO_TITLE


def setup_module(_m):
    init_db()


def _ensure_task(db, title=TOMATO):
    if db.execute(select(Task).where(Task.title == title)).scalars().first() is not None:
        return
    cat = db.query(Category).filter_by(slug="plants").first()
    if cat is None:
        cat = Category(slug="plants", name="Plants")
        db.add(cat)
        db.flush()
    db.add(Task(category_id=cat.id, title=title, prompt="p"))
    db.commit()


def _box_glb(size=1.0) -> bytes:
    return trimesh.creation.box(extents=(size, size, size)).export(file_type="glb")


# ---------------------------------------------------------------------------------------------
# Fakes for the session-free paths
# ---------------------------------------------------------------------------------------------


class FakeDB:
    """Just enough of a Session for ingest_agrigen: the task lookup, commit, rollback, close."""

    def __init__(self, task=NS(id=7), fail_rollback=False):
        self.task = task
        self.commits = 0
        self.rollbacks = 0
        self.closed = False
        self.fail_rollback = fail_rollback

    def execute(self, _stmt):
        task = self.task
        return NS(scalars=lambda: NS(first=lambda: task))

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1
        if self.fail_rollback:
            raise RuntimeError("rollback failed too")

    def close(self):
        self.closed = True


class Registrar:
    """Stand-in for ingest.register_output that records every call."""

    def __init__(self, fail_for=()):
        self.calls = []
        self.fail_for = set(fail_for)

    def __call__(self, db, **kw):
        self.calls.append(kw)
        if kw["title"] in self.fail_for:
            raise ValueError(f"register refused {kw['title']}")
        return NS(id=len(self.calls), **{"source": None}), True


# ---------------------------------------------------------------------------------------------
# main(): subprocess + temp dir + ingest wiring, all faked
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def agrigen_dir(tmp_path):
    py = tmp_path / "agrigen" / "backend" / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n")
    return tmp_path / "agrigen"


@pytest.fixture
def harness(monkeypatch, agrigen_dir):
    """Run main() with every external effect faked. Returns a namespace to tweak and inspect."""
    import app.database
    import app.recon_service
    import scripts.agrigen_glb

    h = NS(
        runs=[],
        db=FakeDB(),
        registrar=Registrar(),
        recolored=0,
        # per-seed behaviour of the fake runner: "ok" | "nofile" | Exception instance
        seed_behaviour={},
    )

    def fake_run(cmd, **kw):
        h.runs.append((cmd, kw))
        seed = int(cmd[3])
        behaviour = h.seed_behaviour.get(seed, "ok")
        if isinstance(behaviour, BaseException):
            raise behaviour
        if behaviour == "ok":
            Path(cmd[2]).write_bytes(_box_glb(1.0 + seed))
        return subprocess.CompletedProcess(cmd, 0)

    def fake_recolor(data):
        h.recolored += 1
        return data

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(app.database, "SessionLocal", lambda: h.db)
    monkeypatch.setattr(scripts.agrigen_glb, "recolor_leaves", fake_recolor)
    monkeypatch.setattr(scripts.agrigen_glb, "reorient_upright", lambda data: data)
    monkeypatch.setattr(app.recon_service, "score_and_store", lambda db, out: None)
    monkeypatch.setattr(ingest, "register_output", h.registrar)

    def run(*argv):
        monkeypatch.setattr(
            sys, "argv", ["generate_agrigen.py", "--agrigen-dir", str(agrigen_dir), *argv]
        )
        return ga.main()

    h.run = run
    return h


def test_main_happy_path_single_seed(harness, capsys):
    """Positive control: one seed → one runner call with the right argv/env → one registration."""
    assert harness.run("-n", "1") == 0
    ((cmd, kw),) = harness.runs
    assert cmd[0].endswith("backend/.venv/bin/python")
    assert cmd[1].endswith("agrigen_runner.py")
    assert cmd[3:] == ["0", "20000", "--crop", "tomato"]
    assert kw["check"] is True and kw["timeout"] == 600
    assert kw["env"]["PYTHONPATH"].endswith("backend")
    (call,) = harness.registrar.calls
    assert call["title"] == "tomato_0"
    assert call["meta"]["caveat"] == ga.AGRIGEN_CAVEAT
    assert harness.recolored == 1
    assert harness.db.closed
    assert "'hosted': 1" in capsys.readouterr().out


def test_main_ingests_every_generated_seed_past_ten(harness):
    """-n 12 generated twelve plants and ingested only ten: ingest_agrigen's default limit=10
    silently dropped the last two (each up to ten minutes of generation)."""
    assert harness.run("-n", "12") == 0
    assert len(harness.runs) == 12
    titles = [c["title"] for c in harness.registrar.calls]
    assert titles == [f"tomato_{i}" for i in range(12)]


def test_main_removes_its_temp_dir(harness):
    """The GLBs are copied into storage by register_output; the mkdtemp dir was left behind on
    every run."""
    assert harness.run("-n", "2") == 0
    out_dir = Path(harness.runs[0][0][2]).parent
    assert not out_dir.exists()


def test_main_removes_its_temp_dir_when_nothing_was_produced(harness):
    harness.seed_behaviour[0] = subprocess.CalledProcessError(1, "x")
    assert harness.run("-n", "1") == 1
    assert not Path(harness.runs[0][0][2]).parent.exists()


def test_main_survives_a_seed_whose_interpreter_cannot_exec(harness, capsys):
    """A venv python that exists but cannot be executed raises PermissionError (an OSError, not
    FileNotFoundError): it escaped the per-seed handler and crashed the whole run."""
    harness.seed_behaviour[0] = PermissionError(13, "Permission denied")
    assert harness.run("-n", "2") == 0
    assert [c["title"] for c in harness.registrar.calls] == ["tomato_1"]
    assert "seed 0 failed" in capsys.readouterr().out


@pytest.mark.parametrize(
    "exc",
    [
        subprocess.CalledProcessError(2, "runner"),
        subprocess.TimeoutExpired("runner", 600),
        FileNotFoundError(2, "No such file"),
    ],
)
def test_main_scopes_runner_failures_to_the_seed(harness, exc, capsys):
    harness.seed_behaviour[1] = exc
    assert harness.run("-n", "3") == 0
    assert [c["title"] for c in harness.registrar.calls] == ["tomato_0", "tomato_2"]
    assert "seed 1 failed" in capsys.readouterr().out


def test_main_names_a_seed_that_exited_zero_but_wrote_no_glb(harness, capsys):
    """Runner exit 0 with no output file was dropped without a word."""
    harness.seed_behaviour[0] = "nofile"
    assert harness.run("-n", "2") == 0
    assert [c["title"] for c in harness.registrar.calls] == ["tomato_1"]
    assert "seed 0" in capsys.readouterr().out


def test_main_all_seeds_failed_returns_1(harness, capsys):
    harness.seed_behaviour.update({0: "nofile", 1: subprocess.CalledProcessError(1, "x")})
    assert harness.run("-n", "2") == 1
    assert "no .glb produced" in capsys.readouterr().out
    assert harness.registrar.calls == []


@pytest.mark.parametrize("n", ["0", "-3"])
def test_main_nonpositive_n_produces_nothing(harness, n):
    assert harness.run("-n", n) == 1
    assert harness.runs == []


def test_main_missing_venv_returns_1_without_running(harness, agrigen_dir, capsys):
    (agrigen_dir / "backend" / ".venv" / "bin" / "python").unlink()
    assert harness.run() == 1
    assert harness.runs == []
    assert "venv python not found" in capsys.readouterr().out


def test_main_agrigen_dir_from_env(harness, monkeypatch, agrigen_dir):
    monkeypatch.setenv("AGRIGEN_DIR", str(agrigen_dir))
    monkeypatch.setattr(sys, "argv", ["generate_agrigen.py"])
    assert ga.main() == 0
    assert harness.runs[0][0][0].startswith(str(agrigen_dir))


def test_main_flags_no_recolor_no_score_and_empty_caveat(harness, monkeypatch):
    seen = {}

    def spy(db, glbs, **kw):
        seen.update(kw, glbs=list(glbs))
        seen["converted"] = kw["to_glb"](seen["glbs"][0])  # while the temp dir still exists
        return {"hosted": 0, "skipped": 0, "errors": 0, "by_variant": {}}

    monkeypatch.setattr(ga, "ingest_agrigen", spy)
    assert harness.run("--crop", "maize", "--no-recolor", "--no-score", "--caveat", "") == 0
    assert seen["score_fn"] is None
    assert seen["caveat"] is None  # "" means omit the badge
    assert seen["variant"] == "maize"
    assert seen["task_title"] == ga.MAIZE_TITLE
    assert seen["attribution"] == ga.AGRIGEN_CROPS["maize"]["attribution"]
    assert seen["converted"][:4] == b"glTF"
    assert harness.recolored == 0
    assert harness.db.closed


def test_main_custom_caveat_and_default_score_fn(harness, monkeypatch):
    import app.recon_service

    seen = {}
    monkeypatch.setattr(
        ga, "ingest_agrigen", lambda db, glbs, **kw: seen.update(kw) or {"hosted": 0}
    )
    assert harness.run("--crop", "rose", "--caveat", "custom badge") == 0
    assert seen["caveat"] == "custom badge"
    assert seen["score_fn"] is app.recon_service.score_and_store
    assert seen["variant"] == "rose"


def test_main_closes_the_session_when_ingest_raises(harness, monkeypatch):
    def boom(db, glbs, **kw):
        raise RuntimeError("subject task not found")

    monkeypatch.setattr(ga, "ingest_agrigen", boom)
    with pytest.raises(RuntimeError):
        harness.run()
    assert harness.db.closed


def test_crop_table_is_complete():
    for name, crop in ga.AGRIGEN_CROPS.items():
        assert crop["variant"] == name
        assert set(crop) == {"variant", "task_title", "attribution", "caveat"}
        assert all(isinstance(v, str) and v for v in crop.values())


# ---------------------------------------------------------------------------------------------
# ingest_agrigen against the real (isolated) test DB
# ---------------------------------------------------------------------------------------------


def test_ingest_registers_agrigen_with_its_paradigm():
    """The provenance was assigned to out.source AFTER register_output, so the classifier never
    saw it; the slug "agrigen" matches no keyword rule, so the generator was created (or left)
    with a blank paradigm and shown as an unclassified method."""
    db = SessionLocal()
    try:
        _ensure_task(db)
        report = ga.ingest_agrigen(
            db, ["para_0.glb"], to_glb=lambda p: _box_glb(3.17), variant="agriPara"
        )
        assert report["hosted"] == 1
        gen = db.execute(select(Generator).where(Generator.slug == "agrigen")).scalars().one()
        assert gen.paradigm == "procedural_expert"
        out = (
            db.execute(select(ModelOutput).where(ModelOutput.attribution.contains("agriPara")))
            .scalars()
            .one()
        )
        assert out.source == "procedural:agrigen"
        assert out.license == ga.AGRIGEN_LICENSE
        assert out.external_url is None
    finally:
        db.close()


def test_ingest_scopes_an_unusable_path_entry_to_that_entry():
    """Path(None) raised TypeError before the per-asset try, aborting the whole batch."""
    db = SessionLocal()
    try:
        _ensure_task(db)
        report = ga.ingest_agrigen(
            db, [None, "ok_0.glb"], to_glb=lambda p: _box_glb(3.31), variant="agriNone"
        )
        assert report["errors"] == 1
        assert report["hosted"] == 1
        assert report["by_variant"] == {"agriNone": 1}
    finally:
        db.close()


def test_ingest_unknown_task_raises_runtime_error():
    db = SessionLocal()
    try:
        with pytest.raises(RuntimeError, match="subject task not found"):
            ga.ingest_agrigen(db, ["a.glb"], to_glb=_box_glb, task_title="no such task ✗")
    finally:
        db.close()


def test_ingest_successful_score_is_committed():
    db = SessionLocal()
    try:
        _ensure_task(db)
        scored = []

        def score(db_, out):
            scored.append(out.id)

        report = ga.ingest_agrigen(
            db, ["sc_0.glb"], to_glb=lambda p: _box_glb(3.53), score_fn=score, variant="agriSc"
        )
        assert report == {"hosted": 1, "skipped": 0, "errors": 0, "by_variant": {"agriSc": 1}}
        assert len(scored) == 1
    finally:
        db.close()


# ---------------------------------------------------------------------------------------------
# ingest_agrigen with a fake session: rollback paths that the real DB never takes
# ---------------------------------------------------------------------------------------------


def test_ingest_failing_rollback_after_error_does_not_abort_batch():
    db = FakeDB(fail_rollback=True)
    reg = Registrar(fail_for={"bad_0"})
    with mock.patch.object(ingest, "register_output", reg):
        report = ga.ingest_agrigen(db, ["bad_0.glb", "good_1.glb"], to_glb=lambda p: b"x")
    assert report["errors"] == 1 and report["hosted"] == 1


def test_ingest_failing_rollback_after_score_error_keeps_object_hosted():
    db = FakeDB(fail_rollback=True)

    def bad_score(db_, out):
        raise RuntimeError("scorer down")

    with mock.patch.object(ingest, "register_output", Registrar()):
        report = ga.ingest_agrigen(
            db, ["a.glb", "b.glb"], to_glb=lambda p: b"x", score_fn=bad_score
        )
    assert report["hosted"] == 2 and report["errors"] == 0


# ---------------------------------------------------------------------------------------------
# Properties (hypothesis is a pinned dev dependency)
# ---------------------------------------------------------------------------------------------

OUTCOMES = st.sampled_from(["ok", "convert_error", "register_error", "score_error"])
TEXT = st.text(min_size=1, max_size=20).filter(lambda s: "/" not in s and "\x00" not in s)


@settings(derandomize=True, max_examples=150, deadline=None)
@given(
    outcomes=st.lists(OUTCOMES, max_size=15),
    limit=st.integers(min_value=0, max_value=20),
    variant=TEXT,
    attribution=st.text(max_size=30),
    caveat=st.one_of(st.none(), st.just(""), st.text(max_size=30)),
)
def test_property_report_accounts_for_every_item(outcomes, limit, variant, attribution, caveat):
    """Each of the first `limit` items lands in exactly one bucket; one bad item never changes
    another item's fate; by_variant sums to hosted; caveat in meta iff truthy."""
    paths = [f"{i}_{o}.glb" for i, o in enumerate(outcomes)]
    reg = Registrar(fail_for={Path(p).stem for p in paths if "register_error" in p})

    def to_glb(path):
        if "convert_error" in path:
            raise MeshConvertError("unconvertible")
        return path.encode()

    def score(db_, out):
        if "score_error" in reg.calls[out.id - 1]["title"]:
            raise RuntimeError("scorer down")

    with mock.patch.object(ingest, "register_output", reg):
        report = ga.ingest_agrigen(
            FakeDB(),
            iter(paths),  # any iterable, not only a list
            to_glb=to_glb,
            score_fn=score,
            variant=variant,
            attribution=attribution,
            limit=limit,
            caveat=caveat,
        )

    taken = outcomes[:limit]
    assert report["hosted"] + report["skipped"] + report["errors"] == len(taken)
    assert report["hosted"] == sum(o in ("ok", "score_error") for o in taken)
    assert report["skipped"] == taken.count("convert_error")
    assert report["errors"] == taken.count("register_error")
    assert sum(report["by_variant"].values()) == report["hosted"]
    assert set(report["by_variant"]) <= {variant}
    for call in reg.calls:
        assert call["generator_slug"] == "agrigen"
        assert call["meta"]["variant"] == variant
        assert ("caveat" in call["meta"]) == bool(caveat)
    assert [c["title"] for c in reg.calls] == [
        Path(p).stem for p, o in zip(paths[:limit], taken) if o != "convert_error"
    ]


@settings(derandomize=True, max_examples=60, deadline=None)
@given(variant=TEXT, attribution=st.text(max_size=30), stem=TEXT)
def test_property_provenance_fields(variant, attribution, stem):
    outs = []

    def reg(db, **kw):
        out = NS(id=1, source=kw.get("source"), license=None, attribution=None, external_url="x")
        outs.append((kw, out))
        return out, True

    with mock.patch.object(ingest, "register_output", reg):
        report = ga.ingest_agrigen(
            FakeDB(),
            [f"/d/{stem}.glb"],
            to_glb=lambda p: b"x",
            variant=variant,
            attribution=attribution,
        )
    assert report["hosted"] == 1
    ((kw, out),) = outs
    assert kw["title"] == Path(f"/d/{stem}.glb").stem
    assert out.source == "procedural:agrigen"
    assert out.license == ga.AGRIGEN_LICENSE
    assert out.attribution == f"{attribution} [{variant}]"
    assert out.external_url is None
