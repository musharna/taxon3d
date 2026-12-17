"""scripts/ingest_bakeoff.py `main()`: the whole ingest pass, run in-process on the suite's
temp DB with real GLBs built by trimesh. The live scorer is never reached: every test either
passes --no-rescore or replaces `recon_service.rescore_all` with a recorder.

Each test uses its own method slug, so the outputs it reads back are its own even though the
suite shares one SQLite file, and its own box extents, so content dedup never matches another
test's bytes.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import uuid
from pathlib import Path

import pytest
import trimesh
from sqlalchemy import select

from app import config, database, ingest, recon_service
from app.database import SessionLocal, init_db
from app.models import Generator, ModelOutput, ReconTask

_spec = importlib.util.spec_from_file_location(
    "ingest_bakeoff", Path(__file__).resolve().parent.parent / "scripts" / "ingest_bakeoff.py"
)
ingest_bakeoff = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ingest_bakeoff)

SPECIES = "zea_mays"  # one of seed.RECON_SPECIES, so the script resolves it to a Task
_sizes = itertools.count(1)


def setup_module(_module):
    init_db()


def _glb() -> bytes:
    """A valid GLB whose bytes no other call in this run produces."""
    n = next(_sizes)
    box = trimesh.creation.box(extents=(1.0 + n * 1e-3, 2.0, 3.0 + n * 7e-4))
    return box.export(file_type="glb")


def _method() -> str:
    return f"bkf{uuid.uuid4().hex[:10]}"


@pytest.fixture
def rescore(monkeypatch):
    """Record rescore_all calls instead of reaching the scoring service."""
    calls = []

    def fake(db):
        calls.append(db)
        return {"outputs": 0, "scored": 0, "errors": 0, "skipped": 0}

    monkeypatch.setattr(recon_service, "rescore_all", fake)
    return calls


def _run(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr("sys.argv", ["ingest_bakeoff.py", *argv])
    return ingest_bakeoff.main()


def _outputs(method: str) -> list[ModelOutput]:
    """The committed outputs under `method`, read on a fresh session (so only what main
    actually committed is visible)."""
    with SessionLocal() as db:
        gen = db.execute(select(Generator).where(Generator.slug == method)).scalars().first()
        if gen is None:
            return []
        outs = (
            db.execute(select(ModelOutput).where(ModelOutput.generator_id == gen.id))
            .scalars()
            .all()
        )
        for o in outs:
            db.expunge(o)
        return sorted(outs, key=lambda o: o.title)


def _photos(method: str) -> list[str | None]:
    return [json.loads(o.meta_json).get("photo") for o in _outputs(method)]


# --- the happy path (positive controls for every fix below) ---------------------------


def test_ingests_every_parseable_glb_and_rescores(tmp_path, monkeypatch, rescore, capsys):
    m = _method()
    (tmp_path / f"{SPECIES}__{m}.glb").write_bytes(_glb())
    (tmp_path / f"{SPECIES}__{m}__p2.glb").write_bytes(_glb())

    assert _run(monkeypatch, "--bakeoff-dir", str(tmp_path)) == 0

    outs = _outputs(m)
    assert [o.title for o in outs] == [f"{SPECIES} — {m}", f"{SPECIES} — {m} #p2"]
    metas = [json.loads(o.meta_json) for o in outs]
    assert [x["method"] for x in metas] == [m, m]
    assert [x["bakeoff"] for x in metas] == [tmp_path.name, tmp_path.name]
    assert [x.get("photo") for x in metas] == [None, "p2"]
    with SessionLocal() as db:
        task_id = db.execute(
            select(ReconTask.task_id).where(ReconTask.species_slug == SPECIES)
        ).scalar_one()
    assert {o.task_id for o in outs} == {task_id}
    assert len(rescore) == 1
    out = capsys.readouterr().out
    assert "ingested 2 GLB(s)" in out
    assert "rescore: {'outputs': 0" in out


def test_rerun_is_idempotent(tmp_path, monkeypatch, rescore, capsys):
    m = _method()
    (tmp_path / f"{SPECIES}__{m}__a.glb").write_bytes(_glb())

    assert _run(monkeypatch, "--bakeoff-dir", str(tmp_path), "--no-rescore") == 0
    first = [o.id for o in _outputs(m)]
    capsys.readouterr()
    assert _run(monkeypatch, "--bakeoff-dir", str(tmp_path), "--no-rescore") == 0

    assert [o.id for o in _outputs(m)] == first and len(first) == 1
    assert f"-> output #{first[0]} " in capsys.readouterr().out
    assert rescore == []  # --no-rescore


def test_unparseable_and_unknown_species_are_skipped(tmp_path, monkeypatch, rescore, capsys):
    m = _method()
    (tmp_path / "nosep.glb").write_bytes(_glb())
    (tmp_path / f"no_such_species__{m}.glb").write_bytes(_glb())
    (tmp_path / f"{SPECIES}__{m}.glb").write_bytes(_glb())
    (tmp_path / f"{SPECIES}__{m}.txt").write_bytes(b"not a glb, never globbed")

    assert _run(monkeypatch, "--bakeoff-dir", str(tmp_path), "--no-rescore") == 0

    assert len(_outputs(m)) == 1
    out = capsys.readouterr().out
    assert "SKIP nosep: expected <species>__<method>[__<photo>].glb" in out
    assert f"SKIP no_such_species__{m}: no seeded Task for species 'no_such_species'" in out
    assert "ingested 1 GLB(s)" in out


def test_scorer_url_flag_sets_the_config(tmp_path, monkeypatch, rescore):
    monkeypatch.setattr(config, "RECON_SCORER_URL", "http://unchanged.invalid")
    assert _run(monkeypatch, "--bakeoff-dir", str(tmp_path), "--scorer-url", "http://s:1") == 0
    assert config.RECON_SCORER_URL == "http://s:1"


def test_no_scorer_url_leaves_the_config(tmp_path, monkeypatch, rescore):
    monkeypatch.delenv("BIO3D_RECON_SCORER_URL", raising=False)
    monkeypatch.setattr(config, "RECON_SCORER_URL", "http://unchanged.invalid")
    assert _run(monkeypatch, "--bakeoff-dir", str(tmp_path)) == 0
    assert config.RECON_SCORER_URL == "http://unchanged.invalid"


# --- one bad file is that file's failure, not the batch's --------------------------------


def test_one_corrupt_glb_does_not_lose_the_rest_of_the_batch(
    tmp_path, monkeypatch, rescore, capsys
):
    m = _method()
    (tmp_path / f"{SPECIES}__{m}__a.glb").write_bytes(_glb())
    (tmp_path / f"{SPECIES}__{m}__b.glb").write_bytes(b"glTF but not really")
    (tmp_path / f"{SPECIES}__{m}__c.glb").write_bytes(_glb())

    assert _run(monkeypatch, "--bakeoff-dir", str(tmp_path)) == 1

    assert _photos(m) == ["a", "c"]
    out = capsys.readouterr().out
    assert f"FAIL {SPECIES}__{m}__b: " in out
    assert "ingested 2 GLB(s), 1 failed" in out
    assert len(rescore) == 1  # the two good recons are still scored


def test_a_corrupt_glb_under_a_new_method_leaves_no_generator(tmp_path, monkeypatch, rescore):
    m = _method()
    (tmp_path / f"{SPECIES}__{m}.glb").write_bytes(b"\x00" * 64)

    assert _run(monkeypatch, "--bakeoff-dir", str(tmp_path), "--no-rescore") == 1

    with SessionLocal() as db:
        assert db.execute(select(Generator).where(Generator.slug == m)).first() is None


def test_an_unreadable_entry_is_that_entry_s_failure(tmp_path, monkeypatch, rescore, capsys):
    m = _method()
    (tmp_path / f"{SPECIES}__{m}__a.glb").mkdir()  # a directory the *.glb glob also matches
    (tmp_path / f"{SPECIES}__{m}__b.glb").write_bytes(_glb())

    assert _run(monkeypatch, "--bakeoff-dir", str(tmp_path), "--no-rescore") == 1

    assert _photos(m) == ["b"]
    assert f"FAIL {SPECIES}__{m}__a: " in capsys.readouterr().out


def test_a_systemic_error_propagates_and_closes_the_session(tmp_path, monkeypatch, rescore):
    sessions = []
    real = database.SessionLocal

    def tracking():
        s = real()
        sessions.append(s)
        closed = []
        orig_close = s.close

        def close():
            closed.append(True)
            orig_close()

        s.close = close
        s.closed = closed
        return s

    def boom(*a, **k):
        raise RuntimeError("database went away")

    monkeypatch.setattr(database, "SessionLocal", tracking)
    monkeypatch.setattr(ingest, "register_output", boom)
    (tmp_path / f"{SPECIES}__{_method()}.glb").write_bytes(_glb())

    with pytest.raises(RuntimeError, match="database went away"):
        _run(monkeypatch, "--bakeoff-dir", str(tmp_path))

    assert len(sessions) == 1 and sessions[0].closed == [True]
    assert rescore == []


# --- the directory argument ------------------------------------------------------------


def test_glob_metacharacters_in_the_dir_are_literal(tmp_path, monkeypatch, rescore):
    m = _method()
    bracketed = tmp_path / "bake[1]"
    lookalike = tmp_path / "bake1"  # what the unescaped pattern bake[1]/*.glb matches
    bracketed.mkdir()
    lookalike.mkdir()
    (bracketed / f"{SPECIES}__{m}__mine.glb").write_bytes(_glb())
    (lookalike / f"{SPECIES}__{m}__other.glb").write_bytes(_glb())

    assert _run(monkeypatch, "--bakeoff-dir", str(bracketed), "--no-rescore") == 0

    assert _photos(m) == ["mine"]


def test_a_missing_dir_is_a_usage_error(tmp_path, monkeypatch, rescore, capsys):
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, "--bakeoff-dir", str(tmp_path / "typo"))
    assert exc.value.code == 2
    assert "not a directory" in capsys.readouterr().err
    assert rescore == []  # a typo must not kick off a full rescore


def test_a_file_as_dir_is_a_usage_error(tmp_path, monkeypatch, rescore):
    f = tmp_path / "file.glb"
    f.write_bytes(_glb())
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, "--bakeoff-dir", str(f))
    assert exc.value.code == 2


@pytest.mark.parametrize("spelling", [".", "./", "sub/..", "{dir}/.", "{dir}//"])
def test_bakeoff_meta_names_the_directory_however_it_is_spelled(
    spelling, tmp_path, monkeypatch, rescore
):
    m = _method()
    d = tmp_path / "bakeoff_p9"
    (d / "sub").mkdir(parents=True)
    (d / f"{SPECIES}__{m}.glb").write_bytes(_glb())
    monkeypatch.chdir(d if not spelling.startswith("{dir}") else tmp_path)

    arg = spelling.replace("{dir}", "bakeoff_p9")
    assert _run(monkeypatch, "--bakeoff-dir", arg, "--no-rescore") == 0

    assert [json.loads(o.meta_json)["bakeoff"] for o in _outputs(m)] == ["bakeoff_p9"]


def test_run_as_a_script_exits_with_main_s_code(tmp_path, monkeypatch, rescore):
    import runpy

    script = Path(__file__).resolve().parent.parent / "scripts" / "ingest_bakeoff.py"
    m = _method()
    (tmp_path / f"{SPECIES}__{m}.glb").write_bytes(b"not a mesh")
    monkeypatch.setattr("sys.argv", [str(script), "--bakeoff-dir", str(tmp_path), "--no-rescore"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(script), run_name="__main__")
    assert exc.value.code == 1
    (tmp_path / f"{SPECIES}__{m}.glb").write_bytes(_glb())
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(script), run_name="__main__")
    assert exc.value.code == 0
    assert len(_outputs(m)) == 1
