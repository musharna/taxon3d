# tests/test_backfill_licenses.py
import json
import sys
import types
import uuid

import pytest

import scripts.backfill_licenses as backfill_mod
from scripts.backfill_licenses import CC0, backfill_licenses, main
from app.database import SessionLocal, init_db
from app.models import Generator, ModelOutput, Task
from tests.factories import a_category_id


def setup_module(_m):
    init_db()


def _out(db, source, license_=None, meta=None):
    g = Generator(slug=f"g-{uuid.uuid4().hex}", name="g", kind="model", paradigm="p")
    db.add(g)
    db.flush()
    t = Task(title=f"t-{uuid.uuid4().hex[:8]}", prompt="p", category_id=a_category_id(db))
    db.add(t)
    db.flush()
    o = ModelOutput(
        task_id=t.id,
        generator_id=g.id,
        asset_path="x.glb",
        asset_format="glb",
        source=source,
        license=license_,
        meta_json=json.dumps(meta or {}),
    )
    db.add(o)
    db.flush()
    return o


def test_own_llm_procedural_get_cc0():
    with SessionLocal() as db:
        own = _out(db, "bio3d-arena")
        comm = _out(db, "commissioned")
        agent = _out(db, "agentic:openai/gpt-5.1")
        proc = _out(db, "procedural:lpy", license_="L-Py (CeCILL-C)")
        backfill_licenses(db, objaverse_license_for=lambda uid: None)
        for o in (own, comm, agent, proc):
            assert o.license == CC0
        db.rollback()


def test_crops3d_left_nonredistributable():
    """crops3d must NOT be force-relabelled to CC0: no source supports CC0 (Figshare dataset
    reads CC-BY-4.0, the Sci Data article boilerplate reads CC-BY-NC-ND). It falls through to
    normalize-only, keeping a non-allowlisted license so the export gate excludes it until the
    NC-ND/CC-BY ambiguity is resolved by counsel."""
    with SessionLocal() as db:
        c = _out(db, "crops3d", license_="CC-BY-NC-ND 4.0")
        backfill_licenses(db, objaverse_license_for=lambda uid: None)
        assert c.license != CC0
        assert c.license == "CC-BY-NC-ND-4.0"  # normalized only, stays gate-excluded
        db.rollback()


def test_objaverse_per_uid_and_nc_left_nonredistributable():
    with SessionLocal() as db:
        keep = _out(db, "objaverse", license_="by", meta={"objaverse_uid": "AAA"})
        drop = _out(db, "objaverse", license_="by", meta={"objaverse_uid": "BBB"})
        lookup = {"AAA": "by", "BBB": "by-nc"}
        backfill_licenses(db, objaverse_license_for=lambda uid: lookup.get(uid))
        assert keep.license == "CC-BY-4.0"
        assert (
            drop.license == "CC-BY-NC-4.0"
        )  # normalized but stays non-allowlisted -> gate excludes
        db.rollback()


def test_hard_excludes_untouched():
    with SessionLocal() as db:
        xf = _out(db, "found:xfrog", license_="XfrogPlants commercial (purchased)")
        dm = _out(db, "procedural:demeter", license_="Demeter (NC research)")
        before = (xf.license, dm.license)
        backfill_licenses(db, objaverse_license_for=lambda uid: None)
        assert (xf.license, dm.license) == before  # never relabelled
        db.rollback()


def test_idempotent():
    with SessionLocal() as db:
        o = _out(db, "bio3d-arena")
        backfill_licenses(db, objaverse_license_for=lambda uid: None)
        first = o.license
        backfill_licenses(db, objaverse_license_for=lambda uid: None)
        assert o.license == first
        db.rollback()


def test_main_refuses_unsafe_db(monkeypatch):
    """main()'s DB-safety guard must refuse a real-looking (non-copy) DB target."""
    monkeypatch.setattr(
        backfill_mod.config, "DATABASE_URL", "sqlite:////srv/bio3d/data/arena-prod.db"
    )
    monkeypatch.setattr(sys, "argv", ["backfill_licenses.py"])
    with pytest.raises(SystemExit):
        main()


def test_a_second_run_changes_nothing():
    """The module promises idempotence. A short code with a note ("by (Sketchfab, a-user)") was
    normalized to "BY" on the first run and to CC-BY-4.0 on the second, so the export gate's
    answer for the row depended on how many times this had been run."""
    with SessionLocal() as db:
        noted = _out(db, "sketchfab", license_="by (Sketchfab, a-user)")
        spaced = _out(db, "sketchfab", license_="CC BY 4.0")  # positive control
        backfill_licenses(db, objaverse_license_for=lambda uid: None)
        assert (noted.license, spaced.license) == ("CC-BY-4.0", "CC-BY-4.0")
        backfill_licenses(db, objaverse_license_for=lambda uid: None)
        assert (noted.license, spaced.license) == ("CC-BY-4.0", "CC-BY-4.0")
        db.rollback()


@pytest.mark.parametrize(
    "meta_json",
    ["{not json", "[]", "null", '"AAA"', '{"objaverse_uid": ["AAA"]}', '{"objaverse_uid": 7}'],
)
def test_one_unreadable_objaverse_meta_does_not_abort_the_pass(meta_json, caplog):
    """`meta_json` is a free-form bag. One objaverse row whose bag did not parse, did not parse
    to an object, or held a uid that is not a string raised JSONDecodeError, AttributeError or (in
    the real lookup) TypeError out of the pass over every output, so no row was relabelled. That
    row is now logged at ERROR naming it and counted, its license left as it was, like a uid the
    lookup cannot resolve, and every other row is still relabelled."""
    with SessionLocal() as db:
        bad = _out(db, "objaverse", license_="by")
        bad.meta_json = meta_json
        good = _out(db, "objaverse", license_="by", meta={"objaverse_uid": "GOOD"})
        own = _out(db, "commissioned")
        db.flush()
        lookup = {"GOOD": "by-nc"}
        with caplog.at_level("ERROR"):
            disp = backfill_licenses(db, objaverse_license_for=lambda uid: lookup.get(uid))
        assert bad.license == "by"  # untouched
        assert good.license == "CC-BY-NC-4.0"
        assert own.license == CC0
        assert disp["objaverse_unreadable_meta"] >= 1
        assert f"output {bad.id}" in caplog.text
        db.rollback()


def test_a_readable_objaverse_meta_is_not_reported_unreadable(caplog):
    """Positive control for the test above: a valid bag, a bag with no uid and an empty bag are
    read as before (resolved, unresolved, unresolved) and nothing is logged about them."""
    with SessionLocal() as db:
        ok = _out(db, "objaverse", license_="by", meta={"objaverse_uid": "AAA"})
        no_uid = _out(db, "objaverse", license_="by", meta={"other": 1})
        empty = _out(db, "objaverse", license_="by")
        empty.meta_json = ""
        db.flush()
        seen: list = []

        def lookup(uid):
            seen.append(uid)
            return {"AAA": "by-sa"}.get(uid)

        with caplog.at_level("ERROR"):
            backfill_licenses(db, objaverse_license_for=lookup)
        assert ok.license == "CC-BY-SA-4.0"
        assert (no_uid.license, empty.license) == ("by", "by")
        assert "AAA" in seen and None not in seen
        for o in (ok, no_uid, empty):
            assert f"output {o.id}:" not in caplog.text
        db.rollback()


def _fake_objaverse(monkeypatch, anns):
    calls = []

    def load_annotations(uids):
        calls.append(sorted(uids))
        return {u: anns[u] for u in uids if u in anns}

    monkeypatch.setitem(
        sys.modules, "objaverse", types.SimpleNamespace(load_annotations=load_annotations)
    )
    return calls


@pytest.fixture
def copy_db(tmp_path, monkeypatch):
    """A private SQLite copy for main(), disposed after the test."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.database import Base

    url = f"sqlite:///{tmp_path}/bio3d_test_backfill.db"
    engine = create_engine(url, future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, future=True)
    monkeypatch.setattr(backfill_mod.config, "DATABASE_URL", url)
    monkeypatch.setattr(backfill_mod, "SessionLocal", Session)
    yield Session
    engine.dispose()


def test_main_collects_uids_past_an_unreadable_meta(copy_db, monkeypatch, capsys):
    """main() read every objaverse row's bag again to collect uids before the pass, with the same
    unguarded `json.loads(...).get`, so one unreadable bag ended the run with a traceback (and a
    list uid with `unhashable type`). It now skips that row there; the pass reports it."""
    with copy_db() as db:
        _out(db, "objaverse", license_="by", meta={"objaverse_uid": "GOOD"})
        for m in ("{not json", '{"objaverse_uid": ["X"]}'):
            _out(db, "objaverse", license_="by").meta_json = m
        db.commit()
    calls = []

    def load_annotations(uids):
        calls.append(sorted(uids))
        return {"GOOD": {"license": "by-nc"}}

    monkeypatch.setitem(
        sys.modules, "objaverse", types.SimpleNamespace(load_annotations=load_annotations)
    )
    monkeypatch.setattr(sys, "argv", ["backfill_licenses.py"])
    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "committed": False,
        "disposition": {"objaverse:CC-BY-NC-4.0": 1, "objaverse_unreadable_meta": 2},
    }
    assert calls == [["GOOD"]]


def test_a_broken_objaverse_install_is_not_reported_as_missing(monkeypatch):
    """`_objaverse_lookup` caught every Exception from `import objaverse` and exited with
    "objaverse package not installed", so an installed package that failed to import (one of its
    own dependencies missing, a syntax error after an upgrade) sent the operator to reinstall
    something that is installed, with the real error dropped. Only objaverse itself being absent
    gets that message now; any other failure propagates as itself."""
    import builtins

    real_import = builtins.__import__

    def broken(name, *a, **kw):
        if name == "objaverse":
            raise ModuleNotFoundError("No module named 'pandas'", name="pandas")
        return real_import(name, *a, **kw)

    monkeypatch.delitem(sys.modules, "objaverse", raising=False)
    monkeypatch.setattr(builtins, "__import__", broken)
    with pytest.raises(ModuleNotFoundError, match="pandas"):
        backfill_mod._objaverse_lookup({"AAA"})


def test_a_missing_objaverse_package_exits_with_the_install_hint(monkeypatch):
    """Positive control: objaverse itself absent still exits with the install hint."""
    monkeypatch.setitem(sys.modules, "objaverse", None)  # import raises ModuleNotFoundError
    with pytest.raises(SystemExit, match="pip install objaverse"):
        backfill_mod._objaverse_lookup({"AAA"})
