"""Correctness review of scripts/generate_infinigen.py.

Infinigen itself, its conda env and the scorer microservice are never touched:
`subprocess.run` is replaced by a fake that writes OBJ files where the real
generator would, and scoring is either disabled (`--no-score`) or injected.
The DB is the suite's throwaway SQLite file (conftest.py).
"""

import json
import subprocess
from pathlib import Path

import pytest
import trimesh
from sqlalchemy import select

from app.database import SessionLocal, init_db
from app.mesh_convert import MeshConvertError
from app.models import Category, ModelOutput, Task
from scripts import generate_infinigen as gi
from scripts.generate_infinigen import TOMATO_TITLE, ingest_infinigen


def setup_module(_m):
    init_db()


@pytest.fixture(autouse=True)
def _mkdtemp_under_tmp_path(tmp_path, monkeypatch):
    """main()'s mkdtemp lands under pytest's tmp_path, so the dirs a failure path keeps
    for inspection never accumulate in the system temp dir."""
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def _ensure_tomato_task(db):
    if db.execute(select(Task).where(Task.title == TOMATO_TITLE)).scalars().first():
        return
    cat = db.query(Category).filter_by(slug="plants").first()
    if cat is None:
        cat = Category(slug="plants", name="Plants")
        db.add(cat)
        db.flush()
    db.add(Task(category_id=cat.id, title=TOMATO_TITLE, prompt="p"))
    db.commit()


def _box_obj(path: Path, size: float) -> str:
    """A real OBJ with faces; `size` makes each file's GLB bytes distinct (no dedup)."""
    trimesh.creation.box(extents=(size, size, size)).export(str(path))
    return str(path)


def _glb(path):
    return trimesh.load(path, force="mesh").export(file_type="glb")


def _outputs_for(db, factory):
    return (
        db.execute(select(ModelOutput).where(ModelOutput.attribution.contains(f"({factory})")))
        .scalars()
        .all()
    )


# --------------------------------------------------------------------------------------
# ingest_infinigen: one bad item in the batch
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [None, 7, b"bytes.obj"], ids=["none", "int", "bytes"])
def test_an_unpathable_item_is_an_error_for_that_item_not_the_batch(tmp_path, bad):
    """`Path(path).stem` ran outside the per-item try, so one entry that is not a path
    raised TypeError out of ingest_infinigen and the good assets after it were never
    ingested. The module's own contract: one bad asset never aborts the batch."""
    db = SessionLocal()
    try:
        _ensure_tomato_task(db)
        factory = f"BadItem{type(bad).__name__}"
        good = _box_obj(tmp_path / "good_0.obj", 1.0 + len(factory) / 100)
        report = ingest_infinigen(db, [bad, good], to_glb=_glb, factory=factory)
        assert report == {"hosted": 1, "skipped": 0, "errors": 1, "by_factory": {factory: 1}}
        assert len(_outputs_for(db, factory)) == 1
    finally:
        db.close()


def test_negative_limit_is_refused_not_read_as_all_but_last(tmp_path):
    """`list(obj_paths)[:limit]` with limit=-1 silently dropped the LAST asset (and -2 the
    last two): a negative count is not a cap, so it is refused before any work."""
    calls = []

    def to_glb(path):
        calls.append(path)
        raise AssertionError("no asset may be converted when the call is refused")

    db = SessionLocal()
    try:
        _ensure_tomato_task(db)
        with pytest.raises(ValueError, match="limit"):
            ingest_infinigen(db, ["a.obj", "b.obj"], to_glb=to_glb, limit=-1)
        assert calls == []
    finally:
        db.close()


@pytest.mark.parametrize("limit, expected", [(0, 0), (1, 1), (2, 2), (3, 3), (99, 3), (None, 3)])
def test_limit_positive_control_caps_from_the_front(tmp_path, limit, expected):
    """Positive control for the refusal above: 0, a positive cap and None still work and
    take the first `limit` paths in order."""
    db = SessionLocal()
    try:
        _ensure_tomato_task(db)
        factory = f"LimitCtl{limit}"
        paths = [_box_obj(tmp_path / f"p{i}.obj", 2.0 + i + (limit or 50) / 10) for i in range(3)]
        seen = []

        def to_glb(path):
            seen.append(path)
            return _glb(path)

        report = ingest_infinigen(db, paths, to_glb=to_glb, factory=factory, limit=limit)
        assert seen == paths[:expected]
        assert report["hosted"] == expected
    finally:
        db.close()


# --------------------------------------------------------------------------------------
# main(): generation is faked; the rest runs for real
# --------------------------------------------------------------------------------------


class _FakeInfinigen:
    """Stands in for `subprocess.run` of the infinigen env: writes `n` OBJs (one folder per
    asset, as the real exporter does) into --output_folder, or raises `exc`."""

    def __init__(self, n_objs=None, exc=None):
        self.n_objs = n_objs
        self.exc = exc
        self.cmd = None
        self.kwargs = None

    def __call__(self, cmd, **kwargs):
        self.cmd = cmd
        self.kwargs = kwargs
        if self.exc is not None:
            raise self.exc
        out = Path(self.out_dir)
        n = self.n_objs if self.n_objs is not None else int(cmd[cmd.index("-n") + 1])
        for i in range(n):
            d = out / f"asset_{i:03d}"
            d.mkdir(parents=True)
            _box_obj(d / f"plant_{i:03d}.obj", 3.0 + i / 7 + len(cmd[cmd.index("-f") + 1]))
        return subprocess.CompletedProcess(cmd, 0)

    @property
    def out_dir(self):
        return self.cmd[self.cmd.index("--output_folder") + 1]


def _run_main(monkeypatch, fake, *argv):
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr("sys.argv", ["generate_infinigen.py", *argv])
    return gi.main()


def test_main_ingests_every_generated_asset_not_the_first_ten(monkeypatch):
    """main() asked infinigen for `-n` assets and then called ingest_infinigen without a
    limit, so its default of 10 silently dropped every asset past the tenth: `-n 12`
    spent the generation on 12 and hosted 10, and the printed report never said so."""
    db = SessionLocal()
    try:
        _ensure_tomato_task(db)
    finally:
        db.close()
    fake = _FakeInfinigen()
    rc = _run_main(monkeypatch, fake, "--factory", "TwelvePlant", "-n", "12", "--no-score")
    assert rc == 0
    db = SessionLocal()
    try:
        assert len(_outputs_for(db, "TwelvePlant")) == 12
    finally:
        db.close()


def test_main_positive_control_command_and_provenance(monkeypatch, capsys):
    """Positive control for the main() path: the documented infinigen command line, the
    timeout, and a hosted procedural row per OBJ with the factory in its provenance."""
    db = SessionLocal()
    try:
        _ensure_tomato_task(db)
    finally:
        db.close()
    fake = _FakeInfinigen()
    rc = _run_main(
        monkeypatch,
        fake,
        "--factory",
        "CtlPlant",
        "-n",
        "2",
        "--env-python",
        "/env/py",
        "--no-score",
    )
    assert rc == 0
    assert fake.cmd == [
        "/env/py",
        "-m",
        "infinigen_examples.generate_individual_assets",
        "--output_folder",
        fake.out_dir,
        "-f",
        "CtlPlant",
        "-n",
        "2",
        "--render",
        "none",
        "--export",
        "obj",
    ]
    assert fake.kwargs == {"check": True, "timeout": 1800}
    db = SessionLocal()
    try:
        outs = _outputs_for(db, "CtlPlant")
        assert sorted(o.title for o in outs) == ["plant_000", "plant_001"]
        for o in outs:
            assert o.source == "infinigen"
            assert json.loads(o.meta_json)["factory"] == "CtlPlant"
    finally:
        db.close()
    assert "'hosted': 2" in capsys.readouterr().out


def test_main_removes_its_generation_dir_after_ingest(monkeypatch):
    """main() made the infinigen output dir with mkdtemp and never removed it, so every run
    left its OBJs (SnakePlant is ~1.3M faces each) in the temp dir for good. The GLBs are
    in asset storage once ingested; the raw OBJs are not needed after the run."""
    db = SessionLocal()
    try:
        _ensure_tomato_task(db)
    finally:
        db.close()
    fake = _FakeInfinigen()
    rc = _run_main(monkeypatch, fake, "--factory", "TmpPlant", "-n", "1", "--no-score")
    assert rc == 0
    assert not Path(fake.out_dir).exists()
    db = SessionLocal()
    try:
        assert len(_outputs_for(db, "TmpPlant")) == 1  # it was ingested before removal
    finally:
        db.close()


def test_main_keeps_and_names_its_generation_dir_when_ingest_raises(monkeypatch, capsys):
    """Like a failed generation, a failed ingest (here: no subject task) keeps the OBJs
    and says where they are, so a long generation is not thrown away; the raise still
    propagates and the DB session is still closed."""
    fake = _FakeInfinigen()
    closed = []

    class _DB:
        def close(self):
            closed.append(True)

    def no_task(*_a, **_k):
        raise RuntimeError("subject task not found")

    monkeypatch.setattr(gi, "ingest_infinigen", no_task)
    monkeypatch.setattr("app.database.SessionLocal", _DB)
    with pytest.raises(RuntimeError, match="subject task"):
        _run_main(monkeypatch, fake, "-n", "1", "--no-score")
    assert Path(fake.out_dir, "asset_000", "plant_000.obj").is_file()
    assert f"generated OBJs are kept in {fake.out_dir}" in capsys.readouterr().out
    assert closed == [True]


@pytest.mark.parametrize(
    "exc",
    [
        PermissionError(13, "Permission denied"),
        IsADirectoryError(21, "Is a directory"),
        OSError(8, "Exec format error"),
    ],
    ids=["permission", "isdir", "exec-format"],
)
def test_main_unrunnable_env_python_is_a_clean_failure(monkeypatch, capsys, exc):
    """Only FileNotFoundError was caught around the infinigen call, so an --env-python that
    exists but cannot be executed (no x bit, a directory, a non-binary) crashed main() with
    a traceback instead of the 'is the infinigen env installed?' message and exit 1."""
    fake = _FakeInfinigen(exc=exc)
    assert _run_main(monkeypatch, fake, "--env-python", "/not/runnable") == 1
    assert "infinigen generation failed" in capsys.readouterr().out


@pytest.mark.parametrize(
    "exc",
    [
        subprocess.CalledProcessError(2, ["py"]),
        subprocess.TimeoutExpired(["py"], 1800),
        FileNotFoundError(2, "No such file"),
    ],
    ids=["nonzero-exit", "timeout", "missing"],
)
def test_main_generation_failure_returns_1_and_says_where_output_is(monkeypatch, capsys, exc):
    """Positive control for the failure path that already worked: exit 1, the hint, and
    (now that a successful run cleans up) the dir kept for inspection is named."""
    fake = _FakeInfinigen(exc=exc)
    assert _run_main(monkeypatch, fake, "-n", "1") == 1
    failed = [ln for ln in capsys.readouterr().out.splitlines() if "generation failed" in ln]
    assert len(failed) == 1
    assert f"kept in {fake.out_dir}" in failed[0]
    assert Path(fake.out_dir).is_dir()


def test_main_no_obj_produced_returns_1_and_keeps_dir(monkeypatch, capsys):
    """An empty export (e.g. Flowerplant's instanced geometry) exits 1 and names the dir it
    looked in; that dir is kept so the user can look too."""
    fake = _FakeInfinigen(n_objs=0)
    assert _run_main(monkeypatch, fake, "-n", "1") == 1
    assert f"no .obj produced under {fake.out_dir}" in capsys.readouterr().out
    assert Path(fake.out_dir).is_dir()


def test_main_env_python_defaults(monkeypatch):
    """--env-python falls back to INFINIGEN_PYTHON, then to a bare `python`."""
    monkeypatch.setenv("INFINIGEN_PYTHON", "/from/env/python")
    fake = _FakeInfinigen(exc=FileNotFoundError(2, "x"))
    _run_main(monkeypatch, fake)
    assert fake.cmd[0] == "/from/env/python"
    monkeypatch.delenv("INFINIGEN_PYTHON")
    fake = _FakeInfinigen(exc=FileNotFoundError(2, "x"))
    _run_main(monkeypatch, fake)
    assert fake.cmd[0] == "python"


@pytest.mark.parametrize("argv, expected", [([], 150_000), (["--max-faces", "0"], None)])
def test_main_max_faces_reaches_to_glb(monkeypatch, argv, expected):
    """--max-faces is passed to mesh_convert.to_glb; 0 means no decimation cap (None)."""
    seen = []

    def fake_to_glb(path, *, max_faces):
        seen.append(max_faces)
        raise MeshConvertError("stop here")

    monkeypatch.setattr("app.mesh_convert.to_glb", fake_to_glb)
    db = SessionLocal()
    try:
        _ensure_tomato_task(db)
    finally:
        db.close()
    fake = _FakeInfinigen()
    assert _run_main(monkeypatch, fake, "-n", "1", "--no-score", *argv) == 0
    assert seen == [expected]


def test_main_scores_with_recon_service_unless_no_score(monkeypatch):
    """Without --no-score each hosted asset goes to recon_service.score_and_store."""
    scored = []
    monkeypatch.setattr(
        "app.recon_service.score_and_store", lambda db, out: scored.append(out.title)
    )
    db = SessionLocal()
    try:
        _ensure_tomato_task(db)
    finally:
        db.close()
    fake = _FakeInfinigen()
    assert _run_main(monkeypatch, fake, "--factory", "ScoredPlant", "-n", "2") == 0
    assert scored == ["plant_000", "plant_001"]


def test_main_cleanup_failure_is_reported_not_raised(monkeypatch, capsys):
    """A dir that cannot be removed is named in the output; it never replaces the run's
    own result (exit 0 here) with an OSError from the cleanup."""
    import shutil

    def stuck(path):
        raise PermissionError(13, "busy", path)

    monkeypatch.setattr(shutil, "rmtree", stuck)
    db = SessionLocal()
    try:
        _ensure_tomato_task(db)
    finally:
        db.close()
    fake = _FakeInfinigen()
    assert _run_main(monkeypatch, fake, "--factory", "StuckPlant", "-n", "1", "--no-score") == 0
    assert f"could not remove {fake.out_dir}" in capsys.readouterr().out


# --------------------------------------------------------------------------------------
# Property-based: the report is an exact account of the batch
# --------------------------------------------------------------------------------------

from unittest import mock  # noqa: E402

from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402


class _FakeOut:
    def __init__(self, n):
        self.id = n


class _FakeDB:
    """Just enough Session for ingest_infinigen: the task lookup, commit, rollback."""

    def __init__(self, *, has_task=True, fail_rollback=False):
        self.has_task = has_task
        self.fail_rollback = fail_rollback
        self.commits = 0
        self.rollbacks = 0

    def execute(self, _stmt):
        task = Task(id=1, title=TOMATO_TITLE) if self.has_task else None
        return mock.Mock(scalars=lambda: mock.Mock(first=lambda: task))

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1
        if self.fail_rollback:
            raise RuntimeError("connection gone")


# One item: what it is, and how each stage treats it.
_ITEM = st.fixed_dictionaries(
    {
        "kind": st.sampled_from(["path", "path", "path", "none", "int"]),
        "name": st.text(
            alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="/\0"),
            min_size=1,
            max_size=12,
        ),
        "convert": st.sampled_from(["ok", "ok", "mesh_error", "crash"]),
        "register": st.sampled_from(["ok", "ok", "crash"]),
        "score": st.sampled_from(["ok", "crash"]),
    }
)


def _materialise(item):
    if item["kind"] == "none":
        return None
    if item["kind"] == "int":
        return 7
    return f"/gen/{item['name']}.obj"


@settings(
    max_examples=150,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    items=st.lists(_ITEM, max_size=14),
    limit=st.one_of(st.none(), st.integers(min_value=0, max_value=16)),
    with_score=st.booleans(),
    fail_rollback=st.booleans(),
    factory=st.text(min_size=1, max_size=10),
)
def test_report_accounts_for_exactly_the_first_limit_items(
    items, limit, with_score, fail_rollback, factory
):
    paths = [_materialise(i) for i in items]
    by_path = {}
    for p, i in zip(paths, items):
        by_path.setdefault(p, i)  # duplicates behave as their first occurrence
    converted, registered, scored = [], [], []

    def to_glb(path):
        converted.append(path)
        mode = by_path[path]["convert"]
        if mode == "mesh_error":
            raise MeshConvertError("no faces")
        if mode == "crash":
            raise OSError("unreadable")
        return b"glb:" + str(path).encode()

    def register_output(db, **kw):
        registered.append(kw)
        path = next(
            p
            for p in by_path
            if p is not None and isinstance(p, str) and kw["data"] == b"glb:" + p.encode()
        )
        if by_path[path]["register"] == "crash":
            raise ValueError("ingest refused")
        return _FakeOut(len(registered)), True

    def score_fn(db, out):
        scored.append(out.id)
        path = registered[out.id - 1]["data"][4:].decode()
        if by_path[path]["score"] == "crash":
            raise RuntimeError("scorer down")

    db = _FakeDB(fail_rollback=fail_rollback)
    with mock.patch.object(gi.ingest, "register_output", register_output):
        report = ingest_infinigen(
            db,
            iter(paths),  # any iterable, consumed once
            to_glb=to_glb,
            score_fn=score_fn if with_score else None,
            factory=factory,
            limit=limit,
        )

    window = items if limit is None else items[:limit]
    expect = {"hosted": 0, "skipped": 0, "errors": 0}
    expect_scored = expect_score_fail = 0
    for it in window:
        p = _materialise(it)
        first = by_path[p]
        if it["kind"] != "path":
            expect["errors"] += 1
        elif first["convert"] == "mesh_error":
            expect["skipped"] += 1
        elif first["convert"] == "crash" or first["register"] == "crash":
            expect["errors"] += 1
        else:
            expect["hosted"] += 1
            if with_score:
                expect_scored += 1
                expect_score_fail += first["score"] == "crash"

    # Exact account: every item in the window lands in exactly one bucket, none outside it.
    assert {k: report[k] for k in expect} == expect
    assert report["hosted"] + report["skipped"] + report["errors"] == len(window)
    # by_factory is the hosted count under the one factory label, and nothing else.
    assert report["by_factory"] == ({factory: expect["hosted"]} if expect["hosted"] else {})
    # Only path items inside the window are converted, in order.
    assert converted == [_materialise(i) for i in window if i["kind"] == "path"]
    # A scoring failure is never an error and never un-hosts: one commit per hosted
    # object, one more per successful score; one rollback per error or failed score.
    assert len(scored) == expect_scored
    assert db.commits == expect["hosted"] + (expect_scored - expect_score_fail)
    assert db.rollbacks == expect["errors"] + expect_score_fail
    # Provenance passed to register_output is the fixed Infinigen identity + the label.
    for kw in registered:
        assert kw["generator_slug"] == "infinigen" and kw["ext"] == "glb"
        assert kw["meta"]["factory"] == factory


@given(limit=st.integers(max_value=-1))
@settings(max_examples=25, deadline=None, derandomize=True)
def test_any_negative_limit_is_refused_before_the_task_lookup(limit):
    db = _FakeDB(has_task=False)  # would raise RuntimeError if the lookup ran first
    with pytest.raises(ValueError, match="limit"):
        ingest_infinigen(db, ["a.obj"], to_glb=lambda p: b"", limit=limit)
    assert db.commits == db.rollbacks == 0


def test_missing_subject_task_raises_before_any_conversion():
    """Positive control for the order above: a non-negative limit reaches the lookup, and a
    missing task is a RuntimeError naming the title before any asset is touched."""
    db = _FakeDB(has_task=False)
    with pytest.raises(RuntimeError, match="subject task not found: 'Nope'"):
        ingest_infinigen(
            db, ["a.obj"], to_glb=lambda p: pytest.fail("converted"), task_title="Nope"
        )


@pytest.mark.parametrize("caveat, has_key", [(None, False), ("", False), ("sim", True)])
def test_caveat_is_in_meta_only_when_given(caveat, has_key):
    captured = {}

    def register_output(db, **kw):
        captured.update(kw)
        return _FakeOut(1), True

    with mock.patch.object(gi.ingest, "register_output", register_output):
        report = ingest_infinigen(
            _FakeDB(), ["/g/a.obj"], to_glb=lambda p: b"x", caveat=caveat, factory="F"
        )
    assert report["hosted"] == 1
    assert captured["title"] == "a"
    assert ("caveat" in captured["meta"]) is has_key
    if has_key:
        assert captured["meta"]["caveat"] == caveat
