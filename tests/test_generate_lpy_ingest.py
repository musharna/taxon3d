"""`scripts/generate_lpy.ingest_lpy` against a recording session and a stand-in `register_output`.

The real ingest round trip (storage, structural verdict, a real GLB) is covered by
tests/test_generate_lpy.py; here every collaborator is scripted, so each test can say exactly
which paths were converted, which outputs were registered with what, how many commits and
rollbacks the session saw, and what the report counts. Hypothesis then drives arbitrary mixtures
of per-path outcomes through the same harness to check the report's invariants: every path
taken is counted exactly once, `by_variant` sums to `hosted`, a scoring failure never un-hosts an
object, and no single bad path stops the batch. Derandomized and bounded, no example database.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import ingest
from app.mesh_convert import MeshConvertError
from scripts import generate_lpy
from scripts.generate_lpy import LPY_LICENSE, LPY_URL, TOMATO_TITLE, ingest_lpy

PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


class _Result:
    def __init__(self, task):
        self._task = task

    def scalars(self):
        return self

    def first(self):
        return self._task


class _DB:
    """Records commits and rollbacks; `execute` answers the task lookup."""

    def __init__(self, task=NS(id=7), *, fail_commit_at=(), fail_rollback=False):
        self.task = task
        self.log: list[str] = []
        self.statements = []
        self._commits = 0
        self._fail_commit_at = set(fail_commit_at)
        self._fail_rollback = fail_rollback

    def execute(self, stmt):
        self.statements.append(stmt)
        return _Result(self.task)

    def commit(self):
        self._commits += 1
        if self._commits in self._fail_commit_at:
            self.log.append("commit!")
            raise RuntimeError(f"commit {self._commits} failed")
        self.log.append("commit")

    def rollback(self):
        self.log.append("rollback")
        if self._fail_rollback:
            raise RuntimeError("rollback failed")


@pytest.fixture
def registered(monkeypatch):
    """Replace `ingest.register_output` with a recorder; `register_error` makes it raise."""
    calls: list[dict] = []
    state = {"calls": calls, "register_error": {}}

    def fake_register(db, **kw):
        calls.append(kw)
        err = state["register_error"].get(kw["title"])
        if err is not None:
            raise err
        return NS(id=len(calls), **{"source": "bio3d-arena"}), True

    monkeypatch.setattr(ingest, "register_output", fake_register)
    return state


def _glb(path):
    return f"GLB<{path}>".encode()


# --- the task lookup -----------------------------------------------------------------------


def test_missing_task_raises_before_any_path_is_touched(registered):
    seen = []
    with pytest.raises(RuntimeError) as exc:
        ingest_lpy(_DB(task=None), ["a.obj"], to_glb=seen.append, task_title="Nope — x")
    assert str(exc.value) == "subject task not found: 'Nope — x'"
    assert seen == []
    assert registered["calls"] == []


def test_task_is_looked_up_by_the_given_title(registered):
    db = _DB()
    ingest_lpy(db, [], to_glb=_glb, task_title="Zea mays — t")
    (stmt,) = db.statements
    assert stmt.compile().params == {"title_1": "Zea mays — t"}


def test_the_default_task_and_variant_are_the_tomato(registered):
    db = _DB()
    report = ingest_lpy(db, ["t.obj"], to_glb=_glb)
    (stmt,) = db.statements
    assert stmt.compile().params == {"title_1": TOMATO_TITLE}
    assert report["by_variant"] == {"tomato": 1}
    assert registered["calls"][0]["meta"]["variant"] == "tomato"


def test_an_empty_batch_reports_zeros(registered):
    db = _DB()
    assert ingest_lpy(db, [], to_glb=_glb) == {
        "hosted": 0,
        "skipped": 0,
        "errors": 0,
        "by_variant": {},
    }
    assert db.log == []


# --- one path, each outcome ----------------------------------------------------------------


def test_a_hosted_path_is_registered_with_full_provenance(registered):
    db = _DB()
    report = ingest_lpy(db, ["/w/maize.obj"], to_glb=_glb, variant="maize")
    assert report == {"hosted": 1, "skipped": 0, "errors": 0, "by_variant": {"maize": 1}}
    (call,) = registered["calls"]
    assert call == {
        "task_id": 7,
        "generator_slug": "lpy",
        "generator_name": "L-Py",
        "data": b"GLB</w/maize.obj>",
        "ext": "glb",
        "title": "maize",
        "meta": {"depiction": "whole_plant", "variant": "maize", "render": "mesh"},
    }
    assert db.log == ["commit"]


def test_hosted_output_carries_source_license_attribution_and_url(registered, monkeypatch):
    outs = []
    recorder = ingest.register_output  # the fixture's stand-in

    def keep(db, **kw):
        out, created = recorder(db, **kw)
        outs.append(out)
        return out, created

    monkeypatch.setattr(ingest, "register_output", keep)
    ingest_lpy(_DB(), ["a.obj"], to_glb=_glb, variant="soybean")
    (out,) = outs
    assert out.source == "procedural:lpy"
    assert out.license == LPY_LICENSE
    assert out.attribution == "Authored L-Py/PlantGL soybean L-system"
    assert out.external_url == LPY_URL


def test_an_unconvertible_path_is_skipped_and_nothing_is_committed(registered, capsys):
    def to_glb(path):
        raise MeshConvertError("no faces")

    db = _DB()
    report = ingest_lpy(db, ["/w/x.obj"], to_glb=to_glb)
    assert report == {"hosted": 0, "skipped": 1, "errors": 0, "by_variant": {}}
    assert registered["calls"] == []
    assert db.log == []
    assert capsys.readouterr().out == "  skip x: no faces\n"


def test_any_other_conversion_error_is_an_error_and_rolled_back(registered, capsys):
    def to_glb(path):
        raise FileNotFoundError("x.obj")

    db = _DB()
    report = ingest_lpy(db, ["/w/x.obj"], to_glb=to_glb)
    assert report == {"hosted": 0, "skipped": 0, "errors": 1, "by_variant": {}}
    assert db.log == ["rollback"]
    assert capsys.readouterr().out == "  error x: x.obj\n"


def test_a_register_failure_is_an_error_and_rolled_back(registered, capsys):
    registered["register_error"]["x"] = ingest.IngestError("bad GLB")
    db = _DB()
    report = ingest_lpy(db, ["x.obj"], to_glb=_glb)
    assert report == {"hosted": 0, "skipped": 0, "errors": 1, "by_variant": {}}
    assert db.log == ["rollback"]
    assert capsys.readouterr().out == "  error x: bad GLB\n"


def test_a_failed_provenance_commit_is_an_error_not_hosted(registered):
    db = _DB(fail_commit_at={1})
    report = ingest_lpy(db, ["x.obj"], to_glb=_glb)
    assert report == {"hosted": 0, "skipped": 0, "errors": 1, "by_variant": {}}
    assert db.log == ["commit!", "rollback"]


def test_a_failed_rollback_after_an_error_does_not_stop_the_batch(registered):
    registered["register_error"]["a"] = RuntimeError("boom")
    db = _DB(fail_rollback=True)
    report = ingest_lpy(db, ["a.obj", "b.obj"], to_glb=_glb)
    assert report == {"hosted": 1, "skipped": 0, "errors": 1, "by_variant": {"tomato": 1}}
    assert [c["title"] for c in registered["calls"]] == ["a", "b"]


# --- scoring -------------------------------------------------------------------------------


def test_scoring_runs_on_the_hosted_output_and_is_committed(registered):
    scored = []
    db = _DB()
    report = ingest_lpy(db, ["a.obj"], to_glb=_glb, score_fn=lambda d, o: scored.append((d, o.id)))
    assert scored == [(db, 1)]
    assert db.log == ["commit", "commit"]
    assert report["hosted"] == 1


def test_a_scoring_failure_keeps_the_object_hosted(registered, capsys):
    def boom(db, out):
        raise RuntimeError("scorer down")

    db = _DB()
    report = ingest_lpy(db, ["a.obj"], to_glb=_glb, score_fn=boom)
    assert report == {"hosted": 1, "skipped": 0, "errors": 0, "by_variant": {"tomato": 1}}
    assert db.log == ["commit", "rollback"]
    assert capsys.readouterr().out == "  score failed for 1: scorer down\n"


def test_a_failed_score_commit_and_failed_rollback_still_keep_the_object_hosted(registered):
    db = _DB(fail_commit_at={2}, fail_rollback=True)
    report = ingest_lpy(db, ["a.obj", "b.obj"], to_glb=_glb, score_fn=lambda d, o: None)
    assert report == {"hosted": 2, "skipped": 0, "errors": 0, "by_variant": {"tomato": 2}}
    assert db.log == ["commit", "commit!", "rollback", "commit", "commit"]


# --- limit ---------------------------------------------------------------------------------


def test_limit_takes_the_first_paths_in_order(registered):
    seen = []

    def to_glb(path):
        seen.append(path)
        return _glb(path)

    paths = (f"p{i}.obj" for i in range(15))  # any iterable, not only a list
    report = ingest_lpy(_DB(), paths, to_glb=to_glb)
    assert seen == [f"p{i}.obj" for i in range(10)]  # default limit is 10
    assert report["hosted"] == 10


@pytest.mark.parametrize("limit,taken", [(0, 0), (1, 1), (3, 3), (4, 3)])
def test_limit_bounds(registered, limit, taken):
    report = ingest_lpy(_DB(), ["a.obj", "b.obj", "c.obj"], to_glb=_glb, limit=limit)
    assert report["hosted"] == taken
    assert [c["title"] for c in registered["calls"]] == ["a", "b", "c"][:taken]


@pytest.mark.parametrize("limit", [-1, -3, -100])
def test_a_negative_limit_is_refused_before_any_path_is_touched(registered, limit):
    # A negative slice bound counts from the end: limit=-1 silently dropped the last path.
    seen = []
    with pytest.raises(ValueError) as exc:
        ingest_lpy(_DB(), ["a.obj", "b.obj", "c.obj"], to_glb=seen.append, limit=limit)
    assert str(exc.value) == f"limit must be >= 0, got {limit}"
    assert seen == []
    assert registered["calls"] == []


# --- the batch invariants, over arbitrary mixtures of outcomes -----------------------------

_OUTCOMES = st.sampled_from(["ok", "unconvertible", "convert_error", "register_error"])


@PROPS
@given(
    outcomes=st.lists(_OUTCOMES, max_size=12),
    scoring=st.sampled_from([None, "ok", "raises"]),
    limit=st.integers(min_value=0, max_value=14),
    variant=st.text(min_size=1, max_size=8),
)
def test_every_path_taken_is_counted_once_and_no_path_breaks_the_batch(
    monkeypatch, outcomes, scoring, limit, variant
):
    titles = [f"asset{i}" for i in range(len(outcomes))]
    paths = [f"/w/{t}.obj" for t in titles]
    plan = dict(zip(titles, outcomes, strict=True))
    registered: list[str] = []

    def to_glb(path):
        kind = plan[path.rsplit("/", 1)[1][:-4]]
        if kind == "unconvertible":
            raise MeshConvertError("x")
        if kind == "convert_error":
            raise ValueError("x")
        return b"glb"

    def fake_register(db, **kw):
        if plan[kw["title"]] == "register_error":
            raise ingest.IngestError("x")
        registered.append(kw["title"])
        return NS(id=len(registered)), True

    def score_fn(db, out):
        if scoring == "raises":
            raise RuntimeError("x")

    monkeypatch.setattr(ingest, "register_output", fake_register)
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)

    report = ingest_lpy(
        _DB(),
        paths,
        to_glb=to_glb,
        score_fn=None if scoring is None else score_fn,
        variant=variant,
        limit=limit,
    )

    taken = outcomes[:limit]
    assert report["hosted"] == taken.count("ok")
    assert report["skipped"] == taken.count("unconvertible")
    assert report["errors"] == taken.count("convert_error") + taken.count("register_error")
    assert report["hosted"] + report["skipped"] + report["errors"] == len(taken)
    assert sum(report["by_variant"].values()) == report["hosted"]
    assert set(report["by_variant"]) <= {variant}
    assert registered == [t for t, o in zip(titles[:limit], taken, strict=True) if o == "ok"]


@PROPS
@given(stem=st.text(min_size=1, max_size=20).filter(lambda s: "/" not in s and "\x00" not in s))
def test_the_title_is_the_file_stem(registered, stem):
    registered["calls"].clear()
    ingest_lpy(_DB(), [f"/w/{stem}.obj"], to_glb=_glb)
    (call,) = registered["calls"]
    assert call["title"] == generate_lpy.Path(f"/w/{stem}.obj").stem
    assert call["data"] == _glb(f"/w/{stem}.obj")
