"""`scripts/score_completeness.py`: the turntable sheet provider and the batch entry point.

No browser, VLM or real database is touched: the Playwright capture is a stub that returns
tiny PNG tiles (or raises), the Anthropic client and `score_completeness` are fakes, and rows
live in the private in-memory database from `tests._service_db`.
"""

from __future__ import annotations

import argparse
import io
import itertools
import os

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

import scripts.score_completeness as sc
from app import completeness, config
from app.judge_render import CONDITIONS, contact_sheet_path
from tests._service_db import cat, close_db, gen, new_db, out, task


_seq = itertools.count(1)


def _tile(color=(200, 10, 10)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


def _good_capture(calls=None):
    def capture(glb_abs, azimuths, elev):
        if calls is not None:
            calls.append((glb_abs, list(azimuths), elev))
        return [_tile() for _ in azimuths]

    return capture


def _failing_capture(glb_abs, azimuths, elev):
    raise TimeoutError("model-viewer never reported loaded")


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


@pytest.fixture
def assets(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    return tmp_path


def _output_with_glb(db, assets, *, glb_mtime_ns=None):
    t = task(db, cat(db, f"plants-{next(_seq)}"))
    o = out(db, t, gen(db, f"g{t.id}"))
    glb = assets / o.asset_path
    glb.parent.mkdir(parents=True, exist_ok=True)
    glb.write_bytes(b"glTF")
    if glb_mtime_ns is not None:
        os.utime(glb, ns=(glb_mtime_ns, glb_mtime_ns))
    return o, glb


def _sheet(assets, oid):
    return assets / contact_sheet_path(oid, sc.CONDITION)


def _write_stale_sheet(assets, oid, glb):
    """A sheet cached from an earlier version of the mesh: older than the GLB."""
    p = _sheet(assets, oid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"STALE-SHEET-OF-A-MESH-THAT-NO-LONGER-EXISTS")
    older = glb.stat().st_mtime_ns - 10_000_000_000
    os.utime(p, ns=(older, older))
    return p


# --- regression: a failed re-render must not fall back to the stale cached sheet ------------


def test_failed_rerender_does_not_return_the_stale_cached_sheet(db, assets):
    o, glb = _output_with_glb(db, assets)
    _write_stale_sheet(assets, o.id, glb)
    sheet_for = sc._sheet_provider(db, _failing_capture)
    with pytest.raises(RuntimeError, match=rf"output {o.id}.*TimeoutError.*never reported"):
        sheet_for(o.id)


def test_failed_first_render_names_the_render_cause_not_a_missing_file(db, assets):
    o, _glb = _output_with_glb(db, assets)
    sheet_for = sc._sheet_provider(db, _failing_capture)
    with pytest.raises(RuntimeError, match=r"TimeoutError: model-viewer never reported loaded"):
        sheet_for(o.id)
    assert not _sheet(assets, o.id).exists()


def test_unknown_output_names_the_lookup_failure(db, assets):
    sheet_for = sc._sheet_provider(db, _good_capture())
    with pytest.raises(RuntimeError, match=r"output 424242.*LookupError.*not found"):
        sheet_for(424242)


def test_stale_sheet_rerendered_by_a_working_capture_is_the_fresh_one(db, assets):
    # Positive control for the regression above: the same stale cache, a capture that works.
    o, glb = _output_with_glb(db, assets)
    stale = _write_stale_sheet(assets, o.id, glb)
    calls = []
    got = sc._sheet_provider(db, _good_capture(calls))(o.id)
    assert got == stale.read_bytes()
    assert got.startswith(b"\x89PNG")
    spec = CONDITIONS[sc.CONDITION]
    assert calls == [(str(glb), spec["azimuths"], spec["elev"])]
    w, h = Image.open(io.BytesIO(got)).size
    assert (w, h) == (4 * spec["cols"], 4 * spec["rows"])


def test_current_cached_sheet_is_reused_without_a_capture(db, assets):
    o, glb = _output_with_glb(db, assets)
    p = _sheet(assets, o.id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"CURRENT")
    newer = glb.stat().st_mtime_ns + 10_000_000_000
    os.utime(p, ns=(newer, newer))
    calls = []
    assert sc._sheet_provider(db, _good_capture(calls))(o.id) == b"CURRENT"
    assert calls == []


def test_batch_scopes_a_failed_render_to_its_output(db, assets, monkeypatch):
    """One output whose re-render fails (stale sheet on disk) beside one that renders: the
    good one is scored and upserted, the bad one is a recorded failure with no row."""
    bad, bad_glb = _output_with_glb(db, assets)
    _write_stale_sheet(assets, bad.id, bad_glb)
    good, _ = _output_with_glb(db, assets)

    def capture(glb_abs, azimuths, elev):
        if glb_abs == str(bad_glb):
            raise TimeoutError("model-viewer never reported loaded")
        return [_tile() for _ in azimuths]

    seen_pngs = []

    def fake_score(client, png, *, inventory):
        seen_pngs.append(png)
        return {
            "organs_present": [{"key": o.key, "status": "present"} for o in inventory.organs],
            "note": "",
        }

    monkeypatch.setattr(completeness, "score_completeness", fake_score)
    taxon = "Solanum lycopersicum"
    work = [{"output_id": bad.id, "taxon": taxon}, {"output_id": good.id, "taxon": taxon}]
    summary = completeness.score_outputs(
        db,
        work,
        client=object(),
        sheet_for=sc._sheet_provider(db, capture),
        scorer_version=sc.SCORER_VERSION,
    )
    assert summary["scored"] == 1
    assert summary["errors"] == 1
    assert [f["output_id"] for f in summary["failures"]] == [bad.id]
    assert "TimeoutError" in summary["failures"][0]["error"]
    assert all(b"STALE" not in p for p in seen_pngs)
    from app.models import Completeness

    rows = {c.output_id: c for c in db.query(Completeness)}
    assert set(rows) == {good.id}
    assert rows[good.id].scorer_version == "completeness-v1"


# --- main(): --tasks parsing, task selection, exit code -------------------------------------


def _trip(*_a, **_k):
    raise AssertionError("main() opened a database session for an invalid --tasks value")


# A value with no ids at all ("," or whitespace) scored nothing before and is refused now; it
# must never widen to the "every task" default, which writes far more.
@pytest.mark.parametrize("bad", ["1,x", "7;8", "3.5", "1,,two", ",", " , ,", "   "])
def test_bad_tasks_value_is_a_usage_error_before_any_session(bad, monkeypatch, capsys):
    monkeypatch.setattr(sc, "SessionLocal", _trip)
    monkeypatch.setattr(sc, "init_db", _trip)
    monkeypatch.setattr(config, "DATABASE_URL", "sqlite:////tmp/nowhere.db")
    monkeypatch.setattr("sys.argv", ["score_completeness", "--apply", "--tasks", bad])
    with pytest.raises(SystemExit) as e:
        sc.main()
    assert e.value.code == 2
    assert "--tasks" in capsys.readouterr().err


class _Ctx:
    def __init__(self, db):
        self.db = db
        self.commits = 0
        real_commit = db.commit

        def commit():
            self.commits += 1
            real_commit()

        db.commit = commit

    def __call__(self):
        return self

    def __enter__(self):
        return self.db

    def __exit__(self, *exc):
        return False


def _run_main(monkeypatch, db, argv, *, summary=None):
    """Drive main() with the DB, capture and client stubbed; return (code, recorded calls)."""
    rec = {"task_ids": None, "work": None}
    ctx = _Ctx(db)
    monkeypatch.setattr(sc, "SessionLocal", ctx)
    monkeypatch.setattr(sc, "init_db", lambda: None)
    monkeypatch.setattr(config, "DATABASE_URL", "sqlite:////tmp/nowhere.db")
    monkeypatch.setattr(sc, "_capture_multi", lambda: _good_capture())
    client = object()
    monkeypatch.setattr(sc, "_build_client", lambda: client)

    def fake_enum(db_, task_ids):
        rec["task_ids"] = list(task_ids)
        return [{"output_id": tid * 10, "taxon": "Rosa"} for tid in task_ids]

    def fake_score(db_, work, *, client, sheet_for, scorer_version):
        rec["work"] = work
        rec["client"] = client
        rec["scorer_version"] = scorer_version
        rec["sheet_for"] = sheet_for
        return summary or {"scored": len(work), "skipped_no_inventory": 0, "errors": 0}

    monkeypatch.setattr(sc, "enumerate_completeness_work", fake_enum)
    monkeypatch.setattr(sc, "score_outputs", fake_score)
    monkeypatch.setattr("sys.argv", ["score_completeness", "--apply", *argv])
    code = sc.main()
    rec["commits"] = ctx.commits
    rec["client_is_built"] = rec.get("client") is client
    return code, rec


def test_explicit_tasks_are_deduplicated_sorted_and_whitespace_tolerant(db, monkeypatch, capsys):
    code, rec = _run_main(monkeypatch, db, ["--tasks", " 3, 1,3 ,"])
    assert code == 0
    assert rec["task_ids"] == [1, 3]
    assert rec["scorer_version"] == "completeness-v1"
    assert rec["client_is_built"]
    assert callable(rec["sheet_for"])
    assert rec["commits"] == 1
    assert "'scored': 2" in capsys.readouterr().out


def test_blank_tasks_means_every_task_with_a_rubric(db, monkeypatch):
    from app.models import TraitRubric

    c = cat(db, "blank-tasks")
    with_rubric, without, also = task(db, c), task(db, c), task(db, c)
    db.add_all(
        [
            TraitRubric(taxon="Rosa", task_id=with_rubric.id),
            TraitRubric(taxon="Zea mays", task_id=also.id),
            TraitRubric(taxon="Glycine max", task_id=None),
        ]
    )
    db.flush()
    for argv in ([], ["--tasks", ""]):
        _code, rec = _run_main(monkeypatch, db, argv)
        assert sorted(rec["task_ids"]) == sorted([with_rubric.id, also.id])
        assert without.id not in rec["task_ids"]


def test_any_scoring_error_makes_the_exit_code_1_but_still_commits(db, monkeypatch):
    summary = {"scored": 1, "skipped_no_inventory": 0, "errors": 1, "failures": [{}]}
    code, rec = _run_main(monkeypatch, db, ["--tasks", "5"], summary=summary)
    assert code == 1
    assert rec["commits"] == 1


def test_build_client_delegates_to_app_llm(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(sc, "anthropic_client", lambda: sentinel)
    assert sc._build_client() is sentinel


def test_capture_multi_reuses_the_judge_browser_capture(monkeypatch):
    import scripts.judge_capture as jc

    sentinel = object()
    monkeypatch.setattr(jc, "browser_capture_multi_factory", lambda: sentinel)
    assert sc._capture_multi() is sentinel


def test_condition_is_a_real_judge_render_condition():
    # The docstring's reason for "turntable": an 8-azimuth sheet that already exists.
    assert len(CONDITIONS[sc.CONDITION]["azimuths"]) == 8


# --- invariants -----------------------------------------------------------------------------

_PROPS = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
_BLANK = st.sampled_from(["", " ", "  ", "\t", " \t "])


@_PROPS
@given(
    ids=st.lists(st.integers(min_value=-(10**12), max_value=10**12), min_size=1, max_size=20),
    pads=st.lists(st.tuples(_BLANK, _BLANK), min_size=20, max_size=20),
    extra_commas=st.lists(st.sampled_from(["", ",", ", ,"]), min_size=21, max_size=21),
)
def test_task_ids_is_the_sorted_unique_set_whatever_the_spacing(ids, pads, extra_commas):
    tokens = [f"{a}{i}{b}" for i, (a, b) in zip(ids, pads)]
    raw = extra_commas[0] + "".join(t + "," + e for t, e in zip(tokens, extra_commas[1:]))
    got = sc._task_ids(raw)
    assert got == sorted(set(ids))
    # A fixpoint: re-serialising the parse gives the same parse.
    assert sc._task_ids(",".join(map(str, got))) == got


def _not_an_int(s: str) -> bool:
    try:
        int(s)
    except ValueError:
        return True
    return False


@_PROPS
@given(
    good=st.lists(st.integers(min_value=0, max_value=10**6), max_size=5),
    bad=st.text(min_size=1, max_size=12).filter(
        lambda s: "," not in s and s.strip() and _not_an_int(s.strip())
    ),
    at=st.integers(min_value=0, max_value=5),
)
def test_any_non_integer_entry_is_an_argparse_type_error_naming_it(good, bad, at):
    parts = [str(g) for g in good]
    parts.insert(min(at, len(parts)), bad)
    with pytest.raises(argparse.ArgumentTypeError) as e:
        sc._task_ids(",".join(parts))
    assert repr(bad.strip()) in str(e.value)


@_PROPS
@given(raw=st.text(alphabet=st.sampled_from(", \t"), min_size=1, max_size=12))
def test_a_value_with_no_ids_is_refused_not_widened_to_every_task(raw):
    with pytest.raises(argparse.ArgumentTypeError, match="no task ids"):
        sc._task_ids(raw)


def test_only_the_exact_empty_string_means_every_task():
    assert sc._task_ids("") == []


# Every cache state a sheet can be in, crossed with a capture that works or fails. The provider
# must return exactly the sheet on disk AND that sheet must be current with the mesh, or raise
# RuntimeError; it must never hand back the bytes that were cached before a failed render.
_STATES = ["missing", "empty", "stale", "current"]


@pytest.mark.parametrize("capture_ok", [True, False], ids=["capture-ok", "capture-fails"])
@pytest.mark.parametrize("state", _STATES)
def test_sheet_provider_returns_a_current_sheet_or_raises(db, assets, state, capture_ok):
    from app.judge_render import sheet_is_current

    o, glb = _output_with_glb(db, assets)
    p = _sheet(assets, o.id)
    p.parent.mkdir(parents=True, exist_ok=True)
    before = None
    if state == "empty":
        p.write_bytes(b"")
    elif state == "stale":
        before = _write_stale_sheet(assets, o.id, glb).read_bytes()
    elif state == "current":
        p.write_bytes(b"CURRENT")
        newer = glb.stat().st_mtime_ns + 10_000_000_000
        os.utime(p, ns=(newer, newer))
        before = b"CURRENT"
    sheet_for = sc._sheet_provider(db, _good_capture() if capture_ok else _failing_capture)

    if capture_ok or state == "current":
        got = sheet_for(o.id)
        assert got == p.read_bytes()
        assert sheet_is_current(p, glb)
        if state != "current":
            assert got.startswith(b"\x89PNG") and got != before
    else:
        with pytest.raises(RuntimeError, match=rf"render failed for output {o.id}"):
            sheet_for(o.id)
