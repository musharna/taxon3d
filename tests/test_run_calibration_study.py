"""scripts/archive/run_calibration_study.py: the two-phase calibration-study runner.

Nothing here touches a browser, the network or the Anthropic API: the capture factory, the
Anthropic client and the judge call are all replaced with fakes. The DB is the suite's
temp-dir engine, through the rolled-back `db_session` fixture.
"""

from __future__ import annotations

import base64
import contextlib
import io
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from app import config, judge_render
from app.models import CalibrationPair, Criterion, JudgeVote
from scripts.archive import run_calibration_study as rcs
from tests.factories import make_outputs

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "archive" / "run_calibration_study.py"
N_COND = len(judge_render.CONDITIONS)


def _png(color="red", size=8) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def assets(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def db_session(tmp_path):  # overrides conftest's: this module needs real commit/rollback
    """A Session on a throwaway SQLite file, not on the suite's shared engine.

    `run_batch` commits each vote and rolls back a failed pair, as it does in production.
    On conftest's `db_session` that rollback discards the whole outer test transaction
    (every fixture row), and a SAVEPOINT-joined session does not help: pysqlite does not
    nest it under the outer transaction, so its commits leak rows into later tests.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from app.database import ensure_schema

    engine = create_engine(f"sqlite:///{tmp_path / 'study.db'}", future=True)
    ensure_schema(engine)
    session = Session(bind=engine, autoflush=False, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def session_local(db_session, monkeypatch):
    """Route the script's `SessionLocal()` to this test's own DB."""
    import app.database

    monkeypatch.setattr(app.database, "SessionLocal", lambda: contextlib.nullcontext(db_session))
    return db_session


def _write_mesh(assets: Path, out) -> Path:
    glb = assets / out.asset_path
    glb.parent.mkdir(parents=True, exist_ok=True)
    glb.write_bytes(b"glTF-stub")
    return glb


def _write_sheet(assets: Path, oid: int, cond: str, data: bytes | None = None) -> Path:
    sheet = assets / judge_render.contact_sheet_path(oid, cond)
    sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.write_bytes(_png() if data is None else data)
    return sheet


def _age(path: Path, seconds: int) -> None:
    st_ = path.stat()
    os.utime(path, ns=(st_.st_atime_ns - seconds * 10**9, st_.st_mtime_ns - seconds * 10**9))


def _pair(db, a, b):
    crit = db.query(Criterion).first()
    if crit is None:
        crit = Criterion(slug="rcs-overall", name="Overall", description="d")
        db.add(crit)
        db.flush()
    cp = CalibrationPair(
        task_id=a.task_id, output_a_id=a.id, output_b_id=b.id, criterion_id=crit.id
    )
    db.add(cp)
    db.flush()
    return cp


def _fake_capture_factory(monkeypatch, capture):
    import scripts.judge_capture

    made = {"n": 0}

    def factory():
        made["n"] += 1
        return capture

    monkeypatch.setattr(scripts.judge_capture, "browser_capture_multi_factory", factory)
    return made


# --------------------------------------------------------------------------------------------
# Running the script as its docstring says to
# --------------------------------------------------------------------------------------------


def test_script_runs_directly_from_outside_the_checkout(tmp_path):
    """`python scripts/archive/run_calibration_study.py ...` must find `app` and `scripts`.

    The file was moved into `scripts/archive/` but kept `parent.parent` as its repo root, which
    is `scripts/`, so a direct run died with ModuleNotFoundError: No module named 'app'.
    """
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(  # noqa: S603 — fixed argv, our own script
        [sys.executable, str(SCRIPT), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "{render,judge}" in proc.stdout


def test_docstring_usage_names_the_real_path():
    assert "scripts/archive/run_calibration_study.py render" in rcs.__doc__
    assert "python scripts/run_calibration_study.py" not in rcs.__doc__


# --------------------------------------------------------------------------------------------
# _ladder_sheets
# --------------------------------------------------------------------------------------------


class _FakeDB:
    def __init__(self, pairs):
        self._pairs = [SimpleNamespace(output_a_id=a, output_b_id=b) for a, b in pairs]

    def execute(self, _stmt):
        return SimpleNamespace(scalars=lambda: iter(self._pairs))


@pytest.mark.parametrize(
    "pairs, oids",
    [
        ([], set()),
        ([(1, 2)], {1, 2}),
        ([(1, 2), (2, 1)], {1, 2}),  # both orders of one pair
        ([(1, 2), (1, 2)], {1, 2}),  # duplicate row
        ([(3, 3)], {3}),  # self-pair
        ([(5, 1), (9, 5)], {1, 5, 9}),  # shared output across pairs
    ],
)
def test_ladder_sheets_table(pairs, oids):
    got = rcs._ladder_sheets(_FakeDB(pairs))
    assert got == sorted((o, c) for o in oids for c in judge_render.CONDITIONS)


@settings(max_examples=200, derandomize=True, deadline=None)
@given(st.lists(st.tuples(st.integers(-(2**62), 2**62), st.integers(-(2**62), 2**62))))
def test_ladder_sheets_properties(pairs):
    got = rcs._ladder_sheets(_FakeDB(pairs))
    oids = {o for p in pairs for o in p}
    assert got == sorted(got)  # deterministic order
    assert len(got) == len(set(got))  # no duplicate renders
    assert len(got) == len(oids) * N_COND
    assert set(got) == {(o, c) for o in oids for c in judge_render.CONDITIONS}


def test_ladder_sheets_reads_calibration_pairs_from_db(db_session):
    a, b, c = make_outputs(db_session, 3)
    _pair(db_session, a, b)
    _pair(db_session, b, c)
    got = rcs._ladder_sheets(db_session)
    mine = [x for x in got if x[0] in {a.id, b.id, c.id}]
    assert mine == sorted((o.id, cond) for o in (a, b, c) for cond in judge_render.CONDITIONS)


# --------------------------------------------------------------------------------------------
# render phase
# --------------------------------------------------------------------------------------------


def test_render_counts_a_failed_render_as_an_error(assets, session_local, monkeypatch, capsys):
    """render_contact_sheets records a capture failure and returns; it does not raise.

    The runner only counted exceptions, so a run where every capture failed printed
    `rendered=N errors=0` and the operator moved on to a judge phase with no sheets.
    """
    db = session_local
    a, b = make_outputs(db, 2)
    _write_mesh(assets, a)
    _write_mesh(assets, b)
    _pair(db, a, b)

    def broken_capture(glb_abs, azimuths, elev):
        raise RuntimeError("chromium crashed")

    _fake_capture_factory(monkeypatch, broken_capture)
    assert rcs.phase_render() == 0
    out, err = capsys.readouterr()
    total = 2 * N_COND
    assert f"RENDER DONE rendered=0 errors={total}" in out
    assert "chromium crashed" in err
    assert f"oid={a.id}" in err and f"oid={b.id}" in err


def test_render_one_bad_output_does_not_stop_the_rest(assets, session_local, monkeypatch, capsys):
    db = session_local
    a, b = make_outputs(db, 2)
    _write_mesh(assets, a)
    _write_mesh(assets, b)
    _pair(db, a, b)
    bad = str(assets / a.asset_path)

    def capture(glb_abs, azimuths, elev):
        if glb_abs == bad:
            raise RuntimeError("bad mesh")
        return [_png() for _ in azimuths]

    _fake_capture_factory(monkeypatch, capture)
    rcs.phase_render()
    out, err = capsys.readouterr()
    assert f"RENDER DONE rendered={N_COND} errors={N_COND}" in out
    for cond in judge_render.CONDITIONS:
        assert (assets / judge_render.contact_sheet_path(b.id, cond)).stat().st_size > 0
        assert not (assets / judge_render.contact_sheet_path(a.id, cond)).exists()
    assert f"oid={a.id}" in err and f"oid={b.id}" not in err


def test_render_rerenders_a_sheet_older_than_its_mesh(assets, session_local, monkeypatch, capsys):
    """A sheet cached before its mesh was rewritten is stale (judge_render.sheet_is_current).

    The runner's own pre-filter only asked whether the file existed, so it reported
    "all sheets cached" and never re-rendered a sheet of a mesh that no longer exists.
    """
    db = session_local
    a, b = make_outputs(db, 2)
    _write_mesh(assets, a)
    _write_mesh(assets, b)
    _pair(db, a, b)
    for o in (a, b):
        for cond in judge_render.CONDITIONS:
            _age(_write_sheet(assets, o.id, cond), 60)
    calls = []

    def capture(glb_abs, azimuths, elev):
        calls.append(glb_abs)
        return [_png("blue") for _ in azimuths]

    _fake_capture_factory(monkeypatch, capture)
    rcs.phase_render()
    out = capsys.readouterr().out
    assert f"{2 * N_COND} needed, {2 * N_COND} to render" in out
    assert len(calls) == 2 * N_COND
    assert f"RENDER DONE rendered={2 * N_COND} errors=0" in out


def test_render_rerenders_an_empty_sheet(assets, session_local, monkeypatch, capsys):
    db = session_local
    a, b = make_outputs(db, 2)
    _write_mesh(assets, a)
    _write_mesh(assets, b)
    _pair(db, a, b)
    for o in (a, b):
        for cond in judge_render.CONDITIONS:
            _write_sheet(assets, o.id, cond)
    empty = _write_sheet(assets, a.id, "single", b"")
    _fake_capture_factory(monkeypatch, lambda g, az, e: [_png() for _ in az])
    rcs.phase_render()
    out = capsys.readouterr().out
    assert f"{2 * N_COND} needed, 1 to render" in out
    assert "RENDER DONE rendered=1 errors=0" in out
    assert empty.stat().st_size > 0


def test_render_all_current_skips_the_browser(assets, session_local, monkeypatch, capsys):
    """Positive control: current sheets are not re-rendered and no browser is started."""
    db = session_local
    a, b = make_outputs(db, 2)
    _write_mesh(assets, a)
    _write_mesh(assets, b)
    _pair(db, a, b)
    for o in (a, b):
        for cond in judge_render.CONDITIONS:
            _write_sheet(assets, o.id, cond)
    made = _fake_capture_factory(monkeypatch, lambda *a: pytest.fail("captured"))
    assert rcs.phase_render() == 0
    out = capsys.readouterr().out
    assert f"{2 * N_COND} needed, 0 to render" in out
    assert "all sheets cached" in out
    assert made["n"] == 0


def test_render_no_pairs(assets, session_local, monkeypatch, capsys):
    made = _fake_capture_factory(monkeypatch, lambda *a: pytest.fail("captured"))
    assert rcs.phase_render() == 0
    assert "0 needed, 0 to render" in capsys.readouterr().out
    assert made["n"] == 0


def test_render_dangling_output_is_an_error_scoped_to_it(
    assets, session_local, monkeypatch, capsys
):
    """A CalibrationPair whose output row is gone is reported, and the other output renders."""
    db = session_local
    (b,) = make_outputs(db, 1)
    _write_mesh(assets, b)
    crit = Criterion(slug="rcs-dangling", name="O", description="d")
    db.add(crit)
    db.flush()
    db.add(
        CalibrationPair(task_id=b.task_id, output_a_id=b.id, output_b_id=b.id, criterion_id=crit.id)
    )
    db.flush()
    missing = 10**9
    monkeypatch.setattr(
        rcs,
        "_ladder_sheets",
        lambda _db: sorted((o, c) for o in (b.id, missing) for c in judge_render.CONDITIONS),
    )
    _fake_capture_factory(monkeypatch, lambda g, az, e: [_png() for _ in az])
    rcs.phase_render()
    out, err = capsys.readouterr()
    assert f"RENDER DONE rendered={N_COND} errors={N_COND}" in out
    assert f"ModelOutput {missing} not found" in err


def test_render_raise_from_renderer_is_scoped_to_the_item(
    assets, session_local, monkeypatch, capsys
):
    """An exception escaping render_contact_sheets itself still costs only that item."""
    db = session_local
    a, b = make_outputs(db, 2)
    _pair(db, a, b)
    seen = []

    def flaky(db_, oids, cond, *, capture_multi):
        seen.append((oids[0], cond))
        if len(seen) == 1:
            raise OSError("disk full")
        return {"rendered": 1, "errors": 0, "failures": []}

    monkeypatch.setattr(judge_render, "render_contact_sheets", flaky)
    _fake_capture_factory(monkeypatch, object())
    rcs.phase_render()
    out, err = capsys.readouterr()
    assert len(seen) == 2 * N_COND
    assert f"RENDER DONE rendered={2 * N_COND - 1} errors=1" in out
    assert "disk full" in err


# --------------------------------------------------------------------------------------------
# judge phase
# --------------------------------------------------------------------------------------------


class _FakeAnthropic:
    instances = 0

    def __init__(self, *a, **k):
        type(self).instances += 1


@pytest.fixture
def fake_anthropic(monkeypatch):
    import anthropic

    _FakeAnthropic.instances = 0
    monkeypatch.setattr(anthropic, "Anthropic", _FakeAnthropic)
    return _FakeAnthropic


def _capture_run_batch(monkeypatch, result=None):
    got = {}

    def run_batch(db, **kw):
        got["db"] = db
        got.update(kw)
        return result or {"written": 0, "skipped": 0, "errors": 0}

    monkeypatch.setattr(rcs.judge_vlm, "run_batch", run_batch)
    return got


@pytest.mark.parametrize("max_votes", [None, 0, 1, 120])
def test_judge_passes_calibration_scope_and_cap(
    assets, session_local, fake_anthropic, monkeypatch, capsys, max_votes
):
    got = _capture_run_batch(monkeypatch, {"written": 3, "skipped": 1, "errors": 0})
    assert rcs.phase_judge(max_votes) == 0
    assert got["calibration_only"] is True
    assert got["max_votes"] == max_votes
    assert got["db"] is session_local
    assert fake_anthropic.instances == 1
    assert "JUDGE RESULT: {'written': 3, 'skipped': 1, 'errors': 0}" in capsys.readouterr().out


def test_judge_sheet_reads_a_current_cached_sheet(
    assets, session_local, fake_anthropic, monkeypatch
):
    (a,) = make_outputs(session_local, 1)
    _write_mesh(assets, a)
    png = _png("green")
    _write_sheet(assets, a.id, "multi4", png)
    got = _capture_run_batch(monkeypatch)
    rcs.phase_judge(None)
    assert got["sheet_b64"](a.id, "multi4") == base64.b64encode(png).decode()


def test_judge_sheet_missing_raises_file_not_found(
    assets, session_local, fake_anthropic, monkeypatch
):
    (a,) = make_outputs(session_local, 1)
    _write_mesh(assets, a)
    got = _capture_run_batch(monkeypatch)
    rcs.phase_judge(None)
    with pytest.raises(FileNotFoundError, match="run render phase first"):
        got["sheet_b64"](a.id, "multi4")


def test_judge_refuses_a_sheet_older_than_its_mesh(
    assets, session_local, fake_anthropic, monkeypatch
):
    """The judge phase must not score a picture of a mesh that has since been rewritten."""
    (a,) = make_outputs(session_local, 1)
    _write_mesh(assets, a)
    _age(_write_sheet(assets, a.id, "multi4"), 60)
    got = _capture_run_batch(monkeypatch)
    rcs.phase_judge(None)
    with pytest.raises(FileNotFoundError, match="stale"):
        got["sheet_b64"](a.id, "multi4")


def test_judge_refuses_an_empty_sheet(assets, session_local, fake_anthropic, monkeypatch):
    """A zero-byte sheet would be sent to the paid API as an empty image."""
    (a,) = make_outputs(session_local, 1)
    _write_mesh(assets, a)
    _write_sheet(assets, a.id, "multi4", b"")
    got = _capture_run_batch(monkeypatch)
    rcs.phase_judge(None)
    with pytest.raises(FileNotFoundError):
        got["sheet_b64"](a.id, "multi4")


def test_judge_refuses_a_sheet_whose_output_row_is_gone(
    assets, session_local, fake_anthropic, monkeypatch
):
    """With no ModelOutput there is no mesh to vouch for the cached picture."""
    missing = 10**9
    _write_sheet(assets, missing, "multi4")
    got = _capture_run_batch(monkeypatch)
    rcs.phase_judge(None)
    with pytest.raises(FileNotFoundError, match=f"ModelOutput {missing} not found"):
        got["sheet_b64"](missing, "multi4")


def test_judge_fn_forwards_to_judge_pair(assets, session_local, fake_anthropic, monkeypatch):
    seen = {}

    def judge_pair(client, **kw):
        seen["client"] = client
        seen.update(kw)
        return "A", "because"

    monkeypatch.setattr(rcs.judge, "judge_pair", judge_pair)
    got = _capture_run_batch(monkeypatch)
    rcs.phase_judge(None)
    assert got["judge_fn"]("sp", "pr", "cn", "cd", "AAA", "BBB") == ("A", "because")
    assert isinstance(seen.pop("client"), _FakeAnthropic)
    assert seen == {
        "species": "sp",
        "prompt": "pr",
        "criterion_name": "cn",
        "criterion_desc": "cd",
        "sheet_a_b64": "AAA",
        "sheet_b_b64": "BBB",
    }


def test_judge_end_to_end_one_stale_pair_does_not_stop_the_batch(
    assets, session_local, fake_anthropic, monkeypatch, capsys
):
    """Through the real run_batch: the pair with a stale sheet errors, the others are judged."""
    db = session_local
    a, b, c = make_outputs(db, 3)
    for o in (a, b, c):
        _write_mesh(assets, o)
        for cond in judge_render.CONDITIONS:
            _write_sheet(assets, o.id, cond)
    _pair(db, a, b)
    _pair(db, b, c)
    _age(assets / judge_render.contact_sheet_path(a.id, "single"), 60)
    db.commit()  # the study DB is committed; run_batch's per-pair rollback must not undo it
    monkeypatch.setattr(rcs.judge, "judge_pair", lambda client, **kw: ("A", "r"))
    assert rcs.phase_judge(None) == 0
    out, err = capsys.readouterr()
    assert err.count("judge error") == 2, err
    assert "stale" in err
    # 2 pairs × N conditions × 2 orders; only (a,b) at "single" — both orders — is refused.
    assert f"'written': {4 * N_COND - 2}" in out
    assert "'errors': 2" in out
    votes = db.query(JudgeVote).all()
    assert not any(
        v.view_condition == "single" and a.id in (v.output_a_id, v.output_b_id) for v in votes
    )


# --------------------------------------------------------------------------------------------
# main / argv
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv, expect",
    [
        (["render"], ("render", None)),
        (["judge"], ("judge", None)),
        (["judge", "--max", "120"], ("judge", 120)),
        (["judge", "--max", "0"], ("judge", 0)),
        (["render", "--max", "5"], ("render", None)),  # --max is judge-only; render ignores it
    ],
)
def test_main_dispatch(monkeypatch, argv, expect):
    calls = []
    monkeypatch.setattr(rcs, "phase_render", lambda: calls.append(("render", None)) or 0)
    monkeypatch.setattr(rcs, "phase_judge", lambda m: calls.append(("judge", m)) or 0)
    monkeypatch.setattr(sys, "argv", ["run_calibration_study.py", *argv])
    assert rcs.main() == 0
    assert calls == [expect]


@pytest.mark.parametrize("argv", [[], ["grid"], ["judge", "--max", "x"], ["judge", "--max"]])
def test_main_rejects_bad_argv(monkeypatch, argv):
    monkeypatch.setattr(rcs, "phase_render", lambda: pytest.fail("ran"))
    monkeypatch.setattr(rcs, "phase_judge", lambda m: pytest.fail("ran"))
    monkeypatch.setattr(sys, "argv", ["run_calibration_study.py", *argv])
    with pytest.raises(SystemExit) as ei:
        rcs.main()
    assert ei.value.code == 2
