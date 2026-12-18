"""Regressions from the 2026-12-15 correctness review of scripts/judge_vlm.py.

Each test was seen failing on the unfixed module and sits beside a positive control showing
the valid path still works. Nothing here reaches the network, a browser or a GPU: the VLM is a
stub `judge_fn` or a strict Message-Batches fake, the renderer a stub `capture_multi`.
"""

from __future__ import annotations

import base64
import io
import os
import sys

import pytest
from PIL import Image

import scripts.judge_vlm as jv
from app import config
from app.database import SessionLocal, init_db
from app.judge_render import contact_sheet_path
from app.models import CalibrationPair, JudgeVote, ModelOutput
from tests._judge_vlm_fixtures import StrictBatches, key, seed_task


def setup_module(_m):
    init_db()


def _no_sleep(*_a):
    return None


def _task_votes(db, task_id):
    return db.query(JudgeVote).filter_by(task_id=task_id).all()


# ---- 1. run_batch_api queued the same ordered comparison more than once ----------------------
# enumerate_work emits a calibration pair's multi4 row AND the same row from the grid (its
# docstring says so: only calibration_only leaves it un-duplicated). run_batch dedupes by adding
# each written key to its resume set; run_batch_api checked the resume set but never added the
# rows it queued, so the duplicate went into the batch.


def _grid_plus_calibration_work(db):
    task, outs, _g, crit = seed_task(db, ["a", "b", "c"], active=True)
    a, b = outs[0], outs[1]
    cp = CalibrationPair(task_id=task.id, output_a_id=a, output_b_id=b, criterion_id=crit.id)
    db.add(cp)
    db.commit()
    work = [w for w in jv.enumerate_work(db, criteria_slugs=["overall"]) if w["task_id"] == task.id]
    # Leave nothing for other files' full-grid runs to walk: the list is built.
    task.active = False
    db.delete(cp)
    db.commit()
    return task, work


def test_run_batch_api_one_batch_has_no_repeated_custom_id():
    with SessionLocal() as db:
        task, work = _grid_plus_calibration_work(db)
        distinct = {key(w) for w in work}
        assert len(work) == 12 and len(distinct) == 10  # 6 grid + 6 ladder, 2 rows shared

        fake = StrictBatches()
        res = jv.run_batch_api(
            db, sheet_b64=lambda o, c: "QQ==", batches_client=fake, work=work, sleep_fn=_no_sleep
        )
        # The 2 repeats count as skipped, as run_batch counts them.
        assert res == {"written": 10, "skipped": 2, "errors": 0}
        votes = _task_votes(db, task.id)
        assert sorted((v.swap_group, v.output_a_id, v.output_b_id) for v in votes) == sorted(
            distinct
        )


def test_run_batch_api_writes_one_vote_per_ordered_comparison_across_chunks():
    with SessionLocal() as db:
        task, work = _grid_plus_calibration_work(db)
        fake = StrictBatches()
        res = jv.run_batch_api(
            db,
            sheet_b64=lambda o, c: "QQ==",
            batches_client=fake,
            work=work,
            chunk_size=1,
            sleep_fn=_no_sleep,
        )
        keys = [(v.swap_group, v.output_a_id, v.output_b_id) for v in _task_votes(db, task.id)]
        assert len(keys) == len(set(keys)) == 10
        assert res["written"] == 10 and len(fake.batches) == 10


def test_run_batch_api_max_votes_counts_distinct_comparisons():
    with SessionLocal() as db:
        task, work = _grid_plus_calibration_work(db)
        # Put the shared multi4 row first and again second: the cap of 2 must buy 2 votes.
        dup = next(w for w in work if w["condition"] == "multi4")
        rows = [dup, dict(dup)] + [w for w in work if key(w) != key(dup)]
        res = jv.run_batch_api(
            db,
            sheet_b64=lambda o, c: "QQ==",
            batches_client=StrictBatches(),
            work=rows,
            max_votes=2,
            sleep_fn=_no_sleep,
        )
        assert res["written"] == 2 and len(_task_votes(db, task.id)) == 2


def test_run_batch_sync_path_already_dedupes_the_same_work():
    """Positive control: the synchronous path writes the same 10 distinct votes."""
    with SessionLocal() as db:
        task, work = _grid_plus_calibration_work(db)
        res = jv.run_batch(
            db, judge_fn=lambda *a: ("b", "r"), sheet_b64=lambda o, c: "QQ==", work=work
        )
        assert res == {"written": 10, "skipped": 2, "errors": 0}
        assert len(_task_votes(db, task.id)) == 10


# ---- 2. enumerate_sample walked a repeated task id twice -------------------------------------


def test_enumerate_sample_repeated_task_id_adds_no_rows():
    with SessionLocal() as db:
        task, *_ = seed_task(db, ["a", "b", "c", "d"])
        once = jv.enumerate_sample(db, [task.id], per_output_k=2)
        assert once  # positive control: the single listing yields pairs
        assert jv.enumerate_sample(db, [task.id, task.id], per_output_k=2) == once


def test_enumerate_sample_keeps_distinct_tasks_in_order():
    with SessionLocal() as db:
        t1, *_ = seed_task(db, ["a", "b"])
        t2, *_ = seed_task(db, ["a", "b"])
        rows = jv.enumerate_sample(db, [t2.id, t1.id, t2.id])
        assert [r["task_id"] for r in rows] == [t2.id, t2.id, t1.id, t1.id]


# ---- 3. run_batch_api: one bad work row aborted the run ---------------------------------------


def test_run_batch_api_missing_task_is_that_rows_error_not_the_runs():
    with SessionLocal() as db:
        task, outs, _g, crit = seed_task(db, ["a", "b"])
        good = jv.enumerate_sample(db, [task.id])
        assert len(good) == 2
        bad = {**good[0], "task_id": 10**9, "swap_group": "f" * 16}
        res = jv.run_batch_api(
            db,
            sheet_b64=lambda o, c: "QQ==",
            batches_client=StrictBatches(),
            work=[bad, *good],
            sleep_fn=_no_sleep,
        )
        assert res == {"written": 2, "skipped": 0, "errors": 1}
        assert len(_task_votes(db, task.id)) == 2


def test_run_batch_missing_task_is_that_rows_error_too():
    """Positive control: the synchronous path already scoped it to the row."""
    with SessionLocal() as db:
        task, *_ = seed_task(db, ["a", "b"])
        good = jv.enumerate_sample(db, [task.id])
        bad = {**good[0], "task_id": 10**9, "swap_group": "e" * 16}
        res = jv.run_batch(
            db, judge_fn=lambda *a: ("a", "r"), sheet_b64=lambda o, c: "QQ==", work=[bad, *good]
        )
        assert res == {"written": 2, "skipped": 0, "errors": 1}


# ---- 4. a non-positive chunk_size silently judged nothing ------------------------------------


@pytest.mark.parametrize("size", [0, -1, -100])
def test_run_batch_api_refuses_a_non_positive_chunk_size(size):
    with SessionLocal() as db:
        task, *_ = seed_task(db, ["a", "b"])
        fake = StrictBatches()
        with pytest.raises(ValueError, match="chunk_size"):
            jv.run_batch_api(
                db,
                sheet_b64=lambda o, c: "QQ==",
                batches_client=fake,
                work=jv.enumerate_sample(db, [task.id]),
                chunk_size=size,
                sleep_fn=_no_sleep,
            )
        assert fake.batches == [] and _task_votes(db, task.id) == []


def test_chunks_of_one_still_cover_everything():
    assert list(jv._chunks([1, 2, 3], 1)) == [[1], [2], [3]]
    assert list(jv._chunks([], 5)) == []


# ---- 5. a failed re-render read the stale sheet left on disk ---------------------------------


def _png(color=(200, 10, 10)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def asset_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    (tmp_path / "renders").mkdir()
    return tmp_path


def _output(db):
    _t, outs, *_ = seed_task(db, ["a"])
    return db.get(ModelOutput, outs[0])


def test_sheet_factory_refuses_a_stale_sheet_when_the_rerender_fails(asset_dir):
    with SessionLocal() as db:
        out = _output(db)
        sheet = asset_dir / contact_sheet_path(out.id, "multi4")
        sheet.write_bytes(b"STALE-SHEET")  # an earlier picture of a mesh since rewritten
        glb = asset_dir / out.asset_path
        glb.parent.mkdir(parents=True)
        glb.write_bytes(b"glb")
        os.utime(sheet, ns=(1, 1))  # older than the mesh → not current → re-render

        def capture(_glb, _az, _el):
            raise RuntimeError("browser crashed")

        factory = jv._real_sheet_b64_factory(db, capture)
        with pytest.raises(RuntimeError, match=r"render failed for output .*browser crashed"):
            factory(out.id, "multi4")


def test_sheet_factory_refuses_a_sheet_whose_mesh_is_gone(asset_dir):
    with SessionLocal() as db:
        out = _output(db)
        (asset_dir / contact_sheet_path(out.id, "multi4")).write_bytes(b"STALE-SHEET")

        def capture(glb, _az, _el):
            raise FileNotFoundError(glb)

        with pytest.raises(RuntimeError, match="FileNotFoundError"):
            jv._real_sheet_b64_factory(db, capture)(out.id, "multi4")


def test_sheet_factory_returns_a_fresh_render(asset_dir):
    with SessionLocal() as db:
        out = _output(db)
        glb = asset_dir / out.asset_path
        glb.parent.mkdir(parents=True)
        glb.write_bytes(b"glb")
        calls = []

        def capture(path, az, el):
            calls.append(path)
            return [_png() for _ in az]

        b64 = jv._real_sheet_b64_factory(db, capture)(out.id, "multi4")
        png = base64.b64decode(b64)
        assert png == (asset_dir / contact_sheet_path(out.id, "multi4")).read_bytes()
        assert Image.open(io.BytesIO(png)).size == (8, 8)  # 2x2 tiles of 4px
        assert calls == [str(glb)]


def test_sheet_factory_reuses_a_current_cached_sheet(asset_dir):
    with SessionLocal() as db:
        out = _output(db)
        glb = asset_dir / out.asset_path
        glb.parent.mkdir(parents=True)
        glb.write_bytes(b"glb")
        os.utime(glb, ns=(1, 1))
        sheet = asset_dir / contact_sheet_path(out.id, "single")
        sheet.write_bytes(b"CURRENT")

        def capture(*_a):
            raise AssertionError("a current sheet must not be re-rendered")

        b64 = jv._real_sheet_b64_factory(db, capture)(out.id, "single")
        assert base64.b64decode(b64) == b"CURRENT"


def test_sheet_factory_names_a_render_that_wrote_nothing(asset_dir, monkeypatch):
    """No failure recorded, yet no sheet on disk: still an error naming the output."""
    with SessionLocal() as db:
        out = _output(db)
        monkeypatch.setattr(
            jv.judge_render,
            "render_contact_sheets",
            lambda *a, **k: {"rendered": 0, "errors": 0, "failures": []},
        )
        with pytest.raises(RuntimeError, match=f"output {out.id} .*no sheet written"):
            jv._real_sheet_b64_factory(db, None)(out.id, "multi4")


# ---- 6. --dry-run without --sample spent money ------------------------------------------------


@pytest.fixture
def no_paid_calls(monkeypatch):
    """Fail the test if main() builds the paid client or the browser."""
    import app.llm
    import scripts.judge_capture

    def boom(*_a, **_k):
        raise AssertionError("main() built a paid client / browser")

    monkeypatch.setattr(app.llm, "anthropic_client", boom)
    monkeypatch.setattr(scripts.judge_capture, "browser_capture_multi_factory", boom)


def test_dry_run_without_sample_is_refused_before_any_paid_call(monkeypatch, no_paid_calls, capsys):
    monkeypatch.setattr(sys, "argv", ["judge_vlm.py", "--dry-run"])
    with pytest.raises(SystemExit) as ei:
        jv.main()
    assert ei.value.code == 2
    assert "--dry-run" in capsys.readouterr().err


def test_dry_run_with_sample_counts_distinct_uncovered_calls(monkeypatch, no_paid_calls, capsys):
    with SessionLocal() as db:
        task, *_ = seed_task(db, ["a", "b", "c"])
    argv = ["judge_vlm.py", "--sample", "--dry-run", f"--tasks={task.id},{task.id}"]
    monkeypatch.setattr(sys, "argv", argv + ["--per-output-k=1"])
    assert jv.main() == 0
    out = capsys.readouterr().out
    # n=3, k=1: the ring 0-1, 1-2, 2-0 → 3 pairs / 6 rows, once, however often the id is listed.
    assert "→ 3 pairs / 6 ordered rows; 6 uncovered" in out
