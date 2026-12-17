"""Regression tests from the 2026-12-15 review of scripts/score_semantic.py.

Every subprocess, database session, render and VLM call is replaced by an in-process stand-in:
nothing here spawns a renderer, opens the study DB or reaches the network.
"""

from __future__ import annotations

import importlib
import signal
import subprocess

import pytest

import scripts.score_semantic as ss

# --------------------------------------------------------------------------- render guard


class _InterruptedProc:
    """A render that is still running when the parent's wait() is interrupted (Ctrl-C)."""

    pid = 4242

    def __init__(self):
        self.waits: list[float | None] = []

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if timeout is not None:
            raise KeyboardInterrupt
        return -signal.SIGKILL


def _record_killpg(monkeypatch):
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(ss.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(ss.os, "killpg", lambda pg, sig: killed.append((pg, sig)))
    return killed


def test_an_interrupted_render_kills_its_process_group(monkeypatch, tmp_path):
    # The render runs in its own session (start_new_session=True), so the terminal's Ctrl-C does
    # NOT reach it or its chromium: only the parent dies. Left alone, a wedged render (the very
    # case the timeout exists for) and its browser run on with no parent to kill them.
    monkeypatch.setattr(ss.config, "ASSET_DIR", str(tmp_path))
    proc = _InterruptedProc()
    monkeypatch.setattr(ss.subprocess, "Popen", lambda *a, **k: proc)
    killed = _record_killpg(monkeypatch)

    with pytest.raises(KeyboardInterrupt):
        ss._sheet_provider()(11)

    assert killed == [(4242, signal.SIGKILL)]
    assert proc.waits == [ss._RENDER_TIMEOUT_S, None]  # killed, then reaped


def test_a_render_that_finishes_is_not_killed(monkeypatch, tmp_path):
    # Positive control: a render that exits on its own is read, and nothing is killed.
    monkeypatch.setattr(ss.config, "ASSET_DIR", str(tmp_path))
    sheet = tmp_path / ss.contact_sheet_path(12, ss.CONDITION)
    sheet.parent.mkdir(parents=True, exist_ok=True)

    class _OkProc:
        pid = 77

        def wait(self, timeout=None):
            sheet.write_bytes(b"\x89PNG-rendered")
            return 0

    seen: dict = {}

    def _popen(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw
        return _OkProc()

    monkeypatch.setattr(ss.subprocess, "Popen", _popen)
    killed = _record_killpg(monkeypatch)

    assert ss._sheet_provider()(12) == b"\x89PNG-rendered"
    assert killed == []
    assert seen["argv"] == [ss.sys.executable, ss._RENDER_ONE, "12", "turntable"]
    assert seen["kw"] == {
        "start_new_session": True,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }


def test_a_wedged_render_is_killed_once_and_reported(monkeypatch, tmp_path):
    # The timeout path goes through the same cleanup: one kill of the group, one reap, and the
    # "wedged" error (not the TimeoutExpired) reaches evaluate_outputs.
    monkeypatch.setattr(ss.config, "ASSET_DIR", str(tmp_path))

    class _Wedged:
        pid = 5

        def __init__(self):
            self.waits = []

        def wait(self, timeout=None):
            self.waits.append(timeout)
            if timeout is not None:
                raise subprocess.TimeoutExpired("render", timeout)
            return -signal.SIGKILL

    proc = _Wedged()
    monkeypatch.setattr(ss.subprocess, "Popen", lambda *a, **k: proc)
    killed = _record_killpg(monkeypatch)

    with pytest.raises(RuntimeError, match=r"^render wedged \(> \d+s\) for output 9") as e:
        ss._sheet_provider()(9)
    assert e.value.__cause__ is None and e.value.__suppress_context__
    assert killed == [(5, signal.SIGKILL)]
    assert proc.waits == [ss._RENDER_TIMEOUT_S, None]


@pytest.fixture
def reload_with_timeout(monkeypatch):
    """Re-import the module under a given BIO3D_RENDER_TIMEOUT_S, restoring it afterwards."""

    def _reload(value):
        monkeypatch.setenv("BIO3D_RENDER_TIMEOUT_S", value)
        return importlib.reload(ss)

    yield _reload
    monkeypatch.delenv("BIO3D_RENDER_TIMEOUT_S", raising=False)
    importlib.reload(ss)


@pytest.mark.parametrize("value", ["0", "-5", "soon", ""])
def test_a_render_timeout_that_is_not_a_positive_integer_is_refused(value, reload_with_timeout):
    # A timeout of 0 or below made Popen.wait raise TimeoutExpired at once, so every uncached
    # output was killed as "wedged" and the run scored nothing but cached sheets.
    with pytest.raises(ValueError, match="BIO3D_RENDER_TIMEOUT_S"):
        reload_with_timeout(value)


@pytest.mark.parametrize(("value", "seconds"), [("1", 1), ("180", 180), (" 600 ", 600)])
def test_a_positive_render_timeout_is_used(value, seconds, reload_with_timeout):
    assert reload_with_timeout(value)._RENDER_TIMEOUT_S == seconds


# --------------------------------------------------------------------------- main()


class _FakeDB:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def run_main(monkeypatch):
    """Drive main() with the DB, renderer and VLM replaced. `bad` maps output_id -> error text
    that the fake evaluate_outputs reports for it, as the real one does in `failures`."""

    def _run(argv, *, work_ids, bad=None, mode="off"):
        bad = bad or {}
        db = _FakeDB()
        calls: list[dict] = []

        def _evaluate(db_, chunk, *, client, sheet_for, emit_flags):
            calls.append(
                {"ids": [w["output_id"] for w in chunk], "client": client, "flags": emit_flags}
            )
            failures = [
                {"output_id": w["output_id"], "error": bad[w["output_id"]]}
                for w in chunk
                if w["output_id"] in bad
            ]
            return {
                "scored": len(chunk) - len(failures),
                "errors": len(failures),
                "flagged": 0,
                "failures": failures,
            }

        monkeypatch.setattr(ss, "init_db", lambda: None)
        monkeypatch.setattr(ss, "SessionLocal", lambda: db)
        monkeypatch.setattr(
            ss,
            "enumerate_semantic_work",
            lambda _db, generators=None: [{"output_id": i, "taxon": "Zea"} for i in work_ids],
        )
        monkeypatch.setattr(ss, "evaluate_outputs", _evaluate)
        monkeypatch.setattr(ss, "_build_client", lambda: "CLIENT")
        monkeypatch.setattr(ss.config, "SEMANTIC_ADMISSIBILITY_MODE", mode)
        monkeypatch.setattr(ss.config, "DATABASE_URL", "sqlite:////tmp/copy-of-study.db")
        monkeypatch.setattr("sys.argv", ["score_semantic.py", "--apply", *argv])
        rc = ss.main()
        return rc, calls, db

    return _run


@pytest.mark.parametrize("limit", ["-1", "-3"])
def test_a_negative_limit_is_refused_before_anything_is_scored(limit, run_main, capsys):
    # `--limit -1` was truthy, so work[:-1] scored every output but the last: "at most N"
    # silently became "all but N".
    with pytest.raises(SystemExit) as e:
        run_main(["--limit", limit], work_ids=[1, 2, 3, 4, 5])
    assert e.value.code == 2
    assert "--limit" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "expected"),
    [([], [1, 2, 3, 4, 5]), (["--limit", "0"], [1, 2, 3, 4, 5]), (["--limit", "2"], [1, 2])],
)
def test_limit_zero_means_all_and_n_means_the_first_n(argv, expected, run_main):
    rc, calls, _ = run_main(argv, work_ids=[1, 2, 3, 4, 5])
    assert rc == 0
    assert [i for c in calls for i in c["ids"]] == expected


def test_each_failed_output_is_named_with_its_error(run_main, capsys):
    # evaluate_outputs records WHICH output failed and WHY in `failures`; the script printed only
    # "+1 err", so a run that ended with exit 1 gave no way to find the output or the cause.
    rc, _, _ = run_main(
        [], work_ids=[1, 2, 3], bad={2: "RuntimeError('render failed (exit 1) for output 2')"}
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "output 2: RuntimeError('render failed (exit 1) for output 2')" in err
    assert "output 1" not in err and "output 3" not in err


def test_a_clean_run_reports_no_failures(run_main, capsys):
    rc, _, db = run_main([], work_ids=[1, 2, 3])
    out = capsys.readouterr()
    assert rc == 0
    assert db.commits == 1
    assert "failed" not in out.err
    assert out.out.splitlines()[-1] == "{'mode': 'off', 'scored': 3, 'errors': 0, 'flagged': 0}"


def test_work_is_scored_in_chunks_with_a_commit_after_each(run_main, capsys):
    ids = list(range(1, 2 * ss._CHUNK + 4))  # two full chunks and a partial one
    rc, calls, db = run_main([], work_ids=ids, mode="advisory")
    assert rc == 0
    assert [c["ids"] for c in calls] == [ids[:25], ids[25:50], ids[50:]]
    assert {(c["client"], c["flags"]) for c in calls} == {("CLIENT", True)}
    assert db.commits == 3
    lines = capsys.readouterr().out.splitlines()
    assert "chunk 3: +3 scored, +0 err (cum 53/53)" in lines


@pytest.mark.parametrize("mode", ["off", "gate"])
def test_flags_are_emitted_only_in_advisory_mode(mode, run_main):
    _, calls, _ = run_main([], work_ids=[1], mode=mode)
    assert [c["flags"] for c in calls] == [False]


def test_no_work_scores_nothing_and_exits_0(run_main, capsys):
    rc, calls, db = run_main([], work_ids=[])
    assert (rc, calls, db.commits) == (0, [], 0)
    assert capsys.readouterr().out.splitlines()[-1] == (
        "{'mode': 'off', 'scored': 0, 'errors': 0, 'flagged': 0}"
    )


def test_generator_filter_reaches_the_work_query(monkeypatch):
    seen = {}

    def _enum(_db, generators=None):
        seen["generators"] = generators
        return []

    monkeypatch.setattr(ss, "enumerate_semantic_work", _enum)
    monkeypatch.setattr("sys.argv", ["x", "--apply", "--generator", "a", "--generator", "é"])
    monkeypatch.setattr(ss, "init_db", lambda: None)
    monkeypatch.setattr(ss, "SessionLocal", _FakeDB)
    monkeypatch.setattr(ss, "_build_client", lambda: None)
    monkeypatch.setattr(ss.config, "DATABASE_URL", "sqlite:////tmp/copy.db")
    assert ss.main() == 0
    assert seen["generators"] == ["a", "é"]


def test_build_client_is_the_shared_anthropic_client(monkeypatch):
    # The timeout + retries live in app.llm.anthropic_client; the script must not build its own.
    sentinel = object()
    monkeypatch.setattr(ss, "anthropic_client", lambda: sentinel)
    assert ss._build_client() is sentinel
