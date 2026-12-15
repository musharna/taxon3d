"""Error-reporting audit (2026-12-15): every raise and error path reachable from the public
entry points — right exception type, a message that names the bad input, nothing swallowed.

Test-only: no source module is edited. A real bug is kept as a strict xfail whose reason is
the one-line defect; each test carries a positive control proving the same harness passes on
the valid path, so an xfail cannot be "passing" for a harness reason. Subprocess, Blender,
network and paid APIs are all mocked; nothing here leaves the process.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

from tests import _service_db as sdb

# ---------------------------------------------------------------------------------------------
# scripts/: batch CLIs whose per-item failures are logged and counted, then exit 0
# ---------------------------------------------------------------------------------------------


def _blender_main(monkeypatch, tmp_path, register_output):
    """Run scripts/generate_blender.main() with Blender, the DB and register_output faked.

    Blender is replaced by a subprocess.run that writes a GLB at the path the script passes
    after `--`, so main() reaches ingest for each of two seeds."""
    from scripts import generate_blender as gb

    db = sdb.new_db()
    sdb.task(db, sdb.cat(db, "plants"), gb.TOMATO_TITLE)
    db.commit()
    blender = tmp_path / "blender"
    blender.write_text("")
    calls = []

    def fake_run(cmd, check, timeout):
        calls.append(cmd)
        Path(cmd[cmd.index("--") + 1]).write_bytes(b"glTF")
        return subprocess.CompletedProcess(cmd, 0)

    import app.database

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(app.database, "SessionLocal", lambda: db)
    monkeypatch.setattr(gb.ingest, "register_output", register_output)
    monkeypatch.setattr(sys, "argv", ["gb", "--blender", str(blender), "--no-score", "-n", "2"])
    try:
        return gb.main(), calls
    finally:
        sdb.close_db(db)


def test_generate_blender_main_succeeds_when_ingest_succeeds(monkeypatch, tmp_path, capsys):
    """Positive control for the xfail below: same harness, register_output works → exit 0."""
    from app.models import ModelOutput

    def ok(db, **kw):
        o = ModelOutput(task_id=kw["task_id"], generator_id=None, asset_path=f"x/{kw['title']}")
        return o, True

    rc, calls = _blender_main(monkeypatch, tmp_path, ok)
    out = capsys.readouterr().out
    assert rc == 0
    assert len(calls) == 2
    assert "{'hosted': 2, 'skipped': 0, 'errors': 0, 'by_variant': {'tomato': 2}}" in out


@pytest.mark.xfail(
    strict=True,
    reason="generate_blender.main() exits 0 when every ingest raised (hosted=0, errors=N)",
)
def test_generate_blender_main_exits_nonzero_when_every_asset_fails(
    monkeypatch, tmp_path, capsys
):
    def boom(db, **kw):
        raise ValueError(f"bad glb {kw['title']}")

    rc, calls = _blender_main(monkeypatch, tmp_path, boom)
    out = capsys.readouterr().out
    # The failures are counted and printed, naming each asset (this part works)...
    assert len(calls) == 2
    assert "  error tomato_0: bad glb tomato_0\n" in out
    assert "  error tomato_1: bad glb tomato_1\n" in out
    assert "{'hosted': 0, 'skipped': 0, 'errors': 2, 'by_variant': {}}" in out
    # ...but the process reports success, so cron / `&&` chains / CI see a green run.
    assert rc == 1


def _fetch_benchmarks_main(monkeypatch, tmp_path, urlopen):
    from scripts import fetch_benchmarks as fb

    monkeypatch.setattr(fb, "ASSETS", tmp_path / "assets")
    monkeypatch.setattr(fb, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(fb.urllib.request, "urlopen", urlopen)
    return fb.main(), fb


class _Resp:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.body


def test_fetch_benchmarks_main_records_a_fetched_entry(monkeypatch, tmp_path):
    """Positive control: a successful (mocked) fetch writes the PDB and a manifest entry."""
    rc, fb = _fetch_benchmarks_main(monkeypatch, tmp_path, lambda url, timeout: _Resp(b"ATOM"))
    assert rc == 0
    assert (tmp_path / "assets" / "1ubq.pdb").read_bytes() == b"ATOM"
    assert '"file": "assets/1ubq.pdb"' in (tmp_path / "manifest.json").read_text()


@pytest.mark.xfail(
    strict=True,
    reason="fetch_benchmarks.main() exits 0 when every download failed and nothing was fetched",
)
def test_fetch_benchmarks_main_exits_nonzero_when_every_fetch_fails(
    monkeypatch, tmp_path, capsys
):
    def refused(url, timeout):
        raise OSError("connection refused")

    rc, _fb = _fetch_benchmarks_main(monkeypatch, tmp_path, refused)
    err = capsys.readouterr().err
    assert err == "  ! failed https://files.rcsb.org/download/1UBQ.pdb: connection refused\n"
    assert (tmp_path / "manifest.json").read_text() == "[]\n"
    assert rc == 1


def _batch_world():
    """A private DB with one task, one criterion and two outputs; one ordered work item."""
    db = sdb.new_db()
    t = sdb.task(db, sdb.cat(db, "plants"), "jb-errors")
    c = sdb.crit(db, "overall")
    o1 = sdb.out(db, t, sdb.gen(db, "ga"))
    o2 = sdb.out(db, t, sdb.gen(db, "gb"))
    db.commit()
    item = {
        "task_id": t.id,
        "criterion_id": c.id,
        "output_a_id": o1.id,
        "output_b_id": o2.id,
        "condition": "multi4",
        "swap_group": "0123456789abcdef",
    }
    return db, item


class _Batches:
    """Message Batches fake: create → id, retrieve → ended, results → one body per request."""

    def __init__(self, body):
        self.body = body
        self.reqs = []

    def create(self, requests):
        self.reqs = list(requests)
        return types.SimpleNamespace(id="batch_1")

    def retrieve(self, batch_id):
        return types.SimpleNamespace(id=batch_id, processing_status="ended")

    def results(self, batch_id):
        for r in self.reqs:
            yield types.SimpleNamespace(custom_id=r["custom_id"], result=self.body)


def test_run_batch_api_names_the_request_when_its_verdict_is_unparseable(capsys):
    """Positive control for the xfail below: a succeeded result whose verdict cannot be parsed
    is reported on stderr with its custom_id and the reason."""
    import scripts.judge_vlm as jv

    db, item = _batch_world()
    msg = types.SimpleNamespace(content=[])  # no record_verdict block
    body = types.SimpleNamespace(type="succeeded", message=msg)
    try:
        res = jv.run_batch_api(
            db, sheet_b64=lambda o, c: "QQ==", batches_client=_Batches(body), work=[item]
        )
    finally:
        sdb.close_db(db)
    cid = f"0123456789abcdef-{item['output_a_id']}-{item['output_b_id']}"
    assert res == {"written": 0, "skipped": 0, "errors": 1}
    assert capsys.readouterr().err == (
        f"verdict parse error on {cid}: no record_verdict tool_use block in response\n"
    )


@pytest.mark.xfail(
    strict=True,
    reason="judge_vlm.run_batch_api counts an errored batch result but never reports which "
    "request failed or why",
)
def test_run_batch_api_names_the_request_when_its_result_errored(capsys):
    import scripts.judge_vlm as jv

    db, item = _batch_world()
    err = types.SimpleNamespace(type="invalid_request_error", message="image too large")
    body = types.SimpleNamespace(type="errored", error=err)
    try:
        res = jv.run_batch_api(
            db, sheet_b64=lambda o, c: "QQ==", batches_client=_Batches(body), work=[item]
        )
    finally:
        sdb.close_db(db)
    cid = f"0123456789abcdef-{item['output_a_id']}-{item['output_b_id']}"
    assert res == {"written": 0, "skipped": 0, "errors": 1}
    stderr = capsys.readouterr().err
    assert cid in stderr
    assert "errored" in stderr


def _backup_main(monkeypatch, tmp_path, *, remote_size):
    """Run scripts/backup_to_r2.main() against a fake boto3 whose head_object reports
    `remote_size` bytes for the uploaded key."""
    from scripts import backup_to_r2 as b

    db = tmp_path / "arena.20261215.db"
    db.write_bytes(b"x" * 10)
    calls = []

    class S3:
        def upload_file(self, src, bucket, key, ExtraArgs):  # noqa: N803 — boto3's spelling
            calls.append(("upload", key))

        def head_object(self, Bucket, Key):  # noqa: N803
            return {"ContentLength": remote_size}

        def list_objects_v2(self, Bucket, Prefix):  # noqa: N803
            return {"Contents": []}

        def delete_object(self, Bucket, Key):  # noqa: N803
            calls.append(("delete", Key))

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda *a, **k: S3()))
    for k, v in {
        "BACKUP_S3_ENDPOINT": "https://r2.invalid",
        "BACKUP_S3_BUCKET": "bkt",
        "AWS_ACCESS_KEY_ID": "id",
        "AWS_SECRET_ACCESS_KEY": "secret",
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sys, "argv", ["b", str(db)])
    return b.main, calls


def test_backup_main_uploads_when_sizes_match(monkeypatch, tmp_path):
    """Positive control: the remote size matches → exit 0, one upload of the prefixed key."""
    main, calls = _backup_main(monkeypatch, tmp_path, remote_size=10)
    assert main() == 0
    assert calls == [("upload", "prod-db/arena.20261215.db")]


def test_backup_main_names_the_missing_secret(monkeypatch, tmp_path):
    main, _calls = _backup_main(monkeypatch, tmp_path, remote_size=10)
    monkeypatch.delenv("BACKUP_S3_BUCKET")
    with pytest.raises(SystemExit) as ei:
        main()
    assert ei.value.code == "BACKUP_S3_BUCKET is not set"


@pytest.mark.xfail(
    strict=True,
    reason="backup_to_r2 size-mismatch exit names neither the object key nor the two sizes",
)
def test_backup_main_size_mismatch_names_the_key_and_sizes(monkeypatch, tmp_path):
    main, calls = _backup_main(monkeypatch, tmp_path, remote_size=7)
    with pytest.raises(SystemExit) as ei:
        main()
    assert calls == [("upload", "prod-db/arena.20261215.db")]
    msg = str(ei.value.code)
    assert msg.startswith("uploaded size differs")  # the failure itself is loud...
    assert "prod-db/arena.20261215.db" in msg  # ...but which object, and by how much?
    assert "7" in msg and "10" in msg
