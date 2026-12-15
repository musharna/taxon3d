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
def test_generate_blender_main_exits_nonzero_when_every_asset_fails(monkeypatch, tmp_path, capsys):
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
def test_fetch_benchmarks_main_exits_nonzero_when_every_fetch_fails(monkeypatch, tmp_path, capsys):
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


# ---------------------------------------------------------------------------------------------
# app/ service layer
# ---------------------------------------------------------------------------------------------


def _scored_recon_world():
    """One recon-benchmark output with a promoted, good Metric row."""
    from tests import _recon_db as rdb

    db = sdb.new_db()
    t = sdb.task(db, sdb.cat(db, "plants"))
    rdb.recon(db, t, "zea_mays")
    o = sdb.out(db, t, sdb.gen(db, "trellis-fal"), asset_format="glb", asset_path="o/1.glb")
    rdb.metric(db, o, status="ok", chamfer=0.012, fscore=0.8)
    db.commit()
    return db


def test_recon_rescore_all_stores_a_card_when_scoring_is_enabled(monkeypatch):
    """Positive control: the same world rescored by a working scorer stays ok, new values."""
    from app import recon_service
    from app.models import Metric
    from tests._recon_db import FakeStorage

    db = _scored_recon_world()
    monkeypatch.setattr(recon_service, "get_storage", lambda: FakeStorage({"o/1.glb": b"g"}))
    card = {"metrics": {"chamfer": 0.02, "fscore_at_tau": 0.7, "params": {}}}
    try:
        res = recon_service.rescore_all(db, scorer=lambda glb, slug: card)
        m = db.query(Metric).one()
        assert res == {"outputs": 1, "scored": 1, "errors": 0, "skipped": 0}
        assert (m.status, m.chamfer, m.fscore) == ("ok", 0.02, 0.7)
    finally:
        sdb.close_db(db)


@pytest.mark.xfail(
    strict=True,
    reason="recon_service.score_and_store swallows ScoringDisabled, so /admin/rescore on a "
    "public instance overwrites every promoted ok Metric with status=error",
)
def test_recon_rescore_all_on_a_scoring_disabled_instance_refuses_and_keeps_scores(
    monkeypatch,
):
    from app import config, recon_service
    from app.models import Metric
    from tests._recon_db import FakeStorage

    db = _scored_recon_world()
    monkeypatch.setattr(config, "SCORING_ENABLED", False)
    monkeypatch.setattr(recon_service, "get_storage", lambda: FakeStorage({"o/1.glb": b"g"}))
    try:
        # The default scorer itself refuses loudly (this part works)...
        with pytest.raises(recon_service.ScoringDisabled) as ei:
            recon_service._default_scorer(b"g", "zea_mays")
        assert str(ei.value) == "scoring disabled on this instance (empty RECON_SCORER_URL)"
        # ...but the batch catches the refusal and writes it over the good row.
        try:
            recon_service.rescore_all(db)
        except recon_service.ScoringDisabled:
            pass
        m = db.query(Metric).one()
        assert (m.status, m.chamfer, m.detail) == ("ok", 0.012, None)
    finally:
        sdb.close_db(db)


@pytest.mark.xfail(
    strict=True,
    reason="structure_service.score_and_store swallows ScoringDisabled, so /admin/rescore on a "
    "public instance flips every scored OrganMetric to error and nulls its fidelity",
)
def test_structure_rescore_all_on_a_scoring_disabled_instance_keeps_scores(monkeypatch):
    from app import config, structure_service
    from app.models import OrganMetric
    from tests import _recon_db as rdb

    db = sdb.new_db()
    t = sdb.task(db, sdb.cat(db, "plants"))
    rdb.recon(db, t, "zea_mays")
    o = sdb.out(
        db, t, sdb.gen(db, "lpy"), asset_format="glb", asset_path="o/1.glb", source="procedural:lpy"
    )
    rdb.organ(
        db, o, status="scored", botanical_fidelity=0.9, attributes="{}", species_slug="zea_mays"
    )
    db.commit()
    monkeypatch.setattr(config, "SCORING_ENABLED", False)
    monkeypatch.setattr(structure_service, "get_storage", lambda: rdb.FakeStorage())
    try:
        with pytest.raises(structure_service.ScoringDisabled):
            structure_service._default_scorer({})
        try:
            structure_service.rescore_all(db)
        except structure_service.ScoringDisabled:
            pass
        m = db.query(OrganMetric).one()
        assert (m.status, m.botanical_fidelity) == ("scored", 0.9)
    finally:
        sdb.close_db(db)


@pytest.mark.parametrize("fit", ["bradley_terry", "significance_matrix"])
def test_ranking_names_unknown_match_ids_when_players_is_nonempty(fit):
    """Positive control for the xfail below: the documented ValueError, ids named."""
    from app import ranking

    with pytest.raises(ValueError) as ei:
        getattr(ranking, fit)([1], [(1, 2)], bootstrap=5)
    assert str(ei.value) == "matches reference ids not in players: [2]"


@pytest.mark.xfail(
    strict=True,
    reason="ranking._fit_strengths returns {} for empty players before checking that matches "
    "name only known ids, so a vote log of unknown ids fits to an empty board",
)
@pytest.mark.parametrize("fit", ["bradley_terry", "significance_matrix"])
def test_ranking_names_unknown_match_ids_when_players_is_empty(fit):
    from app import ranking

    with pytest.raises(ValueError) as ei:
        getattr(ranking, fit)([], [(1, 2), (2, 1)], bootstrap=5)
    assert str(ei.value) == "matches reference ids not in players: [1, 2]"


def _judge_world(monkeypatch):
    from app import config

    monkeypatch.setattr(config, "BT_BOOTSTRAP", 0)
    db = sdb.new_db()
    t = sdb.task(db, sdb.cat(db, "plants"))
    c = sdb.crit(db)
    a, b = sdb.out(db, t, sdb.gen(db, "ga")), sdb.out(db, t, sdb.gen(db, "gb"))
    sdb.judge_vote(db, a, b, c, "a", view="multi4")
    db.commit()
    return db


@pytest.mark.xfail(
    strict=True,
    reason="service.recompute_judge_all (/admin/recompute_judge) accepts any view_condition, "
    "reports ok and writes a judge board of 0-game rows under the typo",
)
def test_recompute_judge_all_rejects_an_unknown_view_condition(monkeypatch):
    from app import service
    from app.models import JudgeRating

    db = _judge_world(monkeypatch)
    try:
        # Positive control: the real condition fits the one vote.
        ok = service.recompute_judge_all(db, view_condition="multi4")
        assert ok == {"status": "ok", "view_condition": "multi4", "criteria": 1}
        games = sorted(r.n_games for r in db.query(JudgeRating).filter_by(view_condition="multi4"))
        assert games == [1, 1]
        with pytest.raises(ValueError) as ei:
            service.recompute_judge_all(db, view_condition="mutli4")
        assert "mutli4" in str(ei.value)
        assert db.query(JudgeRating).filter_by(view_condition="mutli4").count() == 0
    finally:
        sdb.close_db(db)


@pytest.mark.xfail(
    strict=True,
    reason="integrity.verify_captcha posts an unrecognised BIO3D_CAPTCHA_PROVIDER "
    "(e.g. 'recaptcha') to Turnstile instead of failing loud naming the provider",
)
def test_verify_captcha_rejects_an_unknown_provider(monkeypatch):
    from app import config, integrity

    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", True)
    monkeypatch.setattr(config, "CAPTCHA_SECRET", "s")
    seen = []

    def post(url, data):
        seen.append(url)
        return {"success": True}

    # Positive control: a known provider reaches its own endpoint.
    monkeypatch.setattr(config, "CAPTCHA_PROVIDER", "hcaptcha")
    assert integrity.verify_captcha("tok", _post=post) is True
    assert seen == ["https://api.hcaptcha.com/siteverify"]
    monkeypatch.setattr(config, "CAPTCHA_PROVIDER", "recaptcha")
    with pytest.raises(ValueError) as ei:
        integrity.verify_captcha("tok", _post=post)
    assert "recaptcha" in str(ei.value)
    assert seen == ["https://api.hcaptcha.com/siteverify"]


def _import_config(tmp_path, **env):
    """Import app.config in a fresh interpreter (its env is read at import) → (rc, stderr)."""
    import os

    base = {k: v for k, v in os.environ.items() if not k.startswith("BIO3D_")}
    base.update(BIO3D_DATA_DIR=str(tmp_path), BIO3D_ADMIN_TOKEN="test-token", **env)
    r = subprocess.run(
        [sys.executable, "-c", "import app.config"],
        cwd=Path(__file__).resolve().parent.parent,
        env=base,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return r.returncode, r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""


def test_config_names_the_variable_for_a_bad_enum_setting(tmp_path):
    """Positive control: the enum settings already fail loud naming their variable, and a
    well-formed numeric setting imports cleanly."""
    assert _import_config(tmp_path, BIO3D_BT_BOOTSTRAP="200") == (0, "")
    rc, last = _import_config(tmp_path, BIO3D_SEMANTIC_ADMISSIBILITY_MODE="gte")
    assert rc == 1
    assert last == (
        "ValueError: BIO3D_SEMANTIC_ADMISSIBILITY_MODE must be one of off|advisory|gate, got 'gte'"
    )


@pytest.mark.xfail(
    strict=True,
    reason="app/config.py parses ~15 numeric env vars with bare int()/float(): a malformed "
    "value stops boot with an error that never names the variable",
)
def test_config_names_the_variable_for_a_malformed_number(tmp_path):
    rc, last = _import_config(tmp_path, BIO3D_BT_BOOTSTRAP="200x")
    assert rc == 1
    assert last.startswith("ValueError: ")
    assert "BIO3D_BT_BOOTSTRAP" in last


def test_load_env_file_names_the_file_for_an_unsafe_key(tmp_path):
    """Positive control: an unsafe .env is refused with its path in the message."""
    from app.envfile import UnsafeEnvFile, load_env_file

    (tmp_path / ".env").write_text("BIO3D_DATABASE_URL=sqlite:///x.db\n", encoding="utf-8")
    with pytest.raises(UnsafeEnvFile) as ei:
        load_env_file(tmp_path, environ={})
    assert str(ei.value).startswith(f"{tmp_path / '.env'} sets ['BIO3D_DATABASE_URL']")


@pytest.mark.xfail(
    strict=True,
    reason="envfile.load_env_file lets a bare UnicodeDecodeError escape for a non-UTF-8 .env "
    "(PowerShell writes UTF-16), naming neither the file nor the encoding needed",
)
def test_load_env_file_names_the_file_when_it_is_not_utf8(tmp_path):
    from app.envfile import load_env_file

    (tmp_path / ".env").write_bytes("OPENROUTER_API_KEY=sk-1\n".encode("utf-16"))
    with pytest.raises(ValueError) as ei:
        load_env_file(tmp_path, environ={})
    assert str(tmp_path / ".env") in str(ei.value)
    assert not isinstance(ei.value, UnicodeDecodeError)


def _dangling_vote_world():
    """Two decided votes; the second names an output deleted under foreign_keys=OFF."""
    from sqlalchemy import delete

    from app.models import ModelOutput

    db = sdb.new_db()
    t = sdb.task(db, sdb.cat(db, "plants"))
    c = sdb.crit(db)
    a, b, x = (sdb.out(db, t, sdb.gen(db, s)) for s in ("ga", "gb", "gx"))
    sdb.vote(db, a, b, c, "a")
    sdb.vote(db, a, x, c, "a")
    db.commit()
    sdb.fk_off(db)
    db.execute(delete(ModelOutput).where(ModelOutput.id == x.id))
    db.commit()
    return db, (a.id, b.id)


@pytest.mark.xfail(
    strict=True,
    reason="dataset.build_preference_records (/api/export.json) dies with a bare AttributeError "
    "on a vote whose output row is gone, where every board skips it",
)
def test_export_records_skip_a_dangling_comparison():
    from app import dataset, service

    db, (a, b) = _dangling_vote_world()
    try:
        # Positive control: the leaderboard scan over the same rows skips the dangling vote.
        assert service._matches_for_scope(db, 1) == ([(a, b)], [0])
        recs = dataset.build_preference_records(db)
        assert [(r["output_a_id"], r["output_b_id"]) for r in recs["records"]] == [(a, b)]
    finally:
        sdb.close_db(db)


# ---------------------------------------------------------------------------------------------
# app/ network and model clients (every call mocked)
# ---------------------------------------------------------------------------------------------


def _or_resp(code, body):
    import httpx

    from app import commission

    return httpx.Response(code, json=body, request=httpx.Request("POST", commission.OPENROUTER_URL))


class _Post:
    """httpx.post stand-in answering from a queue and counting calls."""

    def __init__(self, *responses):
        self.queue, self.n = list(responses), 0

    def __call__(self, *a, **k):
        self.n += 1
        return self.queue.pop(0)


def test_openrouter_complete_retries_a_rate_limit():
    """Positive control: a 429 is retried with backoff and the next 200 is returned."""
    from app import commission

    ok = {"choices": [{"message": {"content": "print(1)"}}]}
    post, slept = _Post(_or_resp(429, {}), _or_resp(200, ok)), []
    out = commission.openrouter_complete(post, "m/x", "p", api_key="k", sleep_fn=slept.append)
    assert (out, post.n, slept) == ("print(1)", 2, [1])


@pytest.mark.xfail(
    strict=True,
    reason="commission.openrouter_complete retries a non-retryable 401/402/400 three times "
    "(3 billed calls + 3 s per cell) before raising",
)
@pytest.mark.parametrize("code", [400, 401, 402])
def test_openrouter_complete_does_not_retry_a_client_error(code):
    import httpx

    from app import commission

    post, slept = _Post(*[_or_resp(code, {"error": {"message": "no"}})] * 3), []
    with pytest.raises(httpx.HTTPStatusError) as ei:
        commission.openrouter_complete(post, "m/x", "p", api_key="k", sleep_fn=slept.append)
    assert ei.value.response.status_code == code
    assert (post.n, slept) == (1, [])


@pytest.mark.xfail(
    strict=True,
    reason="commission.openrouter_complete turns a 200 error body into a bare KeyError "
    "'choices' that names neither the model nor the provider's message",
)
def test_openrouter_complete_names_the_model_for_a_200_error_body():
    from app import commission

    body = {"error": {"code": 502, "message": "Provider returned error"}}
    post = _Post(*[_or_resp(200, body)] * 3)
    with pytest.raises(Exception) as ei:
        commission.openrouter_complete(post, "m/x", "p", api_key="k", sleep_fn=lambda s: None)
    assert post.n == 3
    assert not isinstance(ei.value, (KeyError, IndexError))
    assert "m/x" in str(ei.value) and "Provider returned error" in str(ei.value)


def _commission_run(post, capsys, caplog):
    import logging

    from app import commission

    db = sdb.new_db()
    hb = []

    def complete_fn(model_id, prompt):
        return commission.openrouter_complete(
            post, model_id, prompt, api_key="k", sleep_fn=lambda s: None
        )

    def run_fn(script, out_glb):
        raise AssertionError("no script was returned, so nothing may run")

    try:
        with caplog.at_level(logging.DEBUG):
            counts = commission.run_batch(
                db,
                complete_fn=complete_fn,
                run_fn=run_fn,
                roster=["acme/typo"],
                taxon_tasks=[("Zea mays", 10)],
                asset_dir="/nonexistent",
                on_progress=lambda *a: hb.append(a),
            )
    finally:
        sdb.close_db(db)
    cap = capsys.readouterr()
    return counts, hb, cap.out + cap.err + caplog.text


def test_commission_run_batch_stops_on_an_account_failure(capsys, caplog):
    """Positive control: a 402 is our billing → HarnessError naming the model and the cause."""
    from app import commission

    post = _Post(*[_or_resp(402, {"error": {"message": "Insufficient credits"}})] * 3)
    with pytest.raises(commission.HarnessError) as ei:
        _commission_run(post, capsys, caplog)
    assert str(ei.value).startswith("account failure calling 'acme/typo': Client error '402")


@pytest.mark.xfail(
    strict=True,
    reason="commission.run_batch drops the exception behind every dispatch_failed cell; "
    "nothing printed or logged names the cause",
)
def test_commission_run_batch_reports_the_cause_of_a_dispatch_failure(capsys, caplog):
    msg = "acme/typo is not a valid model ID"
    post = _Post(*[_or_resp(400, {"error": {"message": msg}})] * 3)
    counts, hb, seen = _commission_run(post, capsys, caplog)
    assert counts["dispatch_failed"] == 1
    assert hb == [(1, 1, "acme/typo", 10, "dispatch_failed")]
    assert post.n == 3
    assert "400 Bad Request" in seen


def _html_502(url, **kw):
    import httpx

    return httpx.Response(
        200, content=b"<html>502 Bad Gateway</html>", request=httpx.Request("POST", url)
    )


def test_recon_client_wraps_an_http_error_in_scorer_error(monkeypatch):
    """Positive control: a non-2xx answer is ScorerError naming the scorer's base URL."""
    import httpx

    from app import recon_client

    def five_oh_two(url, **kw):
        return httpx.Response(502, request=httpx.Request("POST", url))

    monkeypatch.setattr(recon_client.httpx, "post", five_oh_two)
    with pytest.raises(recon_client.ScorerError) as ei:
        recon_client.score_output(b"glb", "zea_mays", base_url="http://scorer.test")
    assert str(ei.value).startswith("recon scorer at http://scorer.test: Server error '502")


@pytest.mark.xfail(
    strict=True,
    reason="recon_client.score_output/score_structure let a non-JSON 200 escape as a bare "
    "JSONDecodeError instead of ScorerError naming the scorer URL",
)
@pytest.mark.parametrize("fn", ["score_output", "score_structure"])
def test_recon_client_wraps_a_non_json_200_in_scorer_error(monkeypatch, fn):
    from app import recon_client

    monkeypatch.setattr(recon_client.httpx, "post", _html_502)
    args = (b"glb", "zea_mays") if fn == "score_output" else ({"species": "zea_mays"},)
    with pytest.raises(recon_client.ScorerError) as ei:
        getattr(recon_client, fn)(*args, base_url="http://scorer.test")
    assert "http://scorer.test" in str(ei.value)


def _provenance_world(meta_json):
    db = sdb.new_db()
    t = sdb.task(db, sdb.cat(db, "plants"))
    g = sdb.gen(db, "g")
    good = sdb.out(
        db, t, g, source="bio3d-arena", meta_json='{"input_image": "reference/rose_ref.jpg"}'
    )
    bad = sdb.out(db, t, g, source="bio3d-arena", meta_json=meta_json)
    db.commit()
    return db, good.id, bad.id


def test_reference_provenance_names_the_output_with_an_uncleared_photo(monkeypatch):
    """Positive control: an uncleared photo is ReferenceProvenanceError naming the output."""
    from app import reference_provenance as rp

    monkeypatch.setattr(rp, "cleared_reference_images", lambda: {"rose_ref.jpg"})
    db, good, bad = _provenance_world('{"input_image": "reference/x.jpg"}')
    try:
        rp.assert_recon_photos_cleared(db, {good})
        with pytest.raises(rp.ReferenceProvenanceError) as ei:
            rp.assert_recon_photos_cleared(db, {good, bad})
        assert str(ei.value).startswith(f"output {bad}: recon input 'reference/x.jpg' has no")
    finally:
        sdb.close_db(db)


@pytest.mark.xfail(
    strict=True,
    reason="reference_provenance.assert_recon_photos_cleared raises a bare JSONDecodeError / "
    "AttributeError naming no output for a corrupt or null meta_json",
)
@pytest.mark.parametrize("meta_json", ['{"input_image": "reference/x.jpg"', "null"])
def test_reference_provenance_names_the_output_with_corrupt_meta(monkeypatch, meta_json):
    from app import reference_provenance as rp

    monkeypatch.setattr(rp, "cleared_reference_images", lambda: {"rose_ref.jpg"})
    db, good, bad = _provenance_world(meta_json)
    try:
        with pytest.raises(rp.ReferenceProvenanceError) as ei:
            rp.assert_recon_photos_cleared(db, {good, bad})
        assert f"output {bad}" in str(ei.value)
    finally:
        sdb.close_db(db)


def test_render_glb_png_raises_runtime_error_on_a_failed_render(monkeypatch):
    """Positive control: a non-zero Blender exit is the documented RuntimeError."""
    from app import agentic

    def failed(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", "boom")

    monkeypatch.setattr(agentic.subprocess, "run", failed)
    with pytest.raises(RuntimeError) as ei:
        agentic.render_glb_png("/x/in.glb")
    assert str(ei.value) == "render failed: rc=1 boom"


@pytest.mark.xfail(
    strict=True,
    reason="agentic.render_glb_png documents RuntimeError on any failure but lets "
    "TimeoutExpired / FileNotFoundError (hung or missing Blender) escape",
)
@pytest.mark.parametrize(
    "exc",
    [subprocess.TimeoutExpired(["blender"], 120), FileNotFoundError(2, "No such file", "blender")],
    ids=["timeout", "missing-binary"],
)
def test_render_glb_png_raises_runtime_error_when_blender_cannot_run(monkeypatch, exc):
    from app import agentic

    def raise_(cmd, **kw):
        raise exc

    monkeypatch.setattr(agentic.subprocess, "run", raise_)
    with pytest.raises(RuntimeError):
        agentic.render_glb_png("/x/in.glb")


def _tool_response(name, inp):
    return types.SimpleNamespace(
        content=[types.SimpleNamespace(type="tool_use", name=name, input=inp)]
    )


def test_parse_scope_reads_a_real_boolean():
    """Positive control: a JSON false is stored as not-a-plant."""
    from app.scope import parse_scope

    r = parse_scope(_tool_response("record_scope", {"is_plant": False, "visible_parts": []}))
    assert r == {"is_plant": False, "visible_parts": [], "rationale": ""}


@pytest.mark.xfail(
    strict=True,
    reason="scope.parse_scope reads is_plant by truthiness, so the string 'false' is stored "
    "as a plant (and its traits get scored) instead of raising",
)
def test_parse_scope_rejects_a_non_boolean_is_plant():
    from app.scope import parse_scope

    with pytest.raises(ValueError) as ei:
        parse_scope(_tool_response("record_scope", {"is_plant": "false", "visible_parts": []}))
    assert "is_plant" in str(ei.value)


class _VLM:
    def __init__(self, inp):
        self.inp, self.messages = inp, self

    def create(self, **kw):
        return _tool_response("record_admissibility", self.inp)


def test_score_semantic_raises_when_the_tool_block_is_missing():
    """Positive control: no record_admissibility block at all is a named ValueError."""
    from app import semantic

    client = _VLM(None)
    client.create = lambda **kw: types.SimpleNamespace(content=[])
    with pytest.raises(ValueError) as ei:
        semantic.score_semantic(client, b"\x89PNG", taxon="Zea mays")
    assert str(ei.value) == "no record_admissibility tool_use block in response"


@pytest.mark.xfail(
    strict=True,
    reason="semantic._parse defaults a missing/None verdict to 'uncertain' (admit), so an "
    "empty or truncated tool call is stored as evaluated-and-admitted",
)
@pytest.mark.parametrize("inp", [{}, {"verdict": None}], ids=["missing", "null"])
def test_score_semantic_rejects_a_tool_call_without_a_verdict(inp):
    from app import semantic

    with pytest.raises(ValueError) as ei:
        semantic.score_semantic(_VLM(inp), b"\x89PNG", taxon="Zea mays")
    assert "verdict" in str(ei.value)


def test_parse_verdict_rejects_an_invalid_winner():
    """Positive control: the winner is type-checked and named."""
    from app import judge

    with pytest.raises(ValueError) as ei:
        judge.parse_verdict(_tool_response("record_verdict", {"winner": "c", "rationale": "x"}))
    assert str(ei.value) == "invalid winner: 'c'"


@pytest.mark.xfail(
    strict=True,
    reason="judge.parse_verdict passes a non-string rationale through, so the JudgeVote "
    "commit fails with sqlite3.ProgrammingError and a vote with a valid winner is dropped",
)
def test_parse_verdict_rejects_a_non_string_rationale():
    from app import judge

    resp = _tool_response("record_verdict", {"winner": "a", "rationale": {"why": "x"}})
    with pytest.raises(ValueError) as ei:
        judge.parse_verdict(resp)
    assert "rationale" in str(ei.value)


def test_build_payload_names_mixed_hosts():
    """Positive control: a host mismatch is refused before a request is spent, hosts named."""
    from app import indexnow

    with pytest.raises(ValueError) as ei:
        indexnow.build_payload(["https://a.org/x", "https://b.org/y"], key="0123456789abcdef")
    assert str(ei.value) == (
        "every URL in one submission must share a host, got ['a.org', 'b.org']"
    )


@pytest.mark.xfail(
    strict=True,
    reason="indexnow.build_payload accepts host-less URLs ('/models/1') and builds host '' and "
    "keyLocation ':///indexnow-key.txt', a request IndexNow can only reject",
)
def test_build_payload_rejects_a_url_without_a_host():
    from app import indexnow

    with pytest.raises(ValueError) as ei:
        indexnow.build_payload(["/models/1"], key="0123456789abcdef")
    assert "/models/1" in str(ei.value)


def _refine(complete_fn, td):
    from app import dgen
    from app.models import DGenIteration, DGenRun

    db = sdb.new_db()
    run = DGenRun(model_id="vendor/m")
    db.add(run)
    db.commit()
    try:
        summary = dgen.refine_loop(
            db, run_id=run.id, taxon="Zea mays", task_id=1, prompt="p", common="maize",
            model_id="vendor/m", traits=[], complete_fn=complete_fn,
            run_fn=lambda s, o: {"status": "ok"}, score_fn=lambda g: None,
            asset_dir=str(td), max_rounds=3,
        )  # fmt: skip
        rows = [(i.round, i.status) for i in db.query(DGenIteration).order_by(DGenIteration.round)]
        return summary, rows
    finally:
        sdb.close_db(db)


@pytest.mark.xfail(
    strict=True,
    reason="dgen.refine_loop records our own 402/401 account failure as the model's error "
    "rounds (and feeds it back as 'fix this error'), burning the taxon on resume",
)
def test_refine_loop_stops_on_an_account_failure(tmp_path):
    from app import commission

    def no_credit(model_id, prompt):
        post = _Post(*[_or_resp(402, {"error": {"message": "Insufficient credits"}})] * 3)
        return commission.openrouter_complete(
            post, model_id, prompt, api_key="k", sleep_fn=lambda s: None
        )

    # Positive control: the commission sweep classifies the same exception as ours.
    with pytest.raises(Exception) as ei:
        no_credit("vendor/m", "p")
    assert commission._is_account_failure(ei.value) is True
    with pytest.raises(commission.HarnessError):
        _refine(no_credit, tmp_path)


# ---------------------------------------------------------------------------------------------
# app/ mesh, GLB, volume and provider-transport paths (subprocess and HTTP mocked)
# ---------------------------------------------------------------------------------------------


def _glb(js: dict, blob: bytes = b"") -> bytes:
    import json
    import struct

    raw = json.dumps(js).encode()
    raw += b" " * (-len(raw) % 4)
    blob += b"\0" * (-len(blob) % 4)
    body = struct.pack("<II", len(raw), 0x4E4F534A) + raw
    if blob:
        body += struct.pack("<II", len(blob), 0x004E4942) + blob
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def _tri_glb(idx) -> bytes:
    import numpy as np

    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32).tobytes()
    ib = np.array(idx, np.uint32).tobytes()
    js = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [0, 0, 0], "max": [1, 1, 1]},
            {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": len(ib)},
        ],
        "buffers": [{"byteLength": 48 + len(ib)}],
    }  # fmt: skip
    return _glb(js, pos + ib)


@pytest.mark.xfail(
    strict=True,
    reason="topology.mesh_topology documents 'never raises on a bad asset' but an out-of-range "
    "index raises IndexError from merge_vertices, aborting export_hf_dataset",
)
def test_mesh_topology_records_an_out_of_range_index_instead_of_raising(tmp_path):
    from app.topology import mesh_topology

    good, bad = tmp_path / "good.glb", tmp_path / "bad.glb"
    good.write_bytes(_tri_glb([0, 1, 2, 0, 2, 3]))
    bad.write_bytes(_tri_glb([0, 1, 2, 0, 2, 99]))
    # Positive controls: a valid mesh is measured, and a non-GLB is recorded, not raised.
    assert mesh_topology(str(good))["topology_note"] in (None, "")
    (tmp_path / "junk.glb").write_bytes(b"junk")
    assert mesh_topology(str(tmp_path / "junk.glb"))["topology_note"].startswith("unreadable: ")
    note = mesh_topology(str(bad))["topology_note"]
    assert note.startswith("unreadable: IndexError")


def _fake_gltf_transform(monkeypatch, *, rc, out=b'{"asset":{"version":"2.0"}}'):
    """gltf-transform stand-in: exit `rc`; on 0 write `out` at the command's output path."""

    def fake_run(cmd, **kw):
        if rc == 0:
            Path(cmd[4]).write_bytes(out)
        return subprocess.CompletedProcess(cmd, rc, "", "boom" if rc else "")

    monkeypatch.setattr(subprocess, "run", fake_run)


def _lod_src(tmp_path) -> Path:
    src = tmp_path / "specimen_42.glb"
    src.write_bytes(_tri_glb([0, 1, 2, 0, 2, 3]))
    return src


def test_generate_lod_names_the_source_when_the_toolchain_fails(monkeypatch, tmp_path):
    """Positive control: a non-zero gltf-transform exit names the stage and the source."""
    from app import mesh_lod

    src, dst = _lod_src(tmp_path), tmp_path / "specimen_42.lod.glb"
    _fake_gltf_transform(monkeypatch, rc=1)
    with pytest.raises(Exception) as ei:
        mesh_lod.generate_lod(src, dst, node="node", cli_entry="cli.js")
    assert str(ei.value) == "gltf-transform weld failed for specimen_42.glb (exit 1): boom"


@pytest.mark.xfail(
    strict=True,
    reason="mesh_lod.generate_lod: a toolchain output that is not a GLB raises NotAGlb naming "
    "no file and leaves the bad .lod.glb on disk, against its 'dst is removed' contract",
)
def test_generate_lod_removes_dst_and_names_the_source_for_an_unreadable_output(
    monkeypatch, tmp_path
):
    from app import mesh_lod

    src, dst = _lod_src(tmp_path), tmp_path / "specimen_42.lod.glb"
    _fake_gltf_transform(monkeypatch, rc=0)
    with pytest.raises(Exception) as ei:
        mesh_lod.generate_lod(src, dst, node="node", cli_entry="cli.js")
    assert "specimen_42" in str(ei.value)
    assert not dst.exists()


@pytest.mark.xfail(
    strict=True,
    reason="mesh_compress.compress_glb: an unreadable toolchain output raises NotAGlb naming "
    "no file and leaves the .tmpdraco.glb behind",
)
def test_compress_glb_removes_dst_and_names_the_source_for_an_unreadable_output(
    monkeypatch, tmp_path
):
    from app import mesh_compress

    src, dst = _lod_src(tmp_path), tmp_path / "specimen_42.tmpdraco.glb"
    _fake_gltf_transform(monkeypatch, rc=0)
    with pytest.raises(Exception) as ei:
        mesh_compress.compress_glb(src, dst, node="node", cli_entry="cli.js")
    assert "specimen_42" in str(ei.value)
    assert not dst.exists()


def _texture_glb() -> bytes:
    import io

    from PIL import Image

    b = io.BytesIO()
    Image.new("RGB", (2048, 2048), (90, 140, 60)).save(b, "PNG")
    png = b.getvalue()
    js = {
        "asset": {"version": "2.0"},
        "images": [{"bufferView": 0, "mimeType": "image/png"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(png)}],
        "buffers": [{"byteLength": len(png)}],
    }
    return _glb(js, png)


@pytest.mark.xfail(
    strict=True,
    reason="texture_downscale.downscale_glb swallows an encoder failure (Pillow without WebP) "
    "as an ordinary 'skipped' texture, silently disabling downscaling for the corpus",
)
def test_downscale_glb_does_not_report_an_encoder_failure_as_a_skip(monkeypatch):
    from PIL import Image

    from app import texture_downscale

    data = _texture_glb()
    # Positive control: with the encoder present the oversized texture is resized.
    assert texture_downscale.downscale_glb(data)[1]["resized"] == 1
    monkeypatch.delitem(Image.SAVE, "WEBP")
    with pytest.raises(Exception):
        texture_downscale.downscale_glb(data)


def _nifti(tmp_path, nan_background: bool) -> str:
    import nibabel as nib
    import numpy as np

    v = np.full((20, 20, 20), np.nan if nan_background else 0.0, np.float32)
    v[3:17, 3:17, 3:17] = 0
    v[6:14, 6:14, 6:14] = 100
    p = tmp_path / ("masked.nii" if nan_background else "plain.nii")
    nib.save(nib.Nifti1Image(v, np.eye(4)), str(p))
    return str(p)


@pytest.mark.xfail(
    strict=True,
    reason="volume_convert.volume_to_glb reports an in-range threshold as 'outside volume "
    "range' when the volume holds NaN voxels, never naming the NaNs",
)
def test_volume_to_glb_does_not_blame_the_threshold_for_nan_voxels(tmp_path):
    from app.volume_convert import VolumeConvertError, volume_to_glb

    # Positive control: the same specimen without NaN background converts at threshold 50.
    assert volume_to_glb(_nifti(tmp_path, False), threshold=50.0)[:4] == b"glTF"
    try:
        volume_to_glb(_nifti(tmp_path, True), threshold=50.0)
    except VolumeConvertError as e:
        assert "outside volume range" not in str(e)
        assert "nan" in str(e).lower()


@pytest.mark.xfail(
    strict=True,
    reason="volume_convert.volume_to_glb accepts a single 2-D RGB .tif as a 3-slice volume "
    "and returns a mesh instead of raising VolumeConvertError",
)
def test_volume_to_glb_rejects_a_2d_rgb_photo(tmp_path):
    import numpy as np
    import tifffile

    from app.volume_convert import VolumeConvertError, volume_to_glb

    gray = np.zeros((20, 20, 20), np.uint8)
    gray[6:14, 6:14, 6:14] = 200
    tifffile.imwrite(tmp_path / "stack.tif", gray)
    assert volume_to_glb(str(tmp_path / "stack.tif"))[:4] == b"glTF"  # positive control
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[16:48, 16:48] = (200, 120, 40)
    tifffile.imwrite(tmp_path / "photo.tif", rgb, photometric="rgb")
    with pytest.raises(VolumeConvertError) as ei:
        volume_to_glb(str(tmp_path / "photo.tif"))
    assert "photo.tif" in str(ei.value)


def _mock_client(body):
    import httpx

    return httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=body)))


def test_fal_poll_names_a_missing_status_url():
    """Positive control: the guarded field already raises Image3DError."""
    from app import image3d

    with pytest.raises(image3d.Image3DError) as ei:
        image3d.FalTransport(_mock_client({})).poll({}, "k")
    assert str(ei.value) == "fal: no status_url in submit response"


@pytest.mark.xfail(
    strict=True,
    reason="image3d transports let malformed provider JSON (no response_url, status null, "
    "Tripo envelope without data) escape as KeyError/AttributeError, not Image3DError",
)
@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.FalTransport(_mock_client({"status": "COMPLETED"})).poll(
            {"status_url": "https://f/s"}, "k"
        ),
        lambda m: m.FalTransport(_mock_client({"status": None})).poll(
            {"status_url": "https://f/s", "response_url": "https://f/r"}, "k"
        ),
        lambda m: m.ReplicateTransport(_mock_client({"status": None})).poll(
            {"get_url": "https://r/p/1"}, "k"
        ),
        lambda m: m.TripoTransport(_mock_client({"code": 0})).upload(b"x", "k"),
    ],
    ids=["fal-no-response-url", "fal-null-status", "replicate-null-status", "tripo-no-data"],
)
def test_transport_raises_image3d_error_for_malformed_provider_json(call):
    from app import image3d

    with pytest.raises(image3d.Image3DError):
        call(image3d)


class _NVS:
    def __init__(self, outs):
        self.outs = outs

    def submit(self, *a):
        return {"get_url": "x"}

    def poll(self, req, key):
        return "succeeded", self.outs


def _png(w, h) -> bytes:
    import io

    from PIL import Image

    b = io.BytesIO()
    Image.new("RGB", (w, h)).save(b, "PNG")
    return b.getvalue()


@pytest.mark.xfail(
    strict=True,
    reason="image3d.generate_nvs lets an undecodable or too-small contact sheet escape as PIL "
    "UnidentifiedImageError / ValueError naming no model, not Image3DError",
)
@pytest.mark.parametrize(
    "sheet", [b"<html>502 Bad Gateway</html>", _png(1, 1)], ids=["html", "1x1"]
)
def test_generate_nvs_names_the_model_for_an_unusable_sheet(sheet):
    from app import image3d

    views = image3d.generate_nvs(b"img", api_key="k", model="m/x", transport=_NVS([_png(640, 960)]))
    assert len(views) == 6  # positive control
    with pytest.raises(image3d.Image3DError) as ei:
        image3d.generate_nvs(b"img", api_key="k", model="m/x", transport=_NVS([sheet]))
    assert "m/x" in str(ei.value)


@pytest.mark.xfail(
    strict=True,
    reason="mesh_subject.strip_scenery_from_glb crashes with AttributeError 'PointCloud' has "
    "no 'faces' when a GLB holds a point cloud named like a floor plane",
)
def test_strip_scenery_tolerates_a_point_cloud_geometry(tmp_path):
    import numpy as np
    import trimesh

    from app.mesh_subject import strip_scenery_from_glb

    body = tmp_path / "body.glb"
    s = trimesh.Scene()
    s.add_geometry(trimesh.creation.box(), geom_name="Body")
    s.export(str(body))
    assert strip_scenery_from_glb(body, apply=False) == {
        "file": "body.glb",
        "action": "skip_no_scenery",
    }
    pts = np.random.default_rng(0).random((50, 3)) * [10, 0.01, 10] - [5, 0, 5]
    s.add_geometry(trimesh.PointCloud(pts), geom_name="Plane")
    both = tmp_path / "both.glb"
    s.export(str(both))
    assert strip_scenery_from_glb(both, apply=False)["action"] == "skip_no_scenery"


@pytest.mark.xfail(
    strict=True,
    reason="spotlight.build_spotlight (/spotlight/{slug}) dies with a bare JSONDecodeError / "
    "AttributeError naming no output when one output's meta_json is corrupt or not an object",
)
@pytest.mark.parametrize("meta_json", ["{not json", "[]", "null"])
def test_build_spotlight_names_the_output_with_corrupt_meta(monkeypatch, tmp_path, meta_json):
    from app import spotlight
    from app.storage import LocalStorageBackend

    spot = {"slug": "t", "task_title": "T task", "blurb": "", "featured": False,
            "reference_image": None, "order": 0}  # fmt: skip
    monkeypatch.setattr(spotlight, "SPOTLIGHTS", [spot])
    monkeypatch.setattr(spotlight, "get_storage", lambda: LocalStorageBackend(tmp_path, "/a"))
    db = sdb.new_db()
    t = sdb.task(db, sdb.cat(db, "plants"), "T task")
    g = sdb.gen(db, "g")
    sdb.out(db, t, g, asset_path="a.glb", meta_json='{"depiction": "x"}')
    db.commit()
    try:
        assert spotlight.build_spotlight(db, "t") is not None  # positive control
        bad = sdb.out(db, t, g, asset_path="b.glb", meta_json=meta_json)
        db.commit()
        try:
            spotlight.build_spotlight(db, "t")
        except Exception as e:  # a fix may skip the row or name it; a bare error does neither
            assert f"output {bad.id}" in str(e), f"{type(e).__name__}: {e}"
    finally:
        sdb.close_db(db)


# ---------------------------------------------------------------------------------------------
# HTTP routes (TestClient on the suite's seeded temp DB)
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.main import app
    from app.seed import seed_all

    seed_all(force=True)
    return TestClient(app, raise_server_exceptions=False)


BIG = 2**63  # one past SQLite's INTEGER range


@pytest.mark.xfail(
    strict=True,
    reason="an id >= 2**63 in /api/vote (and every int id route) raises OverflowError from "
    "db.get and answers 500 instead of 404/422",
)
def test_api_vote_with_an_out_of_range_comparison_id_is_not_a_500(client, monkeypatch):
    from app import config

    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", False)
    known = client.post("/api/vote", json={"comparison_id": 999999, "winner": "a"})
    assert (known.status_code, known.json()) == (404, {"detail": "Unknown comparison"})
    r = client.post("/api/vote", json={"comparison_id": BIG, "winner": "a"})
    assert r.status_code in (404, 422), r.text[:120]


@pytest.mark.xfail(
    strict=True,
    reason="GET /media/o/{id}.glb with id >= 2**63 raises OverflowError and answers 500",
)
def test_media_with_an_out_of_range_output_id_is_not_a_500(client):
    known = client.get("/media/o/999999.glb")
    assert (known.status_code, known.json()) == (404, {"detail": "Unknown output"})
    assert client.get(f"/media/o/{BIG}.glb").status_code in (404, 422)


def test_admin_hide_unknown_output_is_404(client):
    """Positive control for the submission xfail below: the sibling route's not-found."""
    from app import config

    r = client.post("/admin/outputs/999999/hide", data={"token": config.ADMIN_TOKEN})
    assert (r.status_code, r.json()) == (404, {"detail": "Unknown output"})


@pytest.mark.xfail(
    strict=True,
    reason="approving/rejecting an unknown submission answers 400 'Unknown submission.' "
    "(no id) where the sibling admin routes answer 404",
)
@pytest.mark.parametrize("action", ["approve", "reject"])
def test_admin_unknown_submission_is_404_naming_the_id(client, action):
    from app import config

    r = client.post(
        f"/admin/submissions/987654/{action}",
        data={"token": config.ADMIN_TOKEN},
        follow_redirects=False,
    )
    assert r.status_code == 404, r.text
    assert "987654" in r.json()["detail"]


@pytest.mark.xfail(
    strict=True,
    reason="POST /admin/category with an existing slug commits without catching "
    "IntegrityError and answers 500 instead of 4xx naming the slug",
)
def test_admin_create_category_with_a_duplicate_slug_is_4xx(client):
    import uuid

    from app import config

    slug = f"dup-{uuid.uuid4().hex[:8]}"
    form = {"token": config.ADMIN_TOKEN, "slug": slug, "name": "x"}
    assert client.post("/admin/category", data=form, follow_redirects=False).status_code == 303
    r = client.post("/admin/category", data=form, follow_redirects=False)
    assert r.status_code in (400, 409), r.status_code
    assert slug in r.text


@pytest.mark.xfail(
    strict=True,
    reason="POST /admin/output for an unknown task_id saves the blob, then fails the commit "
    "with a 500 and leaves an orphan uploads/<hex>.glb in storage",
)
def test_admin_upload_for_an_unknown_task_is_4xx_and_stores_nothing(client):
    import trimesh

    from app import config
    from app.database import SessionLocal
    from app.models import Generator

    with SessionLocal() as db:
        gid = db.query(Generator).first().id
    box = trimesh.creation.box().export(file_type="glb")
    up = Path(config.ASSET_DIR) / "uploads"
    before = set(up.iterdir()) if up.exists() else set()
    bad_ext = client.post(
        "/admin/output",
        data={"token": config.ADMIN_TOKEN, "task_id": "1", "generator_id": str(gid)},
        files={"file": ("box.exe", box, "application/octet-stream")},
        follow_redirects=False,
    )
    assert bad_ext.status_code == 400  # positive control: validation before the save
    r = client.post(
        "/admin/output",
        data={"token": config.ADMIN_TOKEN, "task_id": "999999", "generator_id": str(gid)},
        files={"file": ("box.glb", box, "model/gltf-binary")},
        follow_redirects=False,
    )
    after = set(up.iterdir()) if up.exists() else set()
    assert (r.status_code, after - before) == (400, set())


@pytest.mark.xfail(
    strict=True,
    reason="on remote (S3/R2) storage /media/o/{id}.glb calls storage.read with no exists() "
    "check, so a missing blob is a 500 where the local branch and the LOD route answer 404",
)
def test_media_on_remote_storage_with_a_missing_blob_is_404(client, monkeypatch):
    from app.database import SessionLocal
    from app.models import ModelOutput
    from app.routes import vote as vote_routes

    class NoSuchKey(Exception):
        """What S3StorageBackend.read raises (botocore ClientError) for an absent key."""

    class R2:
        remote = True

        def read(self, rel):
            raise NoSuchKey(rel)

        def exists(self, rel):
            return False

    with SessionLocal() as db:
        oid = db.query(ModelOutput).filter(ModelOutput.hidden_at.is_(None)).first().id
    monkeypatch.setattr(vote_routes, "storage", R2())
    lod = client.get(f"/media/o/{oid}.lod.glb")
    assert lod.status_code == 404  # positive control: the LOD route checks exists()
    assert client.get(f"/media/o/{oid}.glb").status_code == 404


@pytest.mark.xfail(
    strict=True,
    reason="/api/benchmark?task_id=<unknown> answers 200 with an empty board, "
    "indistinguishable from a real task with no scores",
)
def test_api_benchmark_for_an_unknown_task_is_404(client, monkeypatch):
    from app import config

    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    missing = client.get("/api/benchmark")
    assert (missing.status_code, missing.json()) == (400, {"error": "task_id required"})
    r = client.get("/api/benchmark?task_id=999999")
    assert r.status_code == 404, r.text[:200]


@pytest.mark.xfail(
    strict=True,
    reason="the request middleware (app/main.py) swallows a kingdom-stats failure with "
    "`except Exception` and logs nothing, so a broken stats query is invisible",
)
def test_kingdom_stats_failure_is_logged(client, monkeypatch, caplog):
    import logging

    from app import service

    calls = []

    def boom(db, kingdom):
        calls.append(kingdom)
        raise RuntimeError("stats query exploded")

    monkeypatch.setattr(service, "kingdom_scope_stats", boom)
    with caplog.at_level(logging.DEBUG):
        r = client.get("/methodology")
    assert r.status_code == 200  # the page still renders, by design
    assert calls == ["all"]  # the failing stats call was really reached
    assert "stats query exploded" in caplog.text


@pytest.mark.xfail(
    strict=True,
    reason="input_verify.scan_and_flag, a pass over every visible output, aborts on one "
    "corrupt meta_json with a bare JSONDecodeError naming no output (LESSONS 2026-12-14)",
)
def test_input_verify_scan_continues_past_one_corrupt_meta():
    from app import input_verify

    db = sdb.new_db()
    t = sdb.task(db, sdb.cat(db, "plants"))
    g = sdb.gen(db, "g")
    for meta in ('{"input_image": "reference/a.jpg"}', '{"input_image": "reference/b.jpg"}'):
        sdb.out(db, t, g, meta_json=meta)
    db.commit()

    def scan(seen):
        return input_verify.scan_and_flag(
            db, bundle=None, resolve_png=lambda r: seen.append(r), taxon_of=lambda o: "Rosa",
            apply=False,
        )  # fmt: skip

    try:
        seen = []
        assert scan(seen) == []  # positive control: every row is read
        assert seen == ["reference/a.jpg", "reference/b.jpg"]
        sdb.out(db, t, g, meta_json='{"input_image": "reference/x.jpg"')  # truncated
        sdb.out(db, t, g, meta_json='{"input_image": "reference/c.jpg"}')
        db.commit()
        seen = []
        scan(seen)
        assert seen == ["reference/a.jpg", "reference/b.jpg", "reference/c.jpg"]
    finally:
        sdb.close_db(db)
