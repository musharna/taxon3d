"""Logging and observability audit: what is logged on success and on failure, that a failure is
logged with enough context to find the row, file or request at fault, and that secrets and
personal data never reach a log line, a printed line, or a stored error log.

Each test drives one real code path with every outside dependency replaced: the database is a
private in-memory SQLite or a stand-in object, HTTP goes to an `httpx.MockTransport` or an
injected callable, Blender is a stand-in for `subprocess.run`, and no test touches a GPU, the
network or a paid API. Every test also checks a positive control, the path that must still work
(or must stay quiet), so an assertion that a line is absent cannot pass just because nothing ran.

Tests marked `xfail(strict=True)` reproduce a bug that is still in the source: each passes the
day the bug is fixed and then fails as an XPASS, so the marker has to come off with the fix.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

from app import (
    auth,
    commission,
    config,
    dbguard,
    image3d,
    ingest,
    integrity,
    judge_render,
    main,
    public_export,
    structure_records,
)
from app.routes import vote as vote_routes
from tests._service_db import close_db, new_db

SECRET = "s3cret-Pa55"


def _records(caplog, logger_name: str) -> list[tuple[int, str]]:
    return [(r.levelno, r.getMessage()) for r in caplog.records if r.name == logger_name]


def _all_text(caplog) -> str:
    """Every captured server-side record's message plus its formatted traceback, as one string.

    The test client's own request log (`httpx`, and `httpx2` under starlette's TestClient) is left
    out: it records the URL the TEST asked for, on the test's side, and is not the app's log."""
    handler = logging.Handler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    return "\n".join(
        handler.format(r) for r in caplog.records if not r.name.startswith(("httpx", "httpcore"))
    )


# --------------------------------------------------------------------------- database outage


def test_readyz_logs_the_outage_with_its_traceback_and_stays_quiet_when_up(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="app.main")

    class _Up:
        def __enter__(self):
            return SimpleNamespace(execute=lambda _stmt: None)

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(main, "SessionLocal", _Up)
    up = main.readyz()
    assert up["database"] == "ok"
    assert _records(caplog, "app.main") == []  # positive control: a healthy probe logs nothing

    boom = OperationalError("SELECT 1", {}, Exception("connection refused"))

    def _down():
        raise boom

    monkeypatch.setattr(main, "SessionLocal", _down)
    down = main.readyz()
    assert down["database"] == "down"
    assert _records(caplog, "app.main") == [(logging.WARNING, "readyz: database unreachable")]
    (rec,) = [r for r in caplog.records if r.name == "app.main"]
    assert rec.exc_info is not None and rec.exc_info[1] is boom


def _request(path: str, query: bytes, accept: str = "text/html"):
    from starlette.requests import Request

    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": path,
            "raw_path": path.encode(),
            "query_string": query,
            "headers": [(b"accept", accept.encode())],
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("203.0.113.9", 5000),
            "root_path": "",
        }
    )


def test_outage_handler_logs_the_path_but_not_the_query_string(caplog):
    """A query string can carry a token (`?token=` on admin links, an OAuth `code`), so the 503
    handler names the request by path alone, and keeps the driver's exception for the trace."""
    caplog.set_level(logging.DEBUG, logger="app.main")
    exc = OperationalError("SELECT 1", {}, Exception("server closed the connection"))

    req = _request("/api/tasks", f"token={SECRET}&code=oauth-code-123".encode())
    resp = asyncio.run(main._database_unavailable(req, exc))

    assert resp.status_code == 503
    assert json.loads(resp.body) == {
        "error": "database-unavailable",
        "detail": "Temporarily unavailable.",
    }
    assert _records(caplog, "app.main") == [
        (logging.ERROR, "database unavailable serving /api/tasks")
    ]
    (rec,) = [r for r in caplog.records if r.name == "app.main"]
    assert rec.exc_info[1] is exc
    text = _all_text(caplog)
    assert SECRET not in text and "oauth-code-123" not in text
    assert "203.0.113.9" not in text  # the client address is personal data, not context

    # Positive control on the HTML branch: same log line, a page instead of JSON.
    caplog.clear()
    page = asyncio.run(main._database_unavailable(_request("/about", b"", "text/html"), exc))
    assert page.status_code == 503 and page.media_type == "text/html"
    assert _records(caplog, "app.main") == [(logging.ERROR, "database unavailable serving /about")]


# --------------------------------------------------------------------------- OAuth login


def _login_client(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(config, "HF_CLIENT_ID", "cid-audit")
    monkeypatch.setattr(config, "HF_CLIENT_SECRET", SECRET)
    c = TestClient(main.app)
    c.get("/")  # sets the bio3d_session cookie
    c.get("/auth/login", follow_redirects=False)  # sets the bio3d_oauth_state cookie
    return c, c.cookies.get("bio3d_oauth_state")


def test_successful_login_logs_no_token_code_or_session(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(auth, "exchange_code", lambda code, ru, **k: "hf-access-token-XYZ")
    monkeypatch.setattr(
        auth, "fetch_userinfo", lambda tok, **k: {"hf_id": "hf-audit-1", "username": "dana-audit"}
    )
    c, state = _login_client(monkeypatch)
    r = c.get(f"/auth/callback?code=oauth-code-123&state={state}", follow_redirects=False)

    assert r.status_code == 302 and r.headers["location"] == "/?login=ok"  # positive control
    text = _all_text(caplog)
    for leaked in (
        "hf-access-token-XYZ",
        "oauth-code-123",
        SECRET,
        state,
        c.cookies.get("bio3d_session"),
    ):
        assert leaked not in text


def test_failed_token_exchange_is_logged_without_the_client_secret(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)

    def _exchange(code, ru, **k):
        raise auth.AuthError("token exchange failed: HTTP Error 401: Unauthorized")

    monkeypatch.setattr(auth, "exchange_code", _exchange)
    c, state = _login_client(monkeypatch)
    r = c.get(f"/auth/callback?code=oauth-code-123&state={state}", follow_redirects=False)

    # Positive control: the visitor is sent back with the error flag, as before.
    assert r.status_code == 302 and r.headers["location"] == "/?login=error"
    text = _all_text(caplog)
    assert SECRET not in text and "oauth-code-123" not in text
    # The operator must be able to see that every login is failing, and why.
    hits = [
        rec
        for rec in caplog.records
        if rec.name.startswith("app")
        and rec.levelno >= logging.WARNING
        and "token exchange failed: HTTP Error 401: Unauthorized" in rec.getMessage()
    ]
    assert len(hits) == 1


_REFRESH = "hf_refresh-TOKEN-8842"
_EMAIL = "dana.audit@example.org"


@pytest.mark.parametrize(
    "stage",
    [
        # A malformed token response: no access_token, but another token-shaped field.
        pytest.param("token", id="token-response"),
        # A malformed userinfo: no `sub`, but the user's email and name.
        pytest.param("userinfo", id="userinfo-response"),
    ],
)
def test_a_malformed_provider_response_is_logged_without_its_payload(monkeypatch, caplog, stage):
    """The real exchange_code / fetch_userinfo, driven through /auth/callback: the failure is
    logged, and nothing the provider returned in its body reaches the log."""
    caplog.set_level(logging.DEBUG)
    real_exchange, real_userinfo = auth.exchange_code, auth.fetch_userinfo
    token_body = (
        {"refresh_token": _REFRESH, "token_type": "bearer"}
        if stage == "token"
        else {"access_token": "hf-access-token-XYZ", "token_type": "bearer"}
    )
    monkeypatch.setattr(
        auth,
        "exchange_code",
        lambda code, ru, **k: real_exchange(code, ru, _post=lambda url, data: token_body),
    )
    monkeypatch.setattr(
        auth,
        "fetch_userinfo",
        lambda tok, **k: real_userinfo(
            tok, _get=lambda url, t: {"email": _EMAIL, "name": "Dana Audit"}
        ),
    )
    c, state = _login_client(monkeypatch)
    r = c.get(f"/auth/callback?code=oauth-code-123&state={state}", follow_redirects=False)

    # Positive control: the login fails as before, and the operator sees a warning for it.
    assert r.status_code == 302 and r.headers["location"] == "/?login=error"
    warned = [
        rec
        for rec in caplog.records
        if rec.name.startswith("app") and rec.levelno >= logging.WARNING
    ]
    assert len(warned) == 1
    assert ("access_token" if stage == "token" else "sub") in warned[0].getMessage()
    text = _all_text(caplog)
    for leaked in (_REFRESH, _EMAIL, "Dana Audit", "hf-access-token-XYZ", SECRET, "oauth-code-123"):
        assert leaked not in text


# --------------------------------------------------------------------------- captcha


@pytest.mark.xfail(
    strict=True,
    reason="integrity.verify_captcha swallows a siteverify failure with no log; every voter is "
    "refused silently",
)
def test_captcha_siteverify_failure_is_logged_without_secret_or_token(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(config, "REQUIRE_CAPTCHA", True)
    monkeypatch.setattr(config, "CAPTCHA_PROVIDER", "turnstile")
    monkeypatch.setattr(config, "CAPTCHA_SECRET", SECRET)

    sent: list[dict] = []

    def _ok(url, data):
        sent.append(data)
        return {"success": True}

    # Positive control: a reachable siteverify that says yes passes, and is quiet.
    assert integrity.verify_captcha("voter-token-1", _post=_ok) is True
    assert sent == [{"secret": SECRET, "response": "voter-token-1"}]
    assert [r for r in caplog.records if r.name.startswith("app")] == []

    def _down(url, data):
        raise OSError("siteverify unreachable: connection reset")

    assert integrity.verify_captcha("voter-token-2", _post=_down) is False  # still fails closed
    text = _all_text(caplog)
    assert SECRET not in text and "voter-token-2" not in text
    hits = [
        rec
        for rec in caplog.records
        if rec.name == "app.integrity"
        and rec.levelno >= logging.WARNING
        and "siteverify unreachable: connection reset" in rec.getMessage()
    ]
    assert len(hits) == 1


# --------------------------------------------------------------------------- DB URL redaction


def test_write_target_banner_redacts_the_userinfo_password(monkeypatch, capsys):
    monkeypatch.setattr(config, "DATABASE_URL", f"postgresql://arena:{SECRET}@db.internal/arena")
    args = SimpleNamespace(apply=True, allow_study=False)

    url = dbguard.confirm_write_target(args, purpose="refit the boards")

    assert url == f"postgresql://arena:{SECRET}@db.internal/arena"  # the real URL is returned
    out = capsys.readouterr()
    assert out.out == (
        "write target: postgresql://arena:***@db.internal/arena\npurpose:      refit the boards\n"
    )
    assert out.err == ""


@pytest.mark.xfail(
    strict=True,
    reason="dbguard.redact_url leaves a ?password= query parameter (which SQLAlchemy sends to "
    "the driver) in clear",
)
def test_redact_url_masks_a_password_given_as_a_query_parameter():
    query_form = f"postgresql+psycopg2://arena@db.internal/study?password={SECRET}&sslmode=require"
    # The oracle: SQLAlchemy hands the query parameter to psycopg2 as the connection password.
    from sqlalchemy.dialects.postgresql.psycopg2 import PGDialect_psycopg2

    _, connect_kwargs = PGDialect_psycopg2().create_connect_args(make_url(query_form))
    assert connect_kwargs["password"] == SECRET

    # Positive control: the userinfo form is masked exactly.
    assert (
        dbguard.redact_url(f"postgresql://arena:{SECRET}@db.internal/study")
        == "postgresql://arena:***@db.internal/study"
    )
    shown = dbguard.redact_url(query_form)
    assert "db.internal/study" in shown
    assert SECRET not in shown


def test_verify_input_subjects_refusal_does_not_print_the_db_password(monkeypatch, capsys):
    from scripts import verify_input_subjects

    monkeypatch.setattr(
        config, "DATABASE_URL", f"postgresql://arena:{SECRET}@db.internal/arena-study"
    )
    monkeypatch.setattr(sys, "argv", ["verify_input_subjects.py", "--apply"])
    monkeypatch.setattr(
        verify_input_subjects.species_id,
        "load_model",
        lambda *a, **k: pytest.fail("must refuse before loading a model"),
    )

    rc = verify_input_subjects.main()

    err = capsys.readouterr().err
    # Positive control: the refusal happens, and names the database it refused.
    assert rc == 2
    assert "REFUSING --apply on non-test DB: " in err
    assert "db.internal/arena-study" in err
    assert SECRET not in err


# --------------------------------------------------------------------------- Blender sandbox


def test_model_script_stderr_cannot_carry_connection_secrets(monkeypatch, tmp_path):
    """The model's stderr is stored as CommissionAttempt.error and pasted into the repair prompt
    sent to the model's provider, so whatever the untrusted script can read from its environment
    it can put in a log that leaves the machine. Blender is a stand-in that echoes its env."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-audit")
    monkeypatch.setenv("BIO3D_DATABASE_URL", "sqlite:///tmp/bio3d_test_audit.db")
    monkeypatch.setenv(
        "BIO3D_PUBLIC_DATABASE_URL", f"postgresql://arena:{SECRET}-pub@db.internal/arena"
    )
    monkeypatch.setenv("BIO3D_REDIS_URL", f"redis://default:{SECRET}-redis@cache.internal:6379")
    monkeypatch.setenv("AUDIT_PLAIN_VAR", "plain-value-kept")

    def _fake_run(cmd, *, env, cwd, capture_output, text, encoding, errors, timeout):
        # Only the variables under test: run_bpy keeps the last 4000 characters of stderr, and
        # the host's own environment would push these out of that window.
        prefixes = ("BIO3D_", "OPENROUTER_", "AUDIT_")
        dump = "\n".join(f"{k}={v}" for k, v in sorted(env.items()) if k.startswith(prefixes))
        return subprocess.CompletedProcess(cmd, commission.EXIT_MODEL_ERROR, "", dump)

    monkeypatch.setattr(commission.subprocess, "run", _fake_run)
    run = commission.run_bpy("print('hi')", out_glb=tmp_path / "out.glb", blender_bin="blender")

    assert run["status"] == "script_error"
    # Positive controls: the stand-in really dumped the env, and the existing scrub works.
    assert "AUDIT_PLAIN_VAR=plain-value-kept" in run["stderr"]
    assert "sk-or-audit" not in run["stderr"]
    assert "bio3d_test_audit.db" not in run["stderr"]
    assert f"{SECRET}-pub" not in run["stderr"]
    assert f"{SECRET}-redis" not in run["stderr"]


# --------------------------------------------------------------------------- paid API clients


def test_openrouter_failure_message_carries_no_api_key():
    seen: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        if len(seen) == 1:
            return httpx.Response(200, json={"choices": [{"message": {"content": "import bpy"}}]})
        return httpx.Response(401, json={"error": {"message": "No auth credentials found"}})

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        # Positive control: a good call returns the content and did send the key.
        assert (
            commission.openrouter_complete(client.post, "m/x", "p", api_key="sk-or-AUDIT")
            == "import bpy"
        )
        with pytest.raises(httpx.HTTPStatusError) as ei:
            commission.openrouter_complete(
                client.post, "m/x", "p", api_key="sk-or-AUDIT", sleep_fn=lambda _s: None
            )
    assert seen == ["Bearer sk-or-AUDIT"] * 4  # one good call, then three tries
    msg = str(ei.value)
    assert msg.startswith("Client error '401 Unauthorized' for url ")
    assert "sk-or-AUDIT" not in msg


def test_tripo_provider_error_names_the_code_not_the_key():
    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tripo-AUDIT-key"
        if request.url.path.endswith("/upload"):
            return httpx.Response(200, json={"code": 0, "data": {"image_token": "ft-1"}})
        return httpx.Response(200, json={"code": 2010, "message": "insufficient credit"})

    t = image3d.TripoTransport()
    t._client = httpx.Client(transport=httpx.MockTransport(_handler))
    try:
        # Positive control: the upload goes through with the key in its header.
        assert t.upload(b"\x89PNG", "tripo-AUDIT-key") == "ft-1"
        with pytest.raises(image3d.Image3DError) as ei:
            t.create_task("ft-1", "tripo-AUDIT-key")
    finally:
        t._client.close()
    assert str(ei.value) == "tripo error 2010: insufficient credit"


# --------------------------------------------------------------------------- per-row failures


class _Store:
    def __init__(self, files: dict[str, bytes]):
        self.files = files

    def exists(self, rel: str) -> bool:
        return rel in self.files

    def read(self, rel: str) -> bytes:
        return self.files[rel]


def test_structure_sidecar_failures_name_the_file(caplog):
    caplog.set_level(logging.DEBUG, logger="app.structure_records")
    store = _Store(
        {
            "gen/good__structure.json": json.dumps({"species": "zea_mays"}).encode(),
            "gen/bad__structure.json": b"{not json",
            "gen/nospecies__structure.json": b'{"leaf_axis_count": 3}',
        }
    )
    # Positive controls: a good sidecar loads, an absent one is None; neither logs.
    assert structure_records.load_sidecar(store, "gen/good.glb") == {"species": "zea_mays"}
    assert structure_records.load_sidecar(store, "gen/absent.glb") is None
    assert _records(caplog, "app.structure_records") == []

    assert structure_records.load_sidecar(store, "gen/bad.glb") is None
    assert structure_records.load_sidecar(store, "gen/nospecies.glb") is None
    assert _records(caplog, "app.structure_records") == [
        (
            logging.WARNING,
            "structure sidecar gen/bad__structure.json is not valid JSON: "
            "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
        ),
        (
            logging.WARNING,
            "structure sidecar gen/nospecies__structure.json missing 'species' key; ignoring",
        ),
    ]


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 200, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_contact_sheet_batch_logs_each_failure_by_output_and_condition(
    monkeypatch, tmp_path, caplog
):
    caplog.set_level(logging.DEBUG, logger="app.judge_render")
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "ok.glb").write_bytes(b"glTF-ok")
    (tmp_path / "g" / "broken.glb").write_bytes(b"glTF-broken")
    outputs = {
        1: SimpleNamespace(asset_path="g/ok.glb"),
        2: SimpleNamespace(asset_path="g/broken.glb"),
    }
    db = SimpleNamespace(get=lambda _model, oid: outputs.get(oid))

    def _capture(glb_abs, azimuths, elev):
        if glb_abs.endswith("broken.glb"):
            raise RuntimeError("WebGL context lost")
        return [_png() for _ in azimuths]

    res = judge_render.render_contact_sheets(db, [1, 2, 3], "multi4", capture_multi=_capture)

    assert res == {
        "rendered": 1,  # positive control: the good output rendered in the same batch
        "errors": 2,
        "failures": [
            {"oid": 2, "error": "RuntimeError: WebGL context lost"},
            {"oid": 3, "error": "LookupError: ModelOutput 3 not found"},
        ],
    }
    assert _records(caplog, "app.judge_render") == [
        (
            logging.WARNING,
            "contact-sheet render failed for output 2 (multi4): WebGL context lost",
        ),
        (
            logging.WARNING,
            "contact-sheet render failed for output 3 (multi4): ModelOutput 3 not found",
        ),
    ]
    assert all(r.exc_info is not None for r in caplog.records if r.name == "app.judge_render")


def test_public_export_logs_exactly_which_outputs_a_posture_drops(caplog):
    caplog.set_level(logging.DEBUG, logger="app.public_export")
    rows = {
        1: SimpleNamespace(source="commissioned", license=None),  # ours: kept
        2: SimpleNamespace(source="objaverse", license="CC-BY-NC-4.0"),  # not redistributable
        3: SimpleNamespace(source="found:xfrog", license="CC0-1.0"),  # hard-excluded
        4: SimpleNamespace(source="objaverse", license="CC0-1.0"),  # gated below
    }
    db = SimpleNamespace(get=lambda _model, oid: rows.get(oid))

    kept_all = public_export.IncludeSet(output_ids={1})
    public_export.filter_include_for_posture(db, kept_all, "redistribute", gated=set())
    assert kept_all.output_ids == {1}
    assert _records(caplog, "app.public_export") == []  # positive control: nothing dropped, quiet

    inc = public_export.IncludeSet(output_ids={1, 2, 3, 4, 99})
    public_export.filter_include_for_posture(db, inc, "redistribute", gated={4})
    assert inc.output_ids == {1}
    assert _records(caplog, "app.public_export") == [
        (logging.INFO, "posture redistribute dropped 4 output ids: [2, 3, 4, 99]")
    ]


def test_generator_without_paradigm_warns_naming_the_slug(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="app.ingest")
    monkeypatch.setattr(config, "ARENA_VOTE_PARADIGMS", frozenset({"image_recon", "agentic"}))
    db = new_db()
    try:
        # Positive control: a generator created with a paradigm is quiet.
        g1 = ingest.upsert_generator(db, "audit-with-paradigm", paradigm="agentic")
        assert g1.paradigm == "agentic"
        assert _records(caplog, "app.ingest") == []

        g2 = ingest.upsert_generator(db, "audit-no-paradigm")
        assert g2.slug == "audit-no-paradigm" and not g2.paradigm
        assert _records(caplog, "app.ingest") == [
            (
                logging.WARNING,
                "generator 'audit-no-paradigm' created with no paradigm — it is OFF the arena "
                "vote roster (config.ARENA_VOTE_PARADIGMS=['agentic', 'image_recon']) and will "
                "never be served for voting. Pass paradigm= to make it votable.",
            )
        ]
    finally:
        close_db(db)


def test_dangling_gold_pair_is_logged_by_id_and_skipped(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="app.routes.vote")
    db = SimpleNamespace(get=lambda _model, _id: None)

    # Positive control: no gold pair at all is the ordinary case and logs nothing.
    monkeypatch.setattr(vote_routes.matchmaking, "pick_gold_pair", lambda _db: None)
    assert vote_routes._build_gold_comparison(db, "sess-AUDIT-cookie", object()) is None
    assert _records(caplog, "app.routes.vote") == []

    gp = SimpleNamespace(id=41, good_output_id=5, bad_output_id=6, task_id=7)
    monkeypatch.setattr(vote_routes.matchmaking, "pick_gold_pair", lambda _db: gp)
    assert vote_routes._build_gold_comparison(db, "sess-AUDIT-cookie", object()) is None
    assert _records(caplog, "app.routes.vote") == [
        (logging.WARNING, "skipping dangling gold pair 41 (task/output deleted)")
    ]
    # The voter's session id is their bearer cookie: it never belongs in a log line.
    assert "sess-AUDIT-cookie" not in _all_text(caplog)
