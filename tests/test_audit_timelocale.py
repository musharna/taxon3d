"""Time, timezone and locale audit: DST, naive vs aware datetimes, ISO parsing, non-UTF-8 locales,
and how a path written into a pointer file is resolved.

Every test here makes an exact-value assertion and carries a positive control: the valid path is
asserted in the same test, so a broken fixture cannot pass for a fixed bug. Each strict xfail
reproduces one bug found by reading the code; it is pinned to `raises=AssertionError` and its
positive control raises `ControlFailed` (not an AssertionError), so a broken control fails the
test outright and cannot be absorbed by the xfail.

Locale tests run the real module in a CHILD interpreter, because the suite runs in Python's
UTF-8 mode (a C/POSIX locale turns it on), where `open()` without `encoding=` is UTF-8 and the
bug cannot show. The child gets `-X utf8=0`, `LC_ALL=C` and `PYTHONCOERCECLOCALE=0`, so its
locale codec is ASCII, the one non-UTF-8 locale every POSIX host has. Windows' cp1252 and a
Latin-1 locale fail the same way on the characters they lack ("→", "—" under Latin-1). The
control runs the same child with `-X utf8=1`. Blender and every external tool are fakes: a
patched `subprocess.run`, or a tiny executable standing in for `blender`. Nothing reaches the
network.
"""

from __future__ import annotations

import datetime as real_dt
import json
import os
import subprocess
import sys
import textwrap
import time
import types
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from app import envfile, service
from app.models import Category, Comparison, Criterion, Generator, ModelOutput, Task, Vote

ROOT = Path(__file__).resolve().parent.parent
UTC = real_dt.timezone.utc

posix_only = pytest.mark.skipif(os.name != "posix", reason="needs a POSIX C locale and shebangs")


class ControlFailed(Exception):
    """The positive control did not hold, so the bug assertion that follows would prove nothing."""


def _control(ok: bool, msg: str) -> None:
    if not ok:
        raise ControlFailed(msg)


# --------------------------------------------------------------------------- helpers


@pytest.fixture
def process_tz(monkeypatch):
    """Set the process time zone (TZ + tzset) for one test and restore it afterwards."""

    def _set(name: str) -> None:
        monkeypatch.setenv("TZ", name)
        time.tzset()

    yield _set
    monkeypatch.undo()
    time.tzset()


def _run_child(code: str, *, utf8: bool, data_dir: Path, args: tuple[str, ...] = ()) -> dict:
    """Run `code` in a child interpreter under a UTF-8 (control) or ASCII (C) locale.

    The child prints one JSON object on its last stdout line; its own encoding report is merged in
    so each caller can check the locale really took."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LC_", "LANG", "PYTHONUTF8", "PYTHONIOENCODING"))
    }
    env.update(
        LC_ALL="C",
        PYTHONCOERCECLOCALE="0",
        PYTHONPATH=str(ROOT),
        BIO3D_DATA_DIR=str(data_dir),
    )
    prelude = (
        "import json as _j, locale as _l, sys as _s\n"
        "_ENC = {'enc': _l.getencoding(), 'utf8_mode': _s.flags.utf8_mode}\n"
    )
    epilogue = "\nprint(_j.dumps({**_ENC, **OUT}))\n"
    proc = subprocess.run(
        [sys.executable, "-X", f"utf8={1 if utf8 else 0}", "-c", prelude + code + epilogue, *args],
        env=env,
        cwd=str(ROOT),
        capture_output=True,
        timeout=180,
    )
    if proc.returncode != 0:
        raise ControlFailed(f"child crashed: {proc.stderr.decode('utf-8', 'replace')[-2000:]}")
    out = json.loads(proc.stdout.decode("ascii").strip().splitlines()[-1])
    want = 1 if utf8 else 0
    _control(out["utf8_mode"] == want, f"child utf8_mode {out['utf8_mode']} != {want}")
    _control(out["enc"] == "ANSI_X3.4-1968", f"child locale codec is {out['enc']!r}, not ASCII")
    return out


def _fake_exe(path: Path, body: str) -> Path:
    """A stand-in for an external binary (Blender): a Python script with a shebang."""
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(0o755)
    return path


# --------------------------------------------------------------------------- the harness itself


@posix_only
def test_child_locale_harness_really_switches_the_codec(tmp_path):
    """Control for every locale test below: the C-locale child really writes ASCII, and the
    UTF-8-mode child really writes UTF-8, through a bare `Path.write_text`."""
    code = (
        "from pathlib import Path\n"
        "p = Path(_s.argv[1])\n"
        "try:\n"
        "    p.write_text('stem \\u2192 leaf')\n"
        "    OUT = {'bytes': p.read_bytes().hex()}\n"
        "except UnicodeEncodeError as e:\n"
        "    OUT = {'raised': type(e).__name__, 'encoding': e.encoding}\n"
    )
    target = str(tmp_path / "probe.txt")
    utf8 = _run_child(code, utf8=True, data_dir=tmp_path, args=(target,))
    ascii_ = _run_child(code, utf8=False, data_dir=tmp_path, args=(target,))
    assert utf8["bytes"] == "stem \u2192 leaf".encode("utf-8").hex()
    assert {k: ascii_[k] for k in ("raised", "encoding")} == {
        "raised": "UnicodeEncodeError",
        "encoding": "ascii",
    }


# --------------------------------------------------------------------------- commission.run_bpy

_RUN_BPY_CHILD = """
import subprocess, tempfile
from pathlib import Path
from app import commission

SCRIPT = _s.argv[1].encode('ascii').decode('unicode_escape')
seen = {}

def fake_run(cmd, *, env, cwd, **kw):  # stands in for Blender: report what it would have read
    seen['gen_is_utf8'] = Path(env['GEN_SCRIPT']).read_bytes() == SCRIPT.encode('utf-8')
    seen['runner_is_utf8'] = Path(cmd[-1]).read_bytes() == commission.RUNNER_SRC.encode('utf-8')
    return subprocess.CompletedProcess(cmd, commission.EXIT_MODEL_ERROR, stdout='',
                                       stderr='Traceback\\n@@BIO3D_MODEL_ERROR@@\\n')

subprocess.run = fake_run
try:
    res = commission.run_bpy(SCRIPT, out_glb=Path(tempfile.mkdtemp()) / 'out.glb')
    OUT = {'status': res['status'], **seen}
except Exception as e:
    OUT = {'raised': type(e).__name__, **seen}
"""

_EXPECTED_RUN = {"status": "script_error", "gen_is_utf8": True, "runner_is_utf8": True}


def _payload(out: dict) -> dict:
    return {k: v for k, v in out.items() if k not in ("enc", "utf8_mode")}


@posix_only
@pytest.mark.parametrize(
    "script",
    [
        "import bpy\\nraise ValueError('no mesh')\\n",  # pure ASCII from the model
        "import bpy\\n# stem \\u2192 leaf\\nraise ValueError('no mesh')\\n",  # one arrow
    ],
    ids=["ascii-model-script", "non-ascii-model-script"],
)
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="commission.run_bpy writes gen.py/runner.py with the locale codec; RUNNER_SRC holds "
    "an em dash, so under a non-UTF-8 locale every run raises UnicodeEncodeError",
)
def test_run_bpy_writes_scripts_as_utf8_under_a_non_utf8_locale(tmp_path, script):
    control = _payload(_run_child(_RUN_BPY_CHILD, utf8=True, data_dir=tmp_path, args=(script,)))
    _control(control == _EXPECTED_RUN, f"UTF-8 control: {control}")
    got = _payload(_run_child(_RUN_BPY_CHILD, utf8=False, data_dir=tmp_path, args=(script,)))
    assert got == _EXPECTED_RUN


# --------------------------------------------------------------------------- Blender stderr decode

_DECODE_CHILD = """
import tempfile
from pathlib import Path
which, fake = _s.argv[1], _s.argv[2]
try:
    if which == 'agentic.render_glb_png':
        from app import agentic
        agentic.render_glb_png(Path(tempfile.mkdtemp()) / 'in.glb', blender_bin=fake, timeout_s=60)
    else:
        from app import commission
        commission.preflight_sandbox(blender_bin=fake)
    OUT = {'raised': None}
except Exception as e:
    OUT = {'raised': type(e).__name__, 'petale_in_message': 'P\\u00e9tale' in str(e)}
"""

_DECODE_EXPECTED = {
    "agentic.render_glb_png": {"raised": "RuntimeError", "petale_in_message": True},
    "commission.preflight_sandbox": {"raised": "HarnessError", "petale_in_message": True},
}


@posix_only
@pytest.mark.parametrize("which", sorted(_DECODE_EXPECTED))
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Blender's stderr is decoded with the locale codec (subprocess text=True), so one "
    "non-ASCII byte raises UnicodeDecodeError instead of the module's own failure",
)
def test_blender_stderr_with_utf8_bytes_is_reported_not_crashed_on(tmp_path, which):
    # Blender prints the names it imports; a mesh called "Pétale" is ordinary botany.
    fake = _fake_exe(
        tmp_path / "blender",
        """
        import sys
        sys.stderr.buffer.write("Mesh 'P\\u00e9tale' has no UVs\\n".encode("utf-8"))
        sys.exit(1)
        """,
    )
    args = (which, str(fake))
    control = _payload(_run_child(_DECODE_CHILD, utf8=True, data_dir=tmp_path, args=args))
    _control(control == _DECODE_EXPECTED[which], f"UTF-8 control: {control}")
    got = _payload(_run_child(_DECODE_CHILD, utf8=False, data_dir=tmp_path, args=args))
    assert got == _DECODE_EXPECTED[which]


# --------------------------------------------------------------------------- reference sidecars

_SIDECAR = {
    "subject": "Rosa canina, whole shrub",
    "file": "rose_ref_clean.jpg",
    "source": "iNaturalist",
    "source_url": "https://www.inaturalist.org/photos/123456",
    "download_url": "https://inaturalist-open-data.s3.amazonaws.com/photos/123456/original.jpg",
    "license": "CC-BY-4.0",
    "author": "Jos\u00e9 Mu\u00f1oz",
    "attribution": "\u00a9 Jos\u00e9 Mu\u00f1oz, CC BY 4.0",
    "title": "Dog rose",
    "note": "re-sourced",
}

_SIDECAR_CHILD = """
from app import config
d = config.ASSET_DIR / 'reference'
d.mkdir(parents=True, exist_ok=True)
(d / 'rose_ref.json').write_bytes(_s.argv[2].encode('ascii').decode('unicode_escape').encode('utf-8'))
try:
    if _s.argv[1] == 'reference_provenance.cleared_reference_images':
        from app import reference_provenance
        got = reference_provenance.cleared_reference_images()
    else:
        from app import reference_qa
        got = reference_qa.recon_input_photo_ids(d)
    OUT = {'got': sorted(got)}
except Exception as e:
    OUT = {'raised': type(e).__name__, 'msg': str(e)[-160:]}
"""

_SIDECAR_EXPECTED = {
    "reference_provenance.cleared_reference_images": {"got": ["rose_ref_clean.jpg"]},
    "reference_qa.recon_input_photo_ids": {"got": ["inat:123456"]},
}


@posix_only
@pytest.mark.parametrize("which", sorted(_SIDECAR_EXPECTED))
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="reference sidecars are read with the locale codec; a UTF-8 author name raises under "
    "a non-UTF-8 locale (provenance reports a valid file as 'not valid JSON')",
)
def test_utf8_reference_sidecar_is_read_under_a_non_utf8_locale(tmp_path, which):
    # The file is the JSON a human curator writes: UTF-8, non-ASCII author kept as-is.
    payload = json.dumps(_SIDECAR, ensure_ascii=False).encode("unicode_escape").decode("ascii")
    control = _payload(
        _run_child(_SIDECAR_CHILD, utf8=True, data_dir=tmp_path / "u", args=(which, payload))
    )
    _control(control == _SIDECAR_EXPECTED[which], f"UTF-8 control: {control}")
    got = _payload(
        _run_child(_SIDECAR_CHILD, utf8=False, data_dir=tmp_path / "a", args=(which, payload))
    )
    assert got == _SIDECAR_EXPECTED[which]


# --------------------------------------------------------------------------- envfile: BOM


def _write_env(root: Path, text: str, *, bom: bool) -> None:
    (root / ".env").write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="envfile reads .env as 'utf-8', not 'utf-8-sig': a BOM (Windows Notepad) is glued "
    "onto the first key, so OPENROUTER_API_KEY loads as '\\ufeffOPENROUTER_API_KEY'",
)
def test_env_file_with_a_utf8_bom_loads_its_first_key(tmp_path):
    text = "OPENROUTER_API_KEY=sk-or-test\r\nOTHER=2\r\n"
    plain, bommed = tmp_path / "plain", tmp_path / "bom"
    plain.mkdir()
    bommed.mkdir()
    _write_env(plain, text, bom=False)
    _write_env(bommed, text, bom=True)

    control: dict[str, str] = {}
    _control(
        envfile.load_env_file(plain, control) == ["OPENROUTER_API_KEY", "OTHER"]
        and control == {"OPENROUTER_API_KEY": "sk-or-test", "OTHER": "2"},
        f"CRLF file without a BOM: {control}",
    )
    env: dict[str, str] = {}
    loaded = envfile.load_env_file(bommed, env)
    assert (loaded, env) == (
        ["OPENROUTER_API_KEY", "OTHER"],
        {"OPENROUTER_API_KEY": "sk-or-test", "OTHER": "2"},
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="a UTF-8 BOM before BIO3D_DATABASE_URL hides it from the DB_DESTINATION_VARS guard: "
    "load_env_file sets '\\ufeffBIO3D_DATABASE_URL' instead of raising UnsafeEnvFile",
)
def test_env_file_guard_sees_a_database_var_behind_a_bom(tmp_path):
    plain, bommed = tmp_path / "plain", tmp_path / "bom"
    plain.mkdir()
    bommed.mkdir()
    text = "BIO3D_DATABASE_URL=sqlite:///data/study/arena-study.db\n"
    _write_env(plain, text, bom=False)
    _write_env(bommed, text, bom=True)
    with pytest.raises(envfile.UnsafeEnvFile):
        envfile.load_env_file(plain, {})  # control: the guard works on a plain file

    env: dict[str, str] = {}
    try:
        loaded = envfile.load_env_file(bommed, env)
    except envfile.UnsafeEnvFile:
        loaded = "refused"
    assert (loaded, env) == ("refused", {})


# --------------------------------------------------------------------------- envfile: gitdir


def _worktree_pair(tmp_path: Path) -> tuple[Path, Path]:
    main = tmp_path / "repos" / "main"
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    (main / ".env").write_text("K=v\n", encoding="utf-8")
    wt = tmp_path / "repos" / "wt"
    wt.mkdir()
    return main, wt


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="find_env_file resolves a RELATIVE 'gitdir:' (git worktree --relative-paths) against "
    "the process cwd, not the worktree, so the main checkout's .env is missed or misresolved",
)
def test_relative_gitdir_pointer_is_resolved_against_the_worktree(tmp_path, monkeypatch):
    main, wt = _worktree_pair(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    (wt / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'wt'}\n", encoding="utf-8")
    _control(envfile.find_env_file(wt) == main / ".env", "absolute gitdir control")

    (wt / ".git").write_text("gitdir: ../main/.git/worktrees/wt\n", encoding="utf-8")
    found = envfile.find_env_file(wt)
    assert found is not None and found.resolve() == (main / ".env").resolve()


# --------------------------------------------------------------------------- exported timestamps

# EU clocks spring forward at 01:00 UTC on 29 March 2026 (Berlin 02:00 CET -> 03:00 CEST), so
# 01:30 UTC is 03:30 in Berlin: a naive "01:30" read as Berlin time is an hour early.
VOTED = real_dt.datetime(2026, 3, 29, 1, 30, 0)  # naive, as SQLite hands it back (UTC)
VOTED_EPOCH = 1774747800


def _seed_vote(db, created: real_dt.datetime) -> int:
    tag = uuid.uuid4().hex[:10]
    cat = Category(slug=f"tl-{tag}", name="Audit")
    gen = Generator(slug=f"tl-{tag}", name=f"Audit {tag}", kind="model")
    crit = Criterion(slug=f"tl-{tag}", name="Audit")
    db.add_all([cat, gen, crit])
    db.flush()
    task = Task(category_id=cat.id, title=f"tl {tag}", prompt="p", active=True)
    db.add(task)
    db.flush()
    a = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"tl/{tag}-a.glb")
    b = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"tl/{tag}-b.glb")
    db.add_all([a, b])
    db.flush()
    comp = Comparison(
        task_id=task.id,
        output_a_id=a.id,
        output_b_id=b.id,
        criterion_id=crit.id,
        session_id=f"s-{tag}",
    )
    db.add(comp)
    db.flush()
    db.add(Vote(comparison_id=comp.id, winner="a", session_id=f"s-{tag}", created=created))
    db.flush()
    db.expire_all()  # read it back the way a request does: from the database
    return comp.id


def test_epoch_constant_is_the_instant_it_names():
    assert real_dt.datetime(2026, 3, 29, 1, 30, tzinfo=UTC).timestamp() == VOTED_EPOCH
    assert real_dt.datetime(2026, 3, 29, 3, 30, tzinfo=ZoneInfo("Europe/Berlin")).timestamp() == (
        VOTED_EPOCH
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="dataset.build_preference_records emits voted_at as a naive ISO string; the stored "
    "value is UTC, so a consumer outside UTC parses it hours off",
)
def test_dataset_voted_at_names_its_utc_offset(db_session, process_tz):
    from app import dataset

    process_tz("Europe/Berlin")
    comp_id = _seed_vote(db_session, VOTED)
    rec = dataset.build_preference_records(db_session, comparison_ids={comp_id})
    _control(rec["n_votes"] == 1, f"one vote expected, got {rec['n_votes']}")
    voted_at = rec["votes"][0]["voted_at"]
    _control(voted_at.startswith("2026-03-29T01:30:00"), f"wall clock lost: {voted_at!r}")
    # What a dataset consumer does with the string: parse it and take the instant.
    assert real_dt.datetime.fromisoformat(voted_at).timestamp() == VOTED_EPOCH


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="scripts/export_hf_dataset._iso serialises the naive UTC columns without an offset, "
    "so every HF dataset timestamp reads as local time to its consumer",
)
def test_hf_export_timestamps_name_their_utc_offset(process_tz):
    from scripts import export_hf_dataset

    process_tz("Europe/Berlin")
    _control(export_hf_dataset._iso(None) is None, "None must stay None")
    aware = export_hf_dataset._iso(VOTED.replace(tzinfo=UTC))
    _control(aware == "2026-03-29T01:30:00+00:00", f"aware input: {aware!r}")
    got = export_hf_dataset._iso(VOTED)
    assert real_dt.datetime.fromisoformat(got).timestamp() == VOTED_EPOCH


# --------------------------------------------------------------------------- guards that hold


def test_import_public_parses_the_export_format_back_to_the_same_value():
    """export_public._row_to_dict writes .isoformat(); import_public parses it back. A whole-second
    value has no fraction in isoformat, and a DST-gap wall time (02:30 Berlin does not exist on
    this date) is still a valid UTC value: both must survive exactly. Non-DateTime columns pass
    through untouched."""
    from scripts.import_public import _coerce_datetimes

    gap = real_dt.datetime(2026, 3, 29, 2, 30, 0)
    frac = real_dt.datetime(2026, 10, 25, 1, 59, 59, 999999)
    for value in (gap, frac, VOTED):
        out = _coerce_datetimes(Vote, {"created": value.isoformat(), "winner": "a"})
        assert out == {"created": value, "winner": "a"}
    aware = _coerce_datetimes(Vote, {"created": "2026-03-29T01:30:00Z", "winner": "tie"})
    assert aware == {"created": VOTED.replace(tzinfo=UTC), "winner": "tie"}
    assert _coerce_datetimes(Vote, {"created": None}) == {"created": None}


@pytest.mark.parametrize(
    "value, expected",
    [
        # 06:30Z = 01:30 EST, one real hour before NOW; the wall clocks are two hours apart.
        (real_dt.datetime(2026, 3, 8, 1, 30, tzinfo=ZoneInfo("America/New_York")), "1h ago"),
        (real_dt.datetime(2026, 3, 8, 6, 30), "1h ago"),  # same instant, naive UTC
        (real_dt.datetime(2026, 3, 8, 5, 30), "2h ago"),  # control: two real hours
        (real_dt.datetime(2026, 3, 8, 7, 29, 1), "just now"),
    ],
)
def test_relative_time_counts_real_hours_across_a_dst_jump(
    value, expected, monkeypatch, process_tz
):
    """NOW is 07:30Z on 8 March 2026, half an hour after New York sprang forward (07:00Z)."""
    now = real_dt.datetime(2026, 3, 8, 7, 30, tzinfo=UTC)

    class _Fixed(real_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz is not None else now.replace(tzinfo=None)

    monkeypatch.setattr(
        service, "dt", types.SimpleNamespace(datetime=_Fixed, timezone=real_dt.timezone)
    )
    process_tz("America/New_York")
    assert service._relative_time(value) == expected


def test_backup_retention_compares_instants_not_wall_clocks():
    """boto3 hands LastModified back tz-aware; the cutoff is 30 days before an aware UTC now that
    falls just after the EU spring-forward. A key exactly at the cutoff is kept (strict <); one
    second older, written as Berlin local time with its own offset, is pruned. Seven newer keys
    fill the min_keep floor so the age rule is what decides."""
    from scripts.backup_to_r2 import to_prune

    now = real_dt.datetime(2026, 3, 29, 12, 0, tzinfo=UTC)
    cutoff = now - real_dt.timedelta(days=30)  # 2026-02-27T12:00Z
    berlin = ZoneInfo("Europe/Berlin")
    fresh = [(f"prod-db/fresh{i}.db", now - real_dt.timedelta(days=i)) for i in range(7)]
    keys = fresh + [
        ("prod-db/at-cutoff.db", cutoff.astimezone(berlin)),
        ("prod-db/one-second-older.db", (cutoff - real_dt.timedelta(seconds=1)).astimezone(berlin)),
        ("prod-db/year-old.db", real_dt.datetime(2025, 3, 29, 12, 0, tzinfo=UTC)),
    ]
    assert to_prune(keys, keep_days=30, now=now) == [
        "prod-db/one-second-older.db",
        "prod-db/year-old.db",
    ]
    assert to_prune(keys[:8], keep_days=30, now=now) == []  # control: nothing past the cutoff
