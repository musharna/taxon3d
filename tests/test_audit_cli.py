"""CLI audit: exit codes, stdout vs stderr, --help, bad flags and missing arguments.

Every script here is driven in-process through its own `main()` with `sys.argv` (or an argv
list) set by the test. Nothing reaches the network, a GPU, Blender or a paid API: each such
call is replaced with a recorder, and every file a script writes is redirected under tmp_path.

Tests marked `xfail(strict=True)` reproduce a real bug: they assert the behaviour the script's
own docstring or help promises, fail on the current code, and will turn into an XPASS (a
failure, because strict) the day the bug is fixed, so the marker has to come off with the fix.
Each one sits beside a positive control showing the valid path still works.
"""

from __future__ import annotations

import json
import sys

import pytest


# --- scripts that take no arguments: `--help` must not run the job -------------------------
#
# A user who types `script.py --help` expects usage text and exit 0. These scripts never read
# argv, so `--help` runs the whole job: it overwrites a tracked file and, for fetch_benchmarks,
# goes to the network.


def _readme_stats_setup(monkeypatch, tmp_path):
    from scripts import readme_stats

    out = tmp_path / "readme.json"
    monkeypatch.setattr(readme_stats, "OUT", out)
    monkeypatch.setattr(
        readme_stats,
        "compute",
        lambda db: {"outputs_votable": 7, "entrants": 3, "tasks_active": 2, "votes": 11},
    )

    class _FixedDate:
        @staticmethod
        def today():
            import datetime

            return datetime.date(2026, 12, 15)

    monkeypatch.setattr(readme_stats, "date", _FixedDate)
    return readme_stats, out


def test_readme_stats_without_arguments_writes_the_snapshot(monkeypatch, tmp_path, capsys):
    readme_stats, out = _readme_stats_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["readme_stats.py"])
    assert readme_stats.main() == 0
    expected = {
        "outputs_votable": 7,
        "entrants": 3,
        "tasks_active": 2,
        "votes": 11,
        "measured": "2026-12-15",
    }
    assert json.loads(out.read_text()) == expected
    assert json.loads(capsys.readouterr().out) == expected


@pytest.mark.xfail(
    strict=True,
    reason="readme_stats.py ignores argv: --help overwrites docs/stats/readme.json",
)
def test_readme_stats_help_prints_usage_and_writes_nothing(monkeypatch, tmp_path, capsys):
    readme_stats, out = _readme_stats_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["readme_stats.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        readme_stats.main()
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
    assert not out.exists()


def _fetch_benchmarks_setup(monkeypatch, tmp_path):
    from scripts import fetch_benchmarks

    assets = tmp_path / "assets"
    manifest = tmp_path / "manifest.json"
    monkeypatch.setattr(fetch_benchmarks, "ASSETS", assets)
    monkeypatch.setattr(fetch_benchmarks, "MANIFEST", manifest)
    manifest.write_text("[]\n")
    urls: list[str] = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"HEADER    UBIQUITIN\n"

    def _urlopen(url, timeout):
        urls.append(url)
        return _Resp()

    monkeypatch.setattr(fetch_benchmarks.urllib.request, "urlopen", _urlopen)
    return fetch_benchmarks, assets, manifest, urls


def test_fetch_benchmarks_without_arguments_fetches_and_records(monkeypatch, tmp_path, capsys):
    fetch_benchmarks, assets, manifest, urls = _fetch_benchmarks_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["fetch_benchmarks.py"])
    assert fetch_benchmarks.main() == 0
    assert urls == ["https://files.rcsb.org/download/1UBQ.pdb"]
    assert (assets / "1ubq.pdb").read_bytes() == b"HEADER    UBIQUITIN\n"
    assert json.loads(manifest.read_text()) == [
        {
            "task_slug": "1ubq-fold",
            "category": "proteins",
            "title": "Ubiquitin (1UBQ) — real fold reference",
            "prompt": "Ubiquitin, 76 residues — a benchmark reference fold.",
            "generator_slug": "rcsb-experimental",
            "generator_name": "RCSB experimental",
            "file": "assets/1ubq.pdb",
            "format": "pdb",
            "source": "https://www.rcsb.org/structure/1UBQ",
            "license": "CC0",
            "attribution": "RCSB PDB (1UBQ)",
        }
    ]
    assert capsys.readouterr().out == "  + 1UBQ\nmanifest now has 1 entries\n"


@pytest.mark.xfail(
    strict=True,
    reason="fetch_benchmarks.py ignores argv: --help downloads from RCSB and rewrites manifest.json",
)
def test_fetch_benchmarks_help_prints_usage_and_fetches_nothing(monkeypatch, tmp_path, capsys):
    fetch_benchmarks, assets, manifest, urls = _fetch_benchmarks_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["fetch_benchmarks.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        fetch_benchmarks.main()
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
    assert urls == []
    assert manifest.read_text() == "[]\n"


def test_gen_og_image_without_arguments_writes_the_card(monkeypatch, tmp_path, capsys):
    from scripts import gen_og_image

    out = tmp_path / "og.png"
    monkeypatch.setattr(gen_og_image, "OUT", out)
    monkeypatch.setattr(sys, "argv", ["gen_og_image.py"])
    gen_og_image.main()
    from PIL import Image

    with Image.open(out) as im:
        assert (im.format, im.size) == ("PNG", (1200, 630))
    assert capsys.readouterr().out == f"wrote {out} ({out.stat().st_size} bytes)\n"


@pytest.mark.xfail(
    strict=True,
    reason="gen_og_image.py ignores argv: --help overwrites the tracked app/static/og-default.png",
)
def test_gen_og_image_help_prints_usage_and_writes_nothing(monkeypatch, tmp_path, capsys):
    from scripts import gen_og_image

    out = tmp_path / "og.png"
    monkeypatch.setattr(gen_og_image, "OUT", out)
    monkeypatch.setattr(sys, "argv", ["gen_og_image.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        gen_og_image.main()
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
    assert not out.exists()


def _render_gt_setup(monkeypatch):
    from types import SimpleNamespace

    from scripts import render_gt

    class _Session:
        def execute(self, _stmt):
            rows = [SimpleNamespace(species_slug="zea_mays"), SimpleNamespace(species_slug=None)]
            return SimpleNamespace(scalars=lambda: rows)

        def close(self):
            pass

    baked: list[str] = []
    monkeypatch.setattr(render_gt, "SessionLocal", _Session)
    monkeypatch.setattr(
        render_gt, "representative_gt_npy", lambda sp: render_gt.Path(f"/gt/{sp}/scan_0.npy")
    )

    def _bake(sp):
        baked.append(sp)
        return f"gt/{sp}.glb"

    monkeypatch.setattr(render_gt, "bake_species_gt", _bake)
    monkeypatch.setattr(render_gt.config, "GT_BUNDLE_DIR", render_gt.Path("/gt"))
    return render_gt, baked


def test_render_gt_without_arguments_bakes_each_species(monkeypatch, capsys):
    render_gt, baked = _render_gt_setup(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["render_gt.py"])
    assert render_gt.main() == 0
    assert baked == ["zea_mays"]
    assert capsys.readouterr().out == (
        "GT bundle: /gt\n  baked zea_mays -> gt/zea_mays.glb (from scan_0.npy)\n"
        "done: baked 1, skipped 0\n"
    )


@pytest.mark.xfail(
    strict=True,
    reason="render_gt.py ignores argv: --help re-bakes and overwrites every GT GLB in storage",
)
def test_render_gt_help_prints_usage_and_bakes_nothing(monkeypatch, capsys):
    render_gt, baked = _render_gt_setup(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["render_gt.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        render_gt.main()
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
    assert baked == []


# --- dry runs that spend money or write anyway -------------------------------------------


def _judge_vlm_setup(monkeypatch):
    from scripts import judge_vlm

    calls: list[str] = []

    def _client():
        calls.append("anthropic_client")
        return object()

    def _browser():
        calls.append("browser")
        return object()

    def _run_batch(db, **kw):
        calls.append("run_batch")
        return {"written": 0, "skipped": 0, "errors": 0}

    import app.llm
    import scripts.judge_capture

    monkeypatch.setattr(app.llm, "anthropic_client", _client)
    monkeypatch.setattr(scripts.judge_capture, "browser_capture_multi_factory", _browser)
    monkeypatch.setattr(judge_vlm, "run_batch", _run_batch)
    monkeypatch.setattr(judge_vlm, "run_batch_api", _run_batch)
    monkeypatch.setattr(
        judge_vlm,
        "enumerate_sample",
        lambda db, task_ids, criterion_slug, per_output_k: [
            {"swap_group": "g1", "output_a_id": 1, "output_b_id": 2},
            {"swap_group": "g1", "output_a_id": 2, "output_b_id": 1},
        ],
    )
    monkeypatch.setattr(judge_vlm, "existing_swap_orders", lambda db: {("g1", 1, 2)})
    return judge_vlm, calls


def test_judge_vlm_sample_dry_run_counts_calls_and_spends_nothing(monkeypatch, capsys):
    judge_vlm, calls = _judge_vlm_setup(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["judge_vlm.py", "--sample", "--dry-run", "--tasks", "10,11"])
    assert judge_vlm.main() == 0
    assert calls == []
    assert capsys.readouterr().out == (
        "sample scope: tasks=[10, 11] criterion='overall' k=3 "
        "→ 1 pairs / 2 ordered rows; 1 uncovered (≈ API calls)\n"
    )


def test_judge_vlm_dry_run_alone_never_reaches_the_paid_judge(monkeypatch, capsys):
    """Was a bug (this audit, #461): --dry-run without --sample started the paid full grid."""
    judge_vlm, calls = _judge_vlm_setup(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["judge_vlm.py", "--dry-run"])
    with pytest.raises(SystemExit) as exc:
        judge_vlm.main()
    assert exc.value.code == 2
    assert calls == []
    cap = capsys.readouterr()
    assert cap.out == ""
    assert cap.err.endswith(
        "judge_vlm.py: error: --dry-run needs --sample (the full grid has no dry run)\n"
    )


# --- sqlite3.connect creates a missing database file -------------------------------------
#
# A bare `sqlite3.connect` CREATES the file when it is missing, so a typo'd path leaves an empty
# 0-byte DB behind and the run dies with an `OperationalError: no such table` traceback, even in
# the default dry run. promote_generators now opens with `mode=ro`/`rw` and refuses; the other
# two still create the file.


def _seed_rederive_db(path):
    from tests.test_rederive_completeness import _seed

    _seed(str(path))


def test_rederive_completeness_dry_run_on_a_real_db(monkeypatch, tmp_path, capsys):
    from scripts import rederive_completeness

    db = tmp_path / "study.db"
    _seed_rederive_db(db)
    monkeypatch.setattr(sys, "argv", ["rederive_completeness.py", "--db", str(db)])
    assert rederive_completeness.main() == 0
    assert capsys.readouterr().out == (
        f"db: {db}\n"
        "  rows scanned: 1  no-inventory: 0  bad-checklist: 0\n"
        "  category flips: 1\n"
        "    malformed -> complete: 1\n"
        "  by taxon: Canis lupus familiaris×1\n"
        "  DRY-RUN — no writes. Re-run with --apply to persist.\n"
    )


@pytest.mark.xfail(
    strict=True,
    reason="rederive_completeness.py --db <missing> creates an empty DB file, then tracebacks",
)
def test_rederive_completeness_missing_db_is_refused_and_not_created(monkeypatch, tmp_path):
    from scripts import rederive_completeness

    typo = tmp_path / "arena-stduy.db"
    monkeypatch.setattr(sys, "argv", ["rederive_completeness.py", "--db", str(typo)])
    try:
        with pytest.raises(SystemExit) as exc:
            rederive_completeness.main()
        assert exc.value.code not in (0, None)
    finally:
        assert not typo.exists()


def test_promote_generators_dry_run_between_real_dbs(monkeypatch, tmp_path, capsys):
    import sqlite3

    from scripts import promote_generators
    from tests.test_promote_generators import _fresh_db, _seed_common, _seed_source

    src, dst = _fresh_db(tmp_path / "src.db"), _fresh_db(tmp_path / "dst.db")
    with sqlite3.connect(src) as c:
        _seed_source(c)
    with sqlite3.connect(dst) as c:
        _seed_common(c)
        c.commit()
    monkeypatch.setattr(
        sys,
        "argv",
        ["promote_generators.py", "--source", src, "--target", dst, "--generator", "fal:new"],
    )
    assert promote_generators.main() == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("WOULD promote (dry-run): {")
    assert "'model_output': 1" in out[0]
    assert out[1:] == [
        "vote-derived tables NOT copied: " + ", ".join(promote_generators.VOTE_DERIVED_TABLES),
        "n_comparisons reset to 0 on every promoted output.",
    ]


def test_promote_generators_dry_run_creates_no_database_files(monkeypatch, tmp_path):
    """Was a bug (this audit, #461): a typo'd path left two empty 0-byte DBs behind."""
    from scripts import promote_generators

    src, dst = tmp_path / "arena-preveiw.db", tmp_path / "arena-stduy.db"
    monkeypatch.setattr(
        sys,
        "argv",
        ["promote_generators.py", "--source", str(src), "--target", str(dst), "--generator", "x"],
    )
    with pytest.raises(promote_generators.PromoteError, match=r"^cannot open database '") as exc:
        promote_generators.main()
    assert str(src) in str(exc.value)
    assert (src.exists(), dst.exists()) == (False, False)


def _tag_cohorts_dbs(tmp_path):
    import sqlite3

    study, prod = tmp_path / "study.db", tmp_path / "prod_copy.db"
    for path in (study, prod):
        con = sqlite3.connect(path)
        con.executescript(
            "CREATE TABLE voter_session (session_id TEXT PRIMARY KEY, trust REAL, "
            "gold_seen INT, gold_passed INT, n_votes INT, captcha_verified INT, created TEXT, "
            "updated TEXT, user_id INT, cohort TEXT);"
            "CREATE TABLE vote (id INTEGER PRIMARY KEY, session_id TEXT);"
        )
        con.commit()
        con.close()
    con = sqlite3.connect(study)
    con.execute("INSERT INTO voter_session (session_id, cohort) VALUES ('s1', 'internal')")
    con.commit()
    con.close()
    con = sqlite3.connect(prod)
    con.execute("INSERT INTO vote (session_id) VALUES ('s1')")
    con.commit()
    con.close()
    return study, prod


def test_tag_cohorts_from_study_tags_a_real_copy(monkeypatch, tmp_path, capsys):
    from scripts import tag_cohorts_from_study

    study, prod = _tag_cohorts_dbs(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["tag_cohorts_from_study.py", "--study", str(study), "--prod-copy", str(prod)]
    )
    assert tag_cohorts_from_study.main() == 0
    assert capsys.readouterr().out == (
        "{'created': 1, 'updated': 0, 'unchanged': 0, 'votes_now_tagged': 1}\n"
    )


@pytest.mark.xfail(
    strict=True,
    reason="tag_cohorts_from_study.py --prod-copy <missing> creates an empty DB, then tracebacks",
)
def test_tag_cohorts_from_study_missing_copy_is_refused_and_not_created(monkeypatch, tmp_path):
    from scripts import tag_cohorts_from_study

    study, _prod = _tag_cohorts_dbs(tmp_path)
    typo = tmp_path / "prod_taged.db"
    monkeypatch.setattr(
        sys, "argv", ["tag_cohorts_from_study.py", "--study", str(study), "--prod-copy", str(typo)]
    )
    try:
        with pytest.raises(SystemExit) as exc:
            tag_cohorts_from_study.main()
        assert exc.value.code not in (0, None)
    finally:
        assert not typo.exists()


# --- exit codes and messages on a refused run --------------------------------------------


def _backfill_db(tmp_path, monkeypatch, *, slug, source):
    import sqlite3

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from scripts import backfill_paradigms
    from tests.test_promote_generators import _fresh_db, _seed_common

    path = _fresh_db(tmp_path / "arena-copy.db")
    with sqlite3.connect(path) as c:
        _seed_common(c)
        c.execute(
            "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
            "VALUES (5, ?, 'G', '', 'model', 0, '')",
            (slug,),
        )
        c.execute(
            "INSERT INTO model_output (id, task_id, generator_id, title, asset_path, "
            "asset_format, meta_json, n_comparisons, is_gold, created, source) "
            "VALUES (9, 1, 5, 'o', 'a.glb', 'glb', '{}', 0, 0, '2026-01-01', ?)",
            (source,),
        )
        c.commit()
    engine = create_engine(f"sqlite:///{path}")
    monkeypatch.setattr(backfill_paradigms, "SessionLocal", sessionmaker(bind=engine))
    return backfill_paradigms, path


def test_backfill_paradigms_dry_run_names_the_unmapped_generator(monkeypatch, tmp_path, capsys):
    backfill_paradigms, _ = _backfill_db(tmp_path, monkeypatch, slug="mystery-gen", source="weird")
    assert backfill_paradigms.main([]) == 0
    assert capsys.readouterr().out == (
        "\nUNMAPPED (1): ['mystery-gen']\nAdd rules for these before --commit.\n"
    )


def test_backfill_paradigms_commit_writes_a_classified_generator(monkeypatch, tmp_path, capsys):
    import sqlite3

    backfill_paradigms, path = _backfill_db(
        tmp_path, monkeypatch, slug="fal:hyper3d", source="api:fal:hyper3d"
    )
    assert backfill_paradigms.main(["--commit"]) == 0
    assert capsys.readouterr().out == (
        f"  {'fal:hyper3d':40s} -> image_recon\n\n1 generators classified; unmapped: 0\n"
    )
    with sqlite3.connect(path) as c:
        assert c.execute("SELECT paradigm FROM generator WHERE id = 5").fetchone() == (
            "image_recon",
        )


def test_backfill_paradigms_commit_refuses_unmapped_with_exit_1(monkeypatch, tmp_path, capsys):
    backfill_paradigms, _ = _backfill_db(tmp_path, monkeypatch, slug="mystery-gen", source="weird")
    assert backfill_paradigms.main(["--commit"]) == 1
    assert capsys.readouterr().out == (
        "\nUNMAPPED (1): ['mystery-gen']\nAdd rules for these before --commit.\n"
    )


def test_backfill_paradigms_commit_with_any_unmapped_writes_nothing(monkeypatch, tmp_path, capsys):
    """Was a bug: --commit raised ValueError here instead of the clean refusal. The refusal is
    all-or-nothing: a classifiable generator beside an unmapped one is not written either."""
    import sqlite3

    backfill_paradigms, path = _backfill_db(
        tmp_path, monkeypatch, slug="mystery-gen", source="weird"
    )
    with sqlite3.connect(path) as c:
        c.execute(
            "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
            "VALUES (6, 'fal:hyper3d', 'H', '', 'model', 0, '')"
        )
        c.execute(
            "INSERT INTO model_output (id, task_id, generator_id, title, asset_path, "
            "asset_format, meta_json, n_comparisons, is_gold, created, source) "
            "VALUES (10, 1, 6, 'o', 'b.glb', 'glb', '{}', 0, 0, '2026-01-01', 'api:fal:hyper3d')"
        )
        c.commit()
    assert backfill_paradigms.main(["--commit"]) == 1
    out = capsys.readouterr().out
    assert f"  {'fal:hyper3d':40s} -> image_recon\n" in out  # positive control: it was classified
    assert out.endswith("\nUNMAPPED (1): ['mystery-gen']\nAdd rules for these before --commit.\n")
    with sqlite3.connect(path) as c:
        assert c.execute(
            "SELECT id, paradigm FROM generator WHERE id IN (5, 6) ORDER BY id"
        ).fetchall() == [
            (5, ""),
            (6, ""),
        ]


def _verify_inputs_setup(monkeypatch):
    from scripts import verify_input_subjects

    monkeypatch.setattr(
        verify_input_subjects.config, "DATABASE_URL", "sqlite:////srv/study/arena-study.db"
    )
    # Stop right after the guard: the classifier is not installed in this run.
    monkeypatch.setattr(verify_input_subjects.species_id, "available", lambda: False)
    return verify_input_subjects


def test_verify_input_subjects_apply_on_a_real_db_is_refused(monkeypatch, capsys):
    verify_input_subjects = _verify_inputs_setup(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["verify_input_subjects.py", "--apply"])
    assert verify_input_subjects.main() == 2
    cap = capsys.readouterr()
    assert cap.out == ""
    assert cap.err == (
        "REFUSING --apply on non-test DB: sqlite:////srv/study/arena-study.db\n"
        "re-run with --i-mean-it to backfill the real study DB\n"
    )


def test_verify_input_subjects_i_mean_it_passes_the_guard(monkeypatch, capsys):
    """Was a bug (this audit, #461): argparse rejected the --i-mean-it the refusal asks for."""
    verify_input_subjects = _verify_inputs_setup(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["verify_input_subjects.py", "--apply", "--i-mean-it"])
    assert verify_input_subjects.main() == 1  # past the guard, stopped by the missing classifier
    assert capsys.readouterr().err == (
        "REFUSING --apply on non-test DB: sqlite:////srv/study/arena-study.db\n"
        "ERROR: open_clip not installed — cannot classify.\n"
    )


def _validate_completeness_setup(monkeypatch, tmp_path, *, binary_kappa):
    from scripts import validate_completeness

    results = tmp_path / "results" / "validation.md"
    monkeypatch.setattr(validate_completeness, "RESULTS", str(results))
    monkeypatch.setattr(validate_completeness, "init_db", lambda: None)
    monkeypatch.setattr(validate_completeness, "_load_calibration_rows", lambda: [])

    class _Q:
        def all(self):
            return []

    class _Session:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def query(self, _model):
            return _Q()

    monkeypatch.setattr(validate_completeness, "SessionLocal", _Session)
    metrics = {
        "n": 0,
        "binary_kappa": binary_kappa,
        "fourway_kappa": None,
        "isolated_recall": None,
        "dropped": 0,
    }
    monkeypatch.setattr(validate_completeness, "agreement", lambda pred, gt: dict(metrics))
    monkeypatch.setattr(sys, "argv", ["validate_completeness.py", "--apply"])
    return validate_completeness, results


def test_validate_completeness_writes_a_passing_report(monkeypatch, tmp_path):
    validate_completeness, results = _validate_completeness_setup(
        monkeypatch, tmp_path, binary_kappa=0.75
    )
    assert validate_completeness.main() == 0
    text = results.read_text()
    assert "binary complete/incomplete kappa = 0.75  →  PASS (>= 0.6)" in text
    assert "- Binary agreement kappa=0.750 — MODERATE, clearing the preregistered 0.6 gate" in text


def test_validate_completeness_with_no_eval_set_reports_and_exits_2(monkeypatch, tmp_path):
    from app.completeness_validation import agreement

    assert agreement({}, {})["binary_kappa"] is None  # what the real metric gives here
    validate_completeness, results = _validate_completeness_setup(
        monkeypatch, tmp_path, binary_kappa=None
    )
    assert validate_completeness.main() == 2
    assert "binary complete/incomplete kappa = None" in results.read_text()


# --- arguments accepted and then ignored or misapplied ------------------------------------


def _demeter_setup(monkeypatch, tmp_path):
    import subprocess
    import tempfile
    from types import SimpleNamespace

    import app.database
    from scripts import generate_demeter

    env_py = tmp_path / "python"
    env_py.write_text("")
    demeter = tmp_path / "Demeter"
    demeter.mkdir()
    (demeter / "decode.py").write_text("")
    # The script's scratch dir for the OBJs (mkdtemp or TemporaryDirectory) lands under tmp_path.
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    runs: list[list[str]] = []

    def _run(cmd, check, timeout):
        runs.append(cmd)
        generate_demeter.Path(cmd[-1]).write_text("o\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", _run)
    ingested: list[dict] = []

    def _ingest(db, objs, **kw):
        ingested.append({"objs": [generate_demeter.Path(o).name for o in objs], **kw})
        return {"ingested": len(objs)}

    monkeypatch.setattr(generate_demeter, "ingest_demeter", _ingest)
    monkeypatch.setattr(app.database, "SessionLocal", lambda: SimpleNamespace(close=lambda: None))
    base = [
        "generate_demeter.py",
        "--demeter-dir",
        str(demeter),
        "--env-python",
        str(env_py),
        "--samples",
        "s1",
        "--no-score",
    ]
    return generate_demeter, base, runs, ingested


def test_generate_demeter_files_rose_under_the_rose_task(monkeypatch, tmp_path, capsys):
    generate_demeter, base, runs, ingested = _demeter_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", [*base, "--species", "rose"])
    assert generate_demeter.main() == 0
    assert [r[3:5] for r in runs] == [["rose", "s1"]]
    assert len(ingested) == 1
    assert ingested[0]["objs"] == ["demeter_rose_s1.obj"]
    assert ingested[0]["variant"] == "rose"
    assert ingested[0]["task_title"] == generate_demeter.ROSE_TITLE
    assert ingested[0]["score_fn"] is None
    assert capsys.readouterr().out == "{'ingested': 1}\n"


def test_generate_demeter_refuses_an_unknown_species(monkeypatch, tmp_path, capsys):
    """Was a bug (this audit, #461): an unknown --species was filed under the maize task."""
    generate_demeter, base, runs, ingested = _demeter_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", [*base, "--species", "tomato"])
    assert generate_demeter.main() == 1
    assert ingested == []
    assert runs == []
    assert capsys.readouterr().out == (
        "no subject task for Demeter species 'tomato'; supported: maize, rose, soybean\n"
    )


def test_generate_api_text_help_exits_0_and_names_its_flags(monkeypatch, capsys):
    from scripts import generate_api_text

    monkeypatch.setattr(sys, "argv", ["generate_api_text.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        generate_api_text.main()
    assert exc.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "--crop CROP" in out
    assert "--no-score skip recon scoring (AgriGen scorer down)" in out


def test_generate_api_text_help_states_no_stale_default_taxon_count(monkeypatch, capsys):
    """Was a bug (this audit, #461): the help said the paid default ran 'all 6 taxa' while TAXA
    held 17. Master now says 'every taxon', which cannot drift from the list."""
    from scripts import generate_api_text

    monkeypatch.setattr(sys, "argv", ["generate_api_text.py", "--help"])
    with pytest.raises(SystemExit):
        generate_api_text.main()
    out = " ".join(capsys.readouterr().out.split())
    assert len(generate_api_text.TAXA) == 17
    assert (
        "--crop CROP case-insensitive substring of a taxon title (e.g. 'Zea'); "
        "default = every taxon --no-score"
    ) in out


def test_add_reference_photo_writes_under_the_asset_dir(monkeypatch, tmp_path, capsys):
    from scripts import add_reference_photo

    from app import config

    assets = tmp_path / "assets"
    monkeypatch.setattr(config, "ASSET_DIR", assets)
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"\xff\xd8\xff\xe0jpeg")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "add_reference_photo.py",
            "--taxon",
            "auditprobe",
            "--image",
            str(photo),
            "--author",
            "A. Author",
            "--license",
            "CC0",
            "--source-url",
            "https://example.org/p/1",
            "--download-url",
            "https://example.org/p/1.jpg",
            "--subject",
            "probe plant",
            "--title",
            "Probe",
        ],
    )
    assert add_reference_photo.main() == 0
    written = assets / "reference" / "auditprobe_ref_clean.jpg"
    assert written.read_bytes() == b"\xff\xd8\xff\xe0jpeg"
    assert capsys.readouterr().out == (
        f"wrote {written} + sidecar. Next: point CROPS['auditprobe'] at "
        "auditprobe_ref_clean.jpg, then `python scripts/generate_api_recon.py --crop "
        "auditprobe --force` + score completeness.\n"
    )


@pytest.mark.xfail(
    strict=True,
    reason="generate_api_recon.py reads the reference photo from <repo>/data/assets, not "
    "config.ASSET_DIR, so with BIO3D_DATA_DIR set it reports the photo missing",
)
def test_generate_api_recon_reads_the_reference_from_the_asset_dir(monkeypatch, tmp_path, capsys):
    import app.image3d
    from app import config
    from scripts import generate_api_recon

    assets = tmp_path / "assets"
    (assets / "reference").mkdir(parents=True)
    (assets / "reference" / "auditprobe_ref_clean.jpg").write_bytes(b"\xff\xd8jpeg")
    monkeypatch.setattr(config, "ASSET_DIR", assets)
    monkeypatch.setitem(
        generate_api_recon.CROPS,
        "auditprobe",
        {
            "task_title": "Probe — single-image → 3D reconstruction",
            "image": "data/assets/reference/auditprobe_ref_clean.jpg",
            "subject": "probe plant",
        },
    )
    monkeypatch.setattr(app.image3d, "PROVIDERS", {})
    monkeypatch.setattr(sys, "argv", ["generate_api_recon.py", "--crop", "auditprobe"])
    assert generate_api_recon.main() == 0
    assert capsys.readouterr().out == (
        "no provider API key in env (e.g. TRIPO_API_KEY) — nothing to generate\n"
    )


def _qa_gallery_setup(monkeypatch, tmp_path, *, with_input_sidecar):
    from scripts import qa_reference_gallery

    ref = tmp_path / "reference"
    gallery = ref / "gallery"
    gallery.mkdir(parents=True)
    if with_input_sidecar:
        (ref / "rosa_ref.json").write_text(
            json.dumps({"download_url": "https://www.inaturalist.org/photos/12345"})
        )
    monkeypatch.setattr(qa_reference_gallery, "REFERENCE_ROOT", ref)
    monkeypatch.setattr(qa_reference_gallery, "GALLERY_ROOT", gallery)
    monkeypatch.setattr(
        sys, "argv", ["qa_reference_gallery.py", "--slug", "rosa", "--independence-only"]
    )
    return qa_reference_gallery


def test_qa_reference_gallery_independence_only_reports_on_stdout(monkeypatch, tmp_path, capsys):
    qa_reference_gallery = _qa_gallery_setup(monkeypatch, tmp_path, with_input_sidecar=True)
    assert qa_reference_gallery.main() == 0
    cap = capsys.readouterr()
    assert cap.out == (
        "1 recon input photos on record — reference independence enforced\n"
        "  rosa: SKIP (no manifest)\n"
    )
    assert cap.err == ""


@pytest.mark.xfail(
    strict=True,
    reason="qa_reference_gallery.py prints its REFUSING error (exit 2) on stdout, not stderr",
)
def test_qa_reference_gallery_refusal_goes_to_stderr(monkeypatch, tmp_path, capsys):
    qa_reference_gallery = _qa_gallery_setup(monkeypatch, tmp_path, with_input_sidecar=False)
    assert qa_reference_gallery.main() == 2
    cap = capsys.readouterr()
    assert cap.out == ""
    assert cap.err.startswith("REFUSING: no recon input photos found under ")


def _label_server_setup(monkeypatch, tmp_path):
    import types

    from tests.test_label_server import _sample

    sample = _sample(tmp_path)
    store = tmp_path / "filled.csv"
    served: list[dict] = []
    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.run = lambda app, **kw: served.append(kw)
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    from scripts import label_server

    monkeypatch.setattr(label_server, "build_app", lambda rows, store, path: "app")
    return label_server, sample, store, served


def test_label_server_imports_an_existing_seed_then_serves(monkeypatch, tmp_path, capsys):
    from tests.test_label_server import _write_csv

    label_server, sample, store, served = _label_server_setup(monkeypatch, tmp_path)
    seed = tmp_path / "seed.csv"
    _write_csv(
        seed,
        [{"output_id": "1", "trait_key": "a", "human_verdict": "absent"}],
        ["output_id", "trait_key", "human_verdict"],
    )
    label_server.main(["--sample", str(sample), "--store", str(store), "--seed", str(seed)])
    assert capsys.readouterr().out == (
        f"seeded 1 prior verdicts from {seed}\n"
        "loaded 3 rows; 1 already labeled\n"
        f"open http://127.0.0.1:8765  (store → {store})\n"
    )
    assert served == [{"host": "127.0.0.1", "port": 8765, "log_level": "warning"}]


@pytest.mark.xfail(
    strict=True,
    reason="label_server.py --seed <missing file> is skipped silently and the server starts "
    "without the prior verdicts",
)
def test_label_server_missing_seed_is_an_error(monkeypatch, tmp_path, capsys):
    label_server, sample, store, served = _label_server_setup(monkeypatch, tmp_path)
    typo = tmp_path / "calibration_lables.csv"
    try:
        label_server.main(["--sample", str(sample), "--store", str(store), "--seed", str(typo)])
    except SystemExit as exc:
        assert exc.code not in (0, None)
    assert served == []
    assert str(typo) in capsys.readouterr().err


def _ingest_bakeoff_setup(monkeypatch):
    from types import SimpleNamespace

    import app.database
    import app.ingest
    import app.seed
    from scripts import ingest_bakeoff

    class _Session:
        def query(self, _model):
            return SimpleNamespace(
                all=lambda: [SimpleNamespace(species_slug="zea_mays", task_id=7)]
            )

        def commit(self):
            pass

        def close(self):
            pass

    registered: list[dict] = []

    def _register(db, **kw):
        registered.append(kw)
        return SimpleNamespace(id=42), True

    monkeypatch.setattr(app.database, "init_db", lambda: None)
    monkeypatch.setattr(app.database, "SessionLocal", _Session)
    monkeypatch.setattr(app.seed, "seed_recon_benchmark", lambda db: None)
    monkeypatch.setattr(app.ingest, "register_output", _register)
    return ingest_bakeoff, registered


def test_ingest_bakeoff_ingests_a_named_glb(monkeypatch, tmp_path, capsys):
    ingest_bakeoff, registered = _ingest_bakeoff_setup(monkeypatch)
    bake = tmp_path / "bakeoff-1"
    bake.mkdir()
    (bake / "zea_mays__trellis.glb").write_bytes(b"glTF1234")
    monkeypatch.setattr(
        sys, "argv", ["ingest_bakeoff.py", "--bakeoff-dir", str(bake), "--no-rescore"]
    )
    assert ingest_bakeoff.main() == 0
    assert registered == [
        {
            "task_id": 7,
            "generator_slug": "trellis",
            "data": b"glTF1234",
            "ext": "glb",
            "title": "zea_mays — trellis",
            "meta": {"bakeoff": "bakeoff-1", "method": "trellis"},
        }
    ]
    assert capsys.readouterr().out == (
        "  ingested zea_mays__trellis -> output #42 (8 bytes, created=True)\ningested 1 GLB(s)\n"
    )


def test_ingest_bakeoff_missing_dir_fails(monkeypatch, tmp_path, capsys):
    """Was a bug (this audit, #461): a missing dir printed 'ingested 0 GLB(s)' and exited 0."""
    ingest_bakeoff, registered = _ingest_bakeoff_setup(monkeypatch)
    typo = tmp_path / "bakeof-1"
    monkeypatch.setattr(
        sys, "argv", ["ingest_bakeoff.py", "--bakeoff-dir", str(typo), "--no-rescore"]
    )
    with pytest.raises(SystemExit) as exc:
        ingest_bakeoff.main()
    assert exc.value.code == 2
    assert registered == []
    cap = capsys.readouterr()
    assert cap.out == ""
    assert cap.err.endswith(
        f"ingest_bakeoff.py: error: --bakeoff-dir '{typo}' is not a directory\n"
    )


# --- the spotlight self-check against the real index page ---------------------------------


@pytest.fixture
def _internal_pages(monkeypatch):
    from app import config

    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)


def _spotlight_index_html() -> str:
    from starlette.testclient import TestClient

    from app.main import app

    r = TestClient(app).get("/spotlight")
    assert r.status_code == 200
    return r.text


def test_spotlight_index_renders_its_header(_internal_pages):
    html = _spotlight_index_html()
    assert "<h1>Subject spotlight " in html


def test_shoot_spotlight_passes_against_the_real_index_page(monkeypatch, capsys, _internal_pages):
    """Was a bug (this audit, #461): the script looked for 'Subject Spotlight' while the page
    renders 'Subject spotlight', so the check could never pass."""
    import os
    import subprocess
    import urllib.error

    # Importing the script repoints BIO3D_DATA_DIR at a fresh temp dir; register the current
    # values so monkeypatch puts them back when the test ends.
    for var in ("BIO3D_DATA_DIR", "BIO3D_ADMIN_TOKEN", "BIO3D_GOLD_RATE"):
        monkeypatch.setenv(var, os.environ[var])
    from scripts import shoot_spotlight

    slug = shoot_spotlight.spotlight.SPOTLIGHTS[0]["slug"]
    index = _spotlight_index_html()
    assert f'href="/spotlight/{slug}"' in index

    def _fetch(url):
        if url.endswith("/spotlight"):
            return index
        if url.endswith(f"/spotlight/{slug}"):
            return '<div class="spotlight-card">shoot-gen-a</div><div class="spotlight-card">shoot-gen-b</div>'
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)

    class _Proc:
        def terminate(self):
            pass

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(shoot_spotlight, "_seed_test_subject", lambda: slug)
    monkeypatch.setattr(shoot_spotlight, "_free_port", lambda: 9)
    monkeypatch.setattr(shoot_spotlight, "_wait_ready", lambda url, **kw: None)
    monkeypatch.setattr(shoot_spotlight, "_fetch", _fetch)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _Proc())
    monkeypatch.setattr(sys, "argv", ["shoot_spotlight.py"])
    shoot_spotlight.main()
    assert capsys.readouterr().out == (
        "[OK] GET /spotlight → 200, contains spotlight header\n"
        f"[OK] GET /spotlight/{slug} → 200, 2 .spotlight-card elements\n"
        "[OK] GET /spotlight/does-not-exist-xyz → 404\n"
        "\nAll real-execution checks passed.\n"
    )
