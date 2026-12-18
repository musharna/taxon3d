"""Regression, branch and property tests for scripts/generate_api_text.py.

No network, no paid API: every provider fn is a local fake, and `main()` runs with
TEXT_PROVIDERS, os.environ and argv replaced.
"""

from __future__ import annotations

import sys
import uuid
from types import SimpleNamespace as NS

import pytest
import trimesh
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app import ingest
from app.database import SessionLocal, init_db
from app.models import Category, Generator, ModelOutput, Task
from scripts import generate_api_text as gat
from scripts.generate_api_text import TAXA, _provenance, generate_api_text


def setup_module(_m):
    init_db()


def _uid() -> str:
    return uuid.uuid4().hex[:8]


def _make_task(db, title: str) -> Task:
    cat = db.query(Category).filter_by(slug="plants").first()
    if cat is None:
        cat = Category(slug="plants", name="Plants")
        db.add(cat)
        db.flush()
    task = Task(category_id=cat.id, title=title, prompt="p")
    db.add(task)
    db.commit()
    return task


_BOX = trimesh.creation.box().export(file_type="glb")


def _ok(prompt, *, api_key):
    return _BOX


# --- regression: a text→3D generator must be tagged text_native, not image_recon ---------------


@pytest.mark.parametrize(
    "base", ["fal:hunyuan3d-v3-text", "fal:tripo-p1-text", "fal:meshy-v6-text"]
)
def test_text_generator_is_tagged_text_native_not_image_recon(base):
    """The real TEXT_PROVIDERS slugs carry image-recon keywords (hunyuan, tripo, meshy). The
    output source `api:text:` must win (paradigms.classify_paradigm), so it has to reach
    register_output; assigned afterwards, the generator is born `image_recon` and lands on the
    wrong board, and neither upsert_generator nor promote heals a non-blank paradigm."""
    db = SessionLocal()
    try:
        title = f"paradigm {_uid()}"
        _make_task(db, title)
        slug = f"{base}-{_uid()}"
        report = generate_api_text(
            db, "x", providers={slug: (_ok, "FAL_KEY", "T")}, env={"FAL_KEY": "k"}, task_title=title
        )
        assert report["generated"] == 1
        gen = db.execute(select(Generator).where(Generator.slug == slug)).scalars().one()
        assert gen.paradigm == "text_native"
        out = (
            db.execute(select(ModelOutput).where(ModelOutput.generator_id == gen.id))
            .scalars()
            .one()
        )
        assert out.source == f"api:text:{slug}"  # positive control: provenance unchanged
    finally:
        db.close()


def test_source_is_passed_to_register_output(monkeypatch):
    """Positive control at the call boundary: the source goes in at registration."""
    seen = {}
    real = ingest.register_output

    def spy(db, **kw):
        seen.update(kw)
        return real(db, **kw)

    monkeypatch.setattr(ingest, "register_output", spy)
    db = SessionLocal()
    try:
        title = f"spy {_uid()}"
        _make_task(db, title)
        slug = f"fal:rodin-text-{_uid()}"
        generate_api_text(
            db, "x", providers={slug: (_ok, "FAL_KEY", "R")}, env={"FAL_KEY": "k"}, task_title=title
        )
        assert seen["source"] == f"api:text:{slug}"
        assert seen["generator_slug"] == slug and seen["data"] == _BOX
    finally:
        db.close()


# --- regression: main() must not let one missing subject abort every other taxon ---------------


def _run_main(monkeypatch, argv, taxa, providers, env=None):
    import app.image3d

    monkeypatch.setattr(app.image3d, "TEXT_PROVIDERS", providers)
    monkeypatch.setattr(gat, "TAXA", taxa)
    monkeypatch.setattr(sys, "argv", ["generate_api_text.py", *argv])
    for k in ("FAL_KEY", "REPLICATE_API_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    return gat.main()


def _outputs_for(title):
    db = SessionLocal()
    try:
        task = db.execute(select(Task).where(Task.title == title)).scalars().one()
        return db.execute(select(ModelOutput).where(ModelOutput.task_id == task.id)).scalars().all()
    finally:
        db.close()


def test_main_missing_subject_does_not_abort_other_taxa(monkeypatch, capsys):
    db = SessionLocal()
    present = f"present {_uid()}"
    try:
        _make_task(db, present)
    finally:
        db.close()
    missing = f"missing {_uid()}"
    slug = f"fal:rodin-text-{_uid()}"
    rc = _run_main(
        monkeypatch,
        ["--no-score"],
        taxa=[(missing, "p1"), (present, "p2")],
        providers={slug: (_ok, "FAL_KEY", "R")},
        env={"FAL_KEY": "k"},
    )
    assert len(_outputs_for(present)) == 1  # the later taxon still ran
    assert rc == 1  # and the run is still reported as failed
    out = capsys.readouterr().out
    assert missing in out


def test_main_all_subjects_present_exits_zero(monkeypatch):
    """Positive control: a clean run over every taxon returns 0."""
    db = SessionLocal()
    titles = [f"ok-a {_uid()}", f"ok-b {_uid()}"]
    try:
        for t in titles:
            _make_task(db, t)
    finally:
        db.close()
    slug = f"fal:rodin-text-{_uid()}"
    rc = _run_main(
        monkeypatch,
        ["--no-score"],
        taxa=[(t, "p") for t in titles],
        providers={slug: (_ok, "FAL_KEY", "R")},
        env={"FAL_KEY": "k"},
    )
    assert rc == 0
    assert all(len(_outputs_for(t)) == 1 for t in titles)


def test_missing_subject_still_raises_runtime_error():
    """The core keeps raising RuntimeError (callers may catch it) for a missing subject."""
    db = SessionLocal()
    try:
        with pytest.raises(RuntimeError, match="subject task not found"):
            generate_api_text(db, "x", providers={}, env={}, task_title=f"nope {_uid()}")
    finally:
        db.close()


# --- main(): branch coverage --------------------------------------------------------------------


def test_main_without_any_key_generates_nothing(monkeypatch, capsys):
    def never(prompt, *, api_key):
        raise AssertionError("must not be called")

    rc = _run_main(monkeypatch, [], taxa=TAXA, providers={"fal:x": (never, "FAL_KEY", "X")})
    assert rc == 0
    assert "nothing to generate" in capsys.readouterr().out


def test_main_crop_without_match_returns_1(monkeypatch, capsys):
    rc = _run_main(
        monkeypatch,
        ["--crop", "no-such-taxon"],
        taxa=TAXA,
        providers={"fal:x": (_ok, "FAL_KEY", "X")},
        env={"FAL_KEY": "k"},
    )
    assert rc == 1
    assert "no taxon title matched" in capsys.readouterr().out


def test_main_crop_runs_only_matching_taxon_and_wires_scorer(monkeypatch):
    from app import recon_service

    scored = []
    monkeypatch.setattr(recon_service, "score_and_store", lambda db, out: scored.append(out.id))
    db = SessionLocal()
    tag = _uid()
    keep, skip = f"Keepme {tag}", f"Other {tag}"
    try:
        _make_task(db, keep)
        _make_task(db, skip)
    finally:
        db.close()
    slug = f"fal:rodin-text-{_uid()}"
    rc = _run_main(
        monkeypatch,
        ["--crop", "KEEPME"],  # case-insensitive substring
        taxa=[(keep, "p"), (skip, "p")],
        providers={slug: (_ok, "FAL_KEY", "R")},
        env={"FAL_KEY": "k"},
    )
    assert rc == 0
    assert len(_outputs_for(keep)) == 1 and _outputs_for(skip) == []
    assert len(scored) == 1  # default (no --no-score) wires recon_service.score_and_store


def test_main_only_passes_providers_whose_key_is_set(monkeypatch):
    called = []

    def fal(prompt, *, api_key):
        called.append("fal")
        return _BOX

    def rep(prompt, *, api_key):
        raise AssertionError("no REPLICATE_API_TOKEN set")

    db = SessionLocal()
    title = f"keyed {_uid()}"
    try:
        _make_task(db, title)
    finally:
        db.close()
    rc = _run_main(
        monkeypatch,
        ["--no-score"],
        taxa=[(title, "p")],
        providers={
            f"fal:a-{_uid()}": (fal, "FAL_KEY", "A"),
            f"replicate:b-{_uid()}": (rep, "REPLICATE_API_TOKEN", "B"),
        },
        env={"FAL_KEY": "k"},
    )
    assert rc == 0 and called == ["fal"]


# --- generate_api_text(): branch coverage ---------------------------------------------------------


def test_scoring_success_and_failure_keep_the_output_hosted(capsys):
    db = SessionLocal()
    try:
        title = f"score {_uid()}"
        _make_task(db, title)
        good, bad = f"fal:good-{_uid()}", f"fal:bad-{_uid()}"
        scored = []

        def score(db_, out):
            if out.source == f"api:text:{bad}":
                raise RuntimeError("scorer down")
            scored.append(out.id)

        report = generate_api_text(
            db,
            "x",
            providers={good: (_ok, "FAL_KEY", "G"), bad: (_ok, "FAL_KEY", "B")},
            env={"FAL_KEY": "k"},
            score_fn=score,
            task_title=title,
        )
        assert report["generated"] == 2 and report["errors"] == 0
        assert len(scored) == 1
        assert "score failed" in capsys.readouterr().out
        assert len(_outputs_for(title)) == 2  # the unscored one stays hosted
    finally:
        db.close()


def test_scoring_failure_with_failing_rollback_is_contained():
    class _DB:
        """Delegates to a real session but makes the post-score rollback fail too."""

        def __init__(self, real):
            self._real = real
            self.scoring = False

        def __getattr__(self, name):
            return getattr(self._real, name)

        def rollback(self):
            if self.scoring:
                raise RuntimeError("rollback failed")
            return self._real.rollback()

    real = SessionLocal()
    try:
        title = f"rb {_uid()}"
        _make_task(real, title)
        db = _DB(real)

        def score(db_, out):
            db.scoring = True
            raise RuntimeError("scorer down")

        report = generate_api_text(
            db,
            "x",
            providers={f"fal:x-{_uid()}": (_ok, "FAL_KEY", "X")},
            env={"FAL_KEY": "k"},
            score_fn=score,
            task_title=title,
        )
        assert report["generated"] == 1 and report["errors"] == 0
    finally:
        real.close()


def test_register_failure_counts_error_and_keeps_batch(capsys):
    db = SessionLocal()
    try:
        title = f"reg {_uid()}"
        _make_task(db, title)

        def garbage(prompt, *, api_key):
            return b"not a glb"

        report = generate_api_text(
            db,
            "x",
            providers={
                f"fal:junk-{_uid()}": (garbage, "FAL_KEY", "J"),
                f"fal:ok-{_uid()}": (_ok, "FAL_KEY", "O"),
            },
            env={"FAL_KEY": "k"},
            task_title=title,
        )
        assert report["errors"] == 1 and report["generated"] == 1
        assert "register failed" in capsys.readouterr().out
    finally:
        db.close()


def test_api_key_is_not_printed_on_provider_failure(capsys):
    db = SessionLocal()
    try:
        title = f"key {_uid()}"
        _make_task(db, title)

        def boom(prompt, *, api_key):
            raise RuntimeError("HTTP 500")

        generate_api_text(
            db,
            "x",
            providers={f"fal:b-{_uid()}": (boom, "FAL_KEY", "B")},
            env={"FAL_KEY": "sekret-key-value"},
            task_title=title,
        )
        out = capsys.readouterr().out
        assert "generation failed: RuntimeError: HTTP 500" in out  # the failure is reported
        assert "sekret-key-value" not in out
    finally:
        db.close()


# --- _provenance and TAXA invariants (table-driven) ----------------------------------------------


@pytest.mark.parametrize(
    "slug,url",
    [
        ("fal:rodin-text", "https://fal.ai"),
        ("replicate:rodin-text", "https://replicate.com"),
        ("meshy:x", ""),
        ("", ""),
        ("FAL:upper", ""),  # prefix match is exact (slugs are lowercase)
    ],
)
def test_provenance_url_by_prefix(slug, url):
    lic, ext = _provenance(slug, "Name")
    assert ext == url
    assert lic == "Name generated-asset terms (see provider)"


def test_taxa_titles_are_unique_and_prompts_nonblank():
    titles = [t for t, _ in TAXA]
    assert len(titles) == len(set(titles))
    assert all(p.strip() for _, p in TAXA)
    assert TAXA[0] == (gat.TOMATO_TITLE, gat.TOMATO_PROMPT)


def test_crop_help_does_not_state_a_stale_taxon_count(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["generate_api_text.py", "--help"])
    with pytest.raises(SystemExit):
        gat.main()
    helptext = " ".join(capsys.readouterr().out.split())
    assert "--crop" in helptext and "default = every taxon" in helptext
    assert "all 6 taxa" not in helptext  # TAXA holds 17; a count here goes stale
    assert len(TAXA) != 6


# --- property: every provider is accounted for exactly once in the report -------------------------

_OUTCOMES = st.sampled_from(["ok", "no_key", "exists", "provider_err", "register_err"])


class _FakeOut(NS):
    pass


@settings(
    max_examples=40,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(outcomes=st.lists(_OUTCOMES, max_size=8), prompt=st.text(max_size=40))
def test_report_accounts_for_every_provider(monkeypatch, outcomes, prompt):
    """generated + skipped_no_key + skipped_exists + errors == len(providers), by_provider
    sums to generated, and each provider fn sees the prompt unchanged — for any mix of
    outcomes, including none and unicode prompts."""
    registered = []

    def fake_register(db, **kw):
        if kw["data"] == b"bad":
            raise ingest.IngestError("bad asset")
        registered.append(kw)
        return _FakeOut(id=len(registered)), True

    monkeypatch.setattr(ingest, "register_output", fake_register)
    db = SessionLocal()
    try:
        title = f"prop {_uid()}"
        task = _make_task(db, title)
        providers, env, seen = {}, {}, []
        for i, oc in enumerate(outcomes):
            slug = f"fal:p{i}-{_uid()}"
            var = f"KEY_{i}"
            if oc != "no_key":
                env[var] = "k"
            if oc == "exists":
                gen = Generator(slug=slug, name=slug, kind="model", is_anonymous=True)
                db.add(gen)
                db.flush()
                db.add(
                    ModelOutput(
                        task_id=task.id,
                        generator_id=gen.id,
                        title="t",
                        asset_path="x.glb",
                        asset_format="glb",
                        meta_json="{}",
                        source=f"api:text:{slug}",
                    )
                )
                db.commit()

            def fn(p, *, api_key, _oc=oc):
                seen.append(p)
                if _oc == "provider_err":
                    raise RuntimeError("boom")
                return b"bad" if _oc == "register_err" else b"glb"

            providers[slug] = (fn, var, f"N{i}")
        report = generate_api_text(db, prompt, providers=providers, env=env, task_title=title)
        total = (
            report["generated"]
            + report["skipped_no_key"]
            + report["skipped_exists"]
            + report["errors"]
        )
        assert total == len(providers)
        assert sum(report["by_provider"].values()) == report["generated"]
        assert report["generated"] == outcomes.count("ok")
        assert report["skipped_no_key"] == outcomes.count("no_key")
        assert report["skipped_exists"] == outcomes.count("exists")
        assert report["errors"] == outcomes.count("provider_err") + outcomes.count("register_err")
        assert all(p == prompt for p in seen)
        assert all(kw["source"] == f"api:text:{kw['generator_slug']}" for kw in registered)
    finally:
        db.close()
