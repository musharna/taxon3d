"""Edge cases and CLI wiring for scripts/generate_api_recon.py.

Every provider is an in-process fake: no network, no paid API, no GPU. Tests that touch the
database use the suite's shared file DB, so every task title and generator slug carries a fresh
uuid (a fixed UNIQUE slug fails the second time a mutation run repeats the test).
"""

from __future__ import annotations

import functools
import json
import runpy
import uuid

import pytest
import trimesh
from sqlalchemy import select

from app.database import SessionLocal, init_db
from app.models import Category, Generator, ModelOutput, Task
from app.paradigms import classify_paradigm
from scripts import generate_api_recon as gar
from scripts.generate_api_recon import (
    CROPS,
    apply_subject_prompts,
    generate_api_recon,
    select_providers,
)

GLB = trimesh.creation.box().export(file_type="glb")


def setup_module(_m):
    init_db()


def _uid() -> str:
    return uuid.uuid4().hex[:10]


def _task(db) -> Task:
    cat = db.query(Category).filter_by(slug="plants").first() or Category(
        slug="plants", name="Plants"
    )
    db.add(cat)
    db.flush()
    task = Task(category_id=cat.id, title=f"edge task {_uid()}", prompt="p")
    db.add(task)
    db.commit()
    return task


def _returns(data: bytes):
    def fn(image_bytes, *, api_key):
        return data

    return fn


@pytest.fixture
def db():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()


# --- regression: the provider's source must reach the paradigm classifier -------------------


def test_real_registry_holds_slugs_only_their_source_can_classify():
    """Why the next test matters: these live image->3D slugs carry no slug keyword, so the
    classifier can place them only from their `api:` source."""
    from app.image3d import PROVIDERS

    for slug in ("fal:sam-3d", "fal:pixal3d"):
        assert slug in PROVIDERS
        assert classify_paradigm(slug, "model", set()) is None
        assert classify_paradigm(slug, "model", {f"api:{slug}"}) == "image_recon"


def test_a_slug_with_no_keyword_is_tagged_image_recon_and_votable(db):
    """`register_output` classifies the generator from the `source` it is handed. Setting
    `out.source` after the call left a keyword-less slug such as fal:sam-3d with no paradigm,
    so its outputs were hosted and never served for voting."""
    task = _task(db)
    slug = f"fal:sam-3d-{_uid()}"
    report = generate_api_recon(
        db,
        b"img",
        providers={slug: (_returns(GLB), "K", "SAM 3D (fal)")},
        env={"K": "k"},
        task_title=task.title,
    )
    assert report == {
        "generated": 1,
        "skipped_no_key": 0,
        "skipped_exists": 0,
        "errors": 0,
        "by_provider": {slug: 1},
    }
    gen = db.execute(select(Generator).where(Generator.slug == slug)).scalars().one()
    assert gen.paradigm == "image_recon"
    out = db.execute(select(ModelOutput).where(ModelOutput.generator_id == gen.id)).scalars().one()
    assert out.source == f"api:{slug}"


def test_a_keyword_slug_is_still_tagged_image_recon(db):
    """Positive control: a slug the keyword rules already place keeps the same paradigm."""
    task = _task(db)
    slug = f"fal:trellis-{_uid()}"
    generate_api_recon(
        db,
        b"img",
        providers={slug: (_returns(GLB), "K", "TRELLIS (fal)")},
        env={"K": "k"},
        task_title=task.title,
    )
    gen = db.execute(select(Generator).where(Generator.slug == slug)).scalars().one()
    assert gen.paradigm == "image_recon"


def test_a_blank_paradigm_generator_from_an_earlier_run_is_healed(db):
    """A generator the old code left blank is healed on its next run, since `register_output`
    now gets a source it can classify."""
    task = _task(db)
    slug = f"fal:pixal3d-{_uid()}"
    db.add(Generator(slug=slug, name="Pixal3D (fal)", kind="model", paradigm=None))
    db.commit()
    generate_api_recon(
        db,
        b"img",
        providers={slug: (_returns(GLB), "K", "Pixal3D (fal)")},
        env={"K": "k"},
        task_title=task.title,
    )
    db.expire_all()
    gen = db.execute(select(Generator).where(Generator.slug == slug)).scalars().one()
    assert gen.paradigm == "image_recon"


# --- regression: a scorer that breaks the session is not also a register failure -------------


def test_a_scorer_whose_flush_fails_is_counted_generated_not_error(db):
    """A scorer whose flush fails leaves the session needing a rollback. The failure message
    read `out.id` off that session, which raised PendingRollbackError into the outer handler,
    so the provider was counted as generated AND as an error: the double count the handler's
    own comment rules out."""
    task = _task(db)
    slug = f"flushfail-{_uid()}"

    def breaking_score(db_, out):
        db_.add(ModelOutput())  # NOT NULL columns unset: IntegrityError at flush
        db_.flush()

    report = generate_api_recon(
        db,
        b"img",
        providers={slug: (_returns(GLB), "K", "FlushFail")},
        env={"K": "k"},
        task_title=task.title,
        score_fn=breaking_score,
    )
    assert report == {
        "generated": 1,
        "skipped_no_key": 0,
        "skipped_exists": 0,
        "errors": 0,
        "by_provider": {slug: 1},
    }
    out = db.execute(select(ModelOutput).where(ModelOutput.source == f"api:{slug}")).scalars().one()
    assert out.asset_path  # the hosted output survived the scorer's rollback


def test_a_scorer_that_works_has_its_write_committed(db):
    """Positive control: a working scorer's write is committed and counted once."""
    task = _task(db)
    slug = f"scoreok-{_uid()}"
    seen = []

    def score(db_, out):
        seen.append(out.id)
        out.title = "scored"

    report = generate_api_recon(
        db,
        b"img",
        providers={slug: (_returns(GLB), "K", "ScoreOk")},
        env={"K": "k"},
        task_title=task.title,
        score_fn=score,
    )
    assert (report["generated"], report["errors"]) == (1, 0)
    db.expire_all()
    out = db.execute(select(ModelOutput).where(ModelOutput.source == f"api:{slug}")).scalars().one()
    assert seen == [out.id]
    assert out.title == "scored"


def test_a_rollback_that_fails_after_a_scorer_failure_is_not_an_error(db, capsys):
    task = _task(db)
    slug = f"rbfail-{_uid()}"

    def boom_score(db_, out):
        raise RuntimeError("scorer unreachable")

    def boom_rollback():
        raise RuntimeError("rollback failed")

    db.rollback = boom_rollback
    report = generate_api_recon(
        db,
        b"img",
        providers={slug: (_returns(GLB), "K", "RbFail")},
        env={"K": "k"},
        task_title=task.title,
        score_fn=boom_score,
    )
    del db.rollback
    assert (report["generated"], report["errors"]) == (1, 0)
    assert "score failed for" in capsys.readouterr().out


# --- regression: --only that names nothing must stop, not select nothing -------------------


@pytest.mark.parametrize("only", [",", " ", " , ", ",,,", "\t,\n"])
def test_only_that_names_no_slug_is_refused(only):
    """`select_providers` exists so a wrong `--only` stops the run instead of selecting nothing
    and reporting a clean no-op. A comma- or whitespace-only value named nothing and returned {}."""
    providers = {"a": (None, "K", "A"), "b": (None, "K", "B")}
    with pytest.raises(ValueError, match="names no provider"):
        select_providers(providers, only)


def test_only_with_one_real_slug_among_empty_items_still_selects_it():
    """Positive control: empty items beside a real slug are ignored, as before."""
    providers = {"a": (None, "K", "A"), "b": (None, "K", "B")}
    assert select_providers(providers, ",a,, ") == {"a": providers["a"]}


@pytest.mark.parametrize("only", [None, ""])
def test_no_only_passes_every_provider_through_by_identity(only):
    providers = {"a": (None, "K", "A")}
    assert select_providers(providers, only) is providers


# --- regression: the subject prompt merges into, not replaces, a provider's extra_input -----


def test_subject_prompt_keeps_the_providers_own_extra_input():
    """A prompt-requiring provider registered as a partial that already binds `extra_input`
    (as fal:hunyuan3d-v2 binds textured_mesh) lost those keys: the wrapper replaced the dict."""
    seen = {}

    def fal(img, *, api_key, extra_input=None):
        seen["extra_input"] = extra_input

    fn = functools.partial(fal, extra_input={"textured_mesh": True})
    out = apply_subject_prompts({"fal:sam-3d": (fn, "FAL_KEY", "SAM 3D (fal)")}, "dog")
    out["fal:sam-3d"][0](b"img", api_key="k")
    assert seen == {"extra_input": {"textured_mesh": True, "prompt": "dog"}}
    assert fn.keywords == {"extra_input": {"textured_mesh": True}}  # the original is untouched


def test_subject_prompt_on_a_plain_function_is_just_the_prompt():
    """Positive control: a provider with no bound extra_input gets exactly the prompt."""
    seen = {}

    def fal(img, *, api_key, extra_input=None):
        seen["extra_input"] = extra_input

    out = apply_subject_prompts({"fal:sam-3d": (fal, "FAL_KEY", "SAM 3D (fal)")}, "dog")
    out["fal:sam-3d"][0](b"img", api_key="k")
    assert seen == {"extra_input": {"prompt": "dog"}}


# --- batch scoping and the core loop -------------------------------------------------------


def test_unknown_task_raises_before_any_provider_is_called(db):
    calls = []

    def fn(image_bytes, *, api_key):
        calls.append(1)
        return GLB

    title = f"no such task {_uid()}"
    with pytest.raises(RuntimeError, match=f"subject task not found: '{title}'"):
        generate_api_recon(
            db, b"img", providers={"p": (fn, "K", "P")}, env={"K": "k"}, task_title=title
        )
    assert calls == []


def test_one_unreadable_glb_does_not_stop_the_good_one(db, capsys):
    """A provider that returns bytes ingest refuses is an error for that provider only."""
    task = _task(db)
    bad, good = f"badglb-{_uid()}", f"goodglb-{_uid()}"
    report = generate_api_recon(
        db,
        b"img",
        providers={
            bad: (_returns(b"not a glb"), "K", "Bad"),
            good: (_returns(GLB), "K", "Good"),
        },
        env={"K": "k"},
        task_title=task.title,
    )
    assert report == {
        "generated": 1,
        "skipped_no_key": 0,
        "skipped_exists": 0,
        "errors": 1,
        "by_provider": {good: 1},
    }
    assert f"{bad} register failed" in capsys.readouterr().out
    sources = {
        o.source
        for o in db.execute(select(ModelOutput).where(ModelOutput.task_id == task.id)).scalars()
    }
    assert sources == {f"api:{good}"}


def test_provider_receives_the_image_and_its_own_key(db):
    task = _task(db)
    a, b = f"keya-{_uid()}", f"keyb-{_uid()}"
    seen = {}

    def make(slug):
        def fn(image_bytes, *, api_key):
            seen[slug] = (image_bytes, api_key)
            return trimesh.creation.box(extents=[1, 1, len(seen) + 1]).export(file_type="glb")

        return fn

    generate_api_recon(
        db,
        b"\x00photo\xff",
        providers={a: (make(a), "KEY_A", "A"), b: (make(b), "KEY_B", "B")},
        env={"KEY_A": "ka", "KEY_B": "kb"},
        task_title=task.title,
    )
    assert seen == {a: (b"\x00photo\xff", "ka"), b: (b"\x00photo\xff", "kb")}


def test_output_provenance_fields(db):
    task = _task(db)
    slug = f"fal:prov-{_uid()}"
    generate_api_recon(
        db,
        b"img",
        providers={slug: (_returns(GLB), "K", "Prov — ünïcode")},
        env={"K": "k"},
        task_title=task.title,
        input_image_rel="reference/x.jpg",
    )
    out = db.execute(select(ModelOutput).where(ModelOutput.source == f"api:{slug}")).scalars().one()
    meta = json.loads(out.meta_json)
    assert {k: meta[k] for k in ("depiction", "provider", "input_image")} == {
        "depiction": "whole_plant",
        "provider": slug,
        "input_image": "reference/x.jpg",
    }
    assert out.title == "Prov — ünïcode recon"
    assert out.license == "Prov — ünïcode generated-asset terms (see provider)"
    assert out.external_url == "https://fal.ai"
    assert out.attribution == "Generated by Prov — ünïcode from CC reference photo"


def test_skip_existing_is_scoped_to_the_task(db):
    """An output for another task is not a cache hit; one for this task is."""
    held, fresh = _task(db), _task(db)
    slug = f"scoped-{_uid()}"
    calls = []

    def fn(image_bytes, *, api_key):
        calls.append(1)
        return GLB

    providers = {slug: (fn, "K", "Scoped")}
    generate_api_recon(db, b"img", providers=providers, env={"K": "k"}, task_title=held.title)
    r = generate_api_recon(
        db, b"img", providers=providers, env={"K": "k"}, task_title=fresh.title, skip_existing=True
    )
    assert (r["generated"], r["skipped_exists"], len(calls)) == (1, 0, 2)
    r = generate_api_recon(
        db, b"img", providers=providers, env={"K": "k"}, task_title=held.title, skip_existing=True
    )
    assert (r["generated"], r["skipped_exists"], len(calls)) == (0, 1, 2)


def test_no_runnable_provider_returns_before_opening_a_pool(db, monkeypatch):
    task = _task(db)

    def no_pool(*a, **k):
        raise AssertionError("a pool was opened with nothing to run")

    import concurrent.futures

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", no_pool)
    r = generate_api_recon(
        db, b"img", providers={"p": (_returns(GLB), "K", "P")}, env={"K": ""}, task_title=task.title
    )
    assert r == {
        "generated": 0,
        "skipped_no_key": 1,
        "skipped_exists": 0,
        "errors": 0,
        "by_provider": {},
    }


# --- main(): the CLI wiring ----------------------------------------------------------------


class _Recorder:
    def __init__(self, result=None, exc=None):
        self.calls = []
        self.result = result if result is not None else {"generated": 0}
        self.exc = exc

    def __call__(self, db, image_bytes, **kw):
        self.calls.append((db, image_bytes, kw))
        if self.exc:
            raise self.exc
        return self.result


class _Session:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """main() with a temp reference photo, a fake provider registry and a recording core."""
    import app.database
    import app.image3d
    import app.recon_service

    from app import config

    photo = tmp_path / "data" / "assets" / "reference" / "edge_ref.jpg"
    photo.parent.mkdir(parents=True)
    photo.write_bytes(b"\xff\xd8photo")
    # main() reads the photo from the configured asset store, as every real CROPS entry names it
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path / "data" / "assets")
    monkeypatch.setitem(
        CROPS,
        "tomato",
        {
            "task_title": "Edge task",
            "image": "data/assets/reference/edge_ref.jpg",
            "subject": "edge plant",
        },
    )

    def sam(img, *, api_key, extra_input=None):
        return extra_input

    def tripo(img, *, api_key):
        return b""

    providers = {
        "fal:sam-3d": (sam, "EDGE_FAL_KEY", "SAM 3D (fal)"),
        "tripo": (tripo, "EDGE_TRIPO_KEY", "Tripo"),
    }
    monkeypatch.setattr(app.image3d, "PROVIDERS", providers)
    for var in ("EDGE_FAL_KEY", "EDGE_TRIPO_KEY"):
        monkeypatch.delenv(var, raising=False)
    session = _Session()
    monkeypatch.setattr(app.database, "SessionLocal", lambda: session)
    score = object()
    monkeypatch.setattr(app.recon_service, "score_and_store", score)
    core = _Recorder()
    monkeypatch.setattr(gar, "generate_api_recon", core)

    def run(*argv):
        monkeypatch.setattr("sys.argv", ["generate_api_recon.py", *argv])
        return gar.main()

    return {
        "run": run,
        "core": core,
        "session": session,
        "score": score,
        "providers": providers,
        "photo": photo,
    }


def test_main_wires_the_crop_and_providers_into_the_core(cli, monkeypatch, capsys):
    monkeypatch.setenv("EDGE_FAL_KEY", "f")
    monkeypatch.setenv("EDGE_TRIPO_KEY", "t")
    cli["core"].result = {"generated": 2}
    assert cli["run"]() == 0
    [(db, image, kw)] = cli["core"].calls
    assert db is cli["session"]
    assert image == b"\xff\xd8photo"
    assert kw["task_title"] == "Edge task"
    assert kw["input_image_rel"] == "reference/edge_ref.jpg"
    assert kw["skip_existing"] is True
    assert kw["score_fn"] is cli["score"]
    import os

    assert kw["env"] is os.environ
    assert set(kw["providers"]) == {"fal:sam-3d", "tripo"}
    assert kw["providers"]["tripo"] is cli["providers"]["tripo"]
    sam_fn = kw["providers"]["fal:sam-3d"][0]
    assert sam_fn(b"", api_key="f") == {"prompt": "edge plant"}
    assert cli["session"].closed == 1
    assert "{'generated': 2}" in capsys.readouterr().out


def test_main_force_turns_the_cache_off(cli, monkeypatch):
    monkeypatch.setenv("EDGE_TRIPO_KEY", "t")
    assert cli["run"]("--force") == 0
    [(_db, _img, kw)] = cli["core"].calls
    assert kw["skip_existing"] is False
    assert set(kw["providers"]) == {"tripo"}  # the keyless provider never reaches the core


def test_main_only_selects_the_named_provider(cli, monkeypatch):
    monkeypatch.setenv("EDGE_FAL_KEY", "f")
    monkeypatch.setenv("EDGE_TRIPO_KEY", "t")
    assert cli["run"]("--only", "tripo") == 0
    [(_db, _img, kw)] = cli["core"].calls
    assert set(kw["providers"]) == {"tripo"}


def test_main_refuses_an_unknown_only_slug(cli, monkeypatch, capsys):
    monkeypatch.setenv("EDGE_TRIPO_KEY", "t")
    assert cli["run"]("--only", "tripoo") == 1
    assert "tripoo" in capsys.readouterr().out
    assert cli["core"].calls == [] and cli["session"].closed == 0


def test_main_refuses_an_only_that_names_nothing(cli, monkeypatch, capsys):
    monkeypatch.setenv("EDGE_TRIPO_KEY", "t")
    assert cli["run"]("--only", " , ") == 1
    assert "names no provider" in capsys.readouterr().out
    assert cli["core"].calls == []


def test_main_refuses_an_only_slug_without_its_key(cli, monkeypatch, capsys):
    monkeypatch.setenv("EDGE_TRIPO_KEY", "t")
    assert cli["run"]("--only", "fal:sam-3d,tripo") == 1
    assert "['fal:sam-3d']" in capsys.readouterr().out
    assert cli["core"].calls == []


def test_main_with_no_key_generates_nothing_and_opens_no_session(cli, capsys):
    assert cli["run"]() == 0
    assert "nothing to generate" in capsys.readouterr().out
    assert cli["core"].calls == [] and cli["session"].closed == 0


def test_main_stops_when_the_reference_photo_is_missing(cli, monkeypatch, capsys):
    monkeypatch.setenv("EDGE_TRIPO_KEY", "t")
    cli["photo"].unlink()
    assert cli["run"]() == 1
    assert "reference image missing" in capsys.readouterr().out
    assert cli["core"].calls == []


def test_main_closes_the_session_when_the_core_raises(cli, monkeypatch):
    monkeypatch.setenv("EDGE_TRIPO_KEY", "t")
    cli["core"].exc = RuntimeError("subject task not found")
    with pytest.raises(RuntimeError, match="subject task not found"):
        cli["run"]()
    assert cli["session"].closed == 1


def test_main_rejects_an_unknown_crop(cli):
    with pytest.raises(SystemExit) as e:
        cli["run"]("--crop", "no-such-crop")
    assert e.value.code == 2


def test_running_the_file_as_a_script_calls_main(monkeypatch):
    """`python scripts/generate_api_recon.py` reaches main() and exits with its code."""
    monkeypatch.setattr("sys.argv", ["generate_api_recon.py", "--crop", "no-such-crop"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(gar.__file__, run_name="__main__")
    assert e.value.code == 2
