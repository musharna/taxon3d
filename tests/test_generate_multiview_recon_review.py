# tests/test_generate_multiview_recon_review.py
"""Correctness review of scripts/generate_multiview_recon.py.

Every test runs on a private in-memory database and a tmp ASSET_DIR, and every NVS, multi-view
and scoring call is a local stand-in: nothing reaches Replicate, fal or the suite's shared DB.
"""

from __future__ import annotations

import json
import os
import pathlib
import string
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import trimesh
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app import config
from app.database import Base
from app.models import Category, ModelOutput, Task
from scripts import generate_multiview_recon as gmr

TITLE = "Review subject — single-image → 3D reconstruction"
SUBJ = {"ref": "reference/review_ref.jpg", "task_title": TITLE}
TOKENS = {"REPLICATE_API_TOKEN": "r", "FAL_KEY": "f"}


@pytest.fixture
def assets(tmp_path, monkeypatch):
    root = tmp_path / "assets"
    (root / "reference").mkdir(parents=True)
    (root / SUBJ["ref"]).write_bytes(b"\xff\xd8\xff\xd9")
    monkeypatch.setattr(config, "ASSET_DIR", root)
    return root


@contextmanager
def private_db(*, with_task: bool = True) -> Iterator[Session]:
    """A Session on its own in-memory SQLite, optionally holding the subject's Task."""
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    db = Session(engine)
    try:
        if with_task:
            cat = Category(slug="plants", name="P")
            db.add(cat)
            db.flush()
            db.add(Task(category_id=cat.id, title=TITLE, prompt="p"))
            db.commit()
        yield db
    finally:
        db.close()
        engine.dispose()


@pytest.fixture
def db():
    with private_db() as s:
        yield s


def _box() -> bytes:
    return trimesh.creation.box().export(file_type="glb")


class Recorder:
    """Stand-in for generate_api_multiview: records what run_subject hands the recon core."""

    def __init__(self):
        self.calls = []

    def __call__(self, db, views, *, providers, env, score_fn, task_title):
        self.calls.append({"views": list(views), "providers": dict(providers)})
        return {"generated": 0, "skipped_no_key": 0, "errors": 0, "by_provider": {}}


def _nvs_returning(views):
    calls = []

    def nvs(image_bytes, *, api_key):
        calls.append((image_bytes, api_key))
        return list(views)

    nvs.calls = calls
    return nvs


def _nvs_must_not_run(image_bytes, *, api_key):
    raise AssertionError("NVS must not be called")


def _write_cache(d: Path, views) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for i, v in enumerate(views):
        (d / f"view_{i}.png").write_bytes(v)


def _view_names(d: Path) -> list[str]:
    return sorted(p.name for p in d.iterdir())


# --- 1. a stray file in the cache dir ---------------------------------------------------------


def test_stray_non_numeric_view_file_does_not_crash_the_cache_read(
    tmp_path, assets, db, monkeypatch
):
    """`view_final.png` matches the `view_*.png` glob; int("final") raised ValueError, so one stray
    file in the cache dir crashed the subject (and, from main(), every subject after it)."""
    rec = Recorder()
    monkeypatch.setattr(gmr, "generate_api_multiview", rec)
    vdir = tmp_path / "views"
    _write_cache(vdir, [b"c0", b"c1", b"c2"])
    (vdir / "view_final.png").write_bytes(b"junk")
    (vdir / "view_.png").write_bytes(b"junk")
    (vdir / "view_7.png").mkdir()  # a directory with a view's name is not a view
    res = gmr.run_subject(
        db, SUBJ, env={"FAL_KEY": "f"}, nvs_fn=_nvs_must_not_run, mv_providers={}, views_dir=vdir
    )
    assert res["cached"] is True and res["n_views"] == 3
    assert rec.calls[0]["views"] == [b"c0", b"c1", b"c2"]


@pytest.mark.parametrize(
    "alias",
    [
        "view_1_0.png",  # int("1_0") == 10: PEP 515 underscores
        "view_٣.png",  # int("٣") == 3: Arabic-Indic digit
        "view_ 4.png",  # int(" 4") == 4: surrounding whitespace
        "view_+5.png",  # int("+5") == 5
        "view_-1.png",  # int("-1") == -1, sorted ahead of view_0
    ],
)
def test_names_int_accepts_but_the_writer_never_makes_are_not_views(alias, tmp_path):
    """`int()` reads far more than the `view_<i>.png` names the cache writer produces, so a file
    like `view_1_0.png` was fed to the paid recon as view 10."""
    vdir = tmp_path / "views"
    _write_cache(vdir, [b"c0", b"c1"])
    (vdir / alias).write_bytes(b"alias")
    assert gmr._load_cached_views(vdir) == [b"c0", b"c1"]


def test_cached_views_are_read_in_numeric_not_lexicographic_order(tmp_path):
    """Positive control: canonical names, including a zero-padded one, load by index."""
    vdir = tmp_path / "views"
    _write_cache(vdir, [b"v%d" % i for i in range(12)])
    (vdir / "view_012.png").write_bytes(b"v12")
    assert gmr._load_cached_views(vdir) == [b"v%d" % i for i in range(13)]


def test_missing_or_none_views_dir_reads_as_no_cache(tmp_path):
    assert gmr._load_cached_views(None) == []
    assert gmr._load_cached_views(tmp_path / "absent") == []


# --- 2. a regeneration that leaves the old generation behind ----------------------------------


def test_refresh_with_fewer_views_removes_the_stale_ones(tmp_path, assets, db, monkeypatch):
    """A refresh that got 4 views rewrote view_0..3 and left the old view_4/view_5, so the next
    cache hit fed the recon 4 fresh views plus 2 from a different NVS generation."""
    rec = Recorder()
    monkeypatch.setattr(gmr, "generate_api_multiview", rec)
    vdir = tmp_path / "views"
    _write_cache(vdir, [b"old%d" % i for i in range(6)])
    gmr.run_subject(
        db,
        SUBJ,
        env=TOKENS,
        nvs_fn=_nvs_returning([b"new%d" % i for i in range(4)]),
        mv_providers={},
        views_dir=vdir,
        refresh=True,
    )
    assert _view_names(vdir) == [f"view_{i}.png" for i in range(4)]
    res = gmr.run_subject(
        db, SUBJ, env=TOKENS, nvs_fn=_nvs_must_not_run, mv_providers={}, views_dir=vdir
    )
    assert res["cached"] is True and res["n_views"] == 4
    assert rec.calls[-1]["views"] == [b"new%d" % i for i in range(4)]


def test_refresh_with_more_views_replaces_the_whole_cache(tmp_path, assets, db, monkeypatch):
    """Positive control: growing the cache keeps every new view and none of the old ones."""
    monkeypatch.setattr(gmr, "generate_api_multiview", Recorder())
    vdir = tmp_path / "views"
    _write_cache(vdir, [b"old0", b"old1"])
    gmr.run_subject(
        db,
        SUBJ,
        env=TOKENS,
        nvs_fn=_nvs_returning([b"new%d" % i for i in range(5)]),
        mv_providers={},
        views_dir=vdir,
        refresh=True,
    )
    assert gmr._load_cached_views(vdir) == [b"new%d" % i for i in range(5)]


def test_a_failed_cache_write_keeps_the_old_cache_whole(tmp_path, assets, db, monkeypatch):
    """A write that failed on the 4th view left fresh view_0..2 beside stale view_3..5: a cache
    of two generations that the next run accepted. Now the old cache survives untouched, the
    error still surfaces, and no half-written file is left behind."""
    monkeypatch.setattr(gmr, "generate_api_multiview", Recorder())
    vdir = tmp_path / "views"
    old = [b"old%d" % i for i in range(6)]
    _write_cache(vdir, old)
    real_write = pathlib.Path.write_bytes
    n = {"writes": 0}

    def flaky_write(self, data):
        n["writes"] += 1
        if n["writes"] == 4:
            raise OSError(28, "No space left on device")
        return real_write(self, data)

    monkeypatch.setattr(pathlib.Path, "write_bytes", flaky_write)
    with pytest.raises(OSError, match="No space left"):
        gmr.run_subject(
            db,
            SUBJ,
            env=TOKENS,
            nvs_fn=_nvs_returning([b"new%d" % i for i in range(6)]),
            mv_providers={},
            views_dir=vdir,
            refresh=True,
        )
    monkeypatch.setattr(pathlib.Path, "write_bytes", real_write)
    assert gmr._load_cached_views(vdir) == old
    assert _view_names(vdir) == [f"view_{i}.png" for i in range(6)]


def test_a_failed_rename_leaves_no_temp_file_behind(tmp_path, monkeypatch):
    """A failure while renaming the staged views into place still removes every temp file."""
    vdir = tmp_path / "views"
    calls = {"n": 0}
    real_replace = os.replace

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise PermissionError(13, "Permission denied")
        return real_replace(src, dst)

    monkeypatch.setattr(gmr.os, "replace", flaky_replace)
    with pytest.raises(PermissionError):
        gmr._write_cached_views(vdir, [b"n0", b"n1", b"n2"])
    monkeypatch.setattr(gmr.os, "replace", real_replace)
    assert _view_names(vdir) == ["view_0.png"]


def test_cache_write_replaces_a_zero_padded_alias_of_an_index(tmp_path):
    """A hand-placed `view_01.png` is read as index 1, so a rewrite must remove it too."""
    vdir = tmp_path / "views"
    _write_cache(vdir, [b"o0"])
    (vdir / "view_01.png").write_bytes(b"o1")
    (vdir / "notes.txt").write_bytes(b"kept")
    gmr._write_cached_views(vdir, [b"n0", b"n1"])
    assert _view_names(vdir) == ["notes.txt", "view_0.png", "view_1.png"]
    assert gmr._load_cached_views(vdir) == [b"n0", b"n1"]


# --- 3. the paid NVS call made for a subject that cannot be reconstructed ---------------------


def test_missing_subject_task_is_found_before_the_paid_nvs_call(tmp_path, assets):
    """generate_api_multiview raises for a missing task, but only after run_subject had paid
    Replicate for the views. The same RuntimeError is now raised before NVS is called."""
    nvs = _nvs_returning([b"v0", b"v1"])
    with private_db(with_task=False) as db:
        with pytest.raises(RuntimeError, match="subject task not found"):
            gmr.run_subject(
                db, SUBJ, env=TOKENS, nvs_fn=nvs, mv_providers={}, views_dir=tmp_path / "views"
            )
    assert nvs.calls == []


def test_present_subject_task_still_calls_nvs(tmp_path, assets, db, monkeypatch):
    """Positive control for the task check: with the task seeded, NVS runs once with the ref."""
    monkeypatch.setattr(gmr, "generate_api_multiview", Recorder())
    nvs = _nvs_returning([b"v0", b"v1"])
    res = gmr.run_subject(
        db, SUBJ, env=TOKENS, nvs_fn=nvs, mv_providers={}, views_dir=tmp_path / "views"
    )
    assert nvs.calls == [(b"\xff\xd8\xff\xd9", "r")]
    assert res == {"subject": TITLE, "n_views": 2, "cached": False, "recon": res["recon"]}


# --- 4. the recon report ----------------------------------------------------------------------


def test_report_counts_the_providers_skipped_for_a_missing_key(tmp_path, assets, db):
    """run_subject dropped keyless providers before calling generate_api_multiview, so the
    report said skipped_no_key=0 while no reconstruction ran at all."""
    mv = {
        "recon:a": (_nvs_must_not_run, "FAL_KEY", "A"),
        "recon:b": (_nvs_must_not_run, "FAL_KEY", "B"),
    }
    res = gmr.run_subject(
        db,
        SUBJ,
        env={"REPLICATE_API_TOKEN": "r"},
        nvs_fn=_nvs_returning([b"v0", b"v1"]),
        mv_providers=mv,
        views_dir=None,
    )
    assert res["recon"] == {"generated": 0, "skipped_no_key": 2, "errors": 0, "by_provider": {}}


def test_report_with_one_keyed_provider_hosts_it_and_counts_the_other(tmp_path, assets, db):
    """Positive control through the real recon core: the keyed provider is hosted, the
    keyless one counted, and n_views reaches the stored meta."""
    seen = {}

    def mv_fn(views, *, api_key):
        seen["views"], seen["key"] = list(views), api_key
        return _box()

    mv = {
        "recon:rv-keyed": (mv_fn, "FAL_KEY", "Keyed"),
        "recon:rv-keyless": (_nvs_must_not_run, "OTHER_KEY", "Keyless"),
    }
    res = gmr.run_subject(
        db,
        SUBJ,
        env=TOKENS,
        nvs_fn=_nvs_returning([b"v0", b"v1", b"v2"]),
        mv_providers=mv,
        views_dir=None,
    )
    assert seen == {"views": [b"v0", b"v1", b"v2"], "key": "f"}
    assert res["recon"] == {
        "generated": 1,
        "skipped_no_key": 1,
        "errors": 0,
        "by_provider": {"recon:rv-keyed": 1},
    }
    out = db.execute(select(ModelOutput)).scalars().one()
    assert out.source == "recon:rv-keyed"
    assert json.loads(out.meta_json)["n_views"] == 3


# --- the skip results ---------------------------------------------------------------------------


def test_missing_reference_photo_is_skipped_without_any_call(tmp_path, monkeypatch, db):
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    res = gmr.run_subject(
        db, SUBJ, env=TOKENS, nvs_fn=_nvs_must_not_run, mv_providers={}, views_dir=None
    )
    assert res == {"subject": TITLE, "skipped": f"missing ref {tmp_path / SUBJ['ref']}"}


def test_no_replicate_token_and_no_cache_is_skipped(tmp_path, assets, db):
    res = gmr.run_subject(
        db, SUBJ, env={"FAL_KEY": "f"}, nvs_fn=_nvs_must_not_run, mv_providers={}, views_dir=None
    )
    assert res == {"subject": TITLE, "skipped": "no REPLICATE_API_TOKEN"}


def test_one_cached_view_is_not_enough_and_regenerates(tmp_path, assets, db, monkeypatch):
    monkeypatch.setattr(gmr, "generate_api_multiview", Recorder())
    vdir = tmp_path / "views"
    _write_cache(vdir, [b"lonely"])
    nvs = _nvs_returning([b"n0", b"n1"])
    res = gmr.run_subject(db, SUBJ, env=TOKENS, nvs_fn=nvs, mv_providers={}, views_dir=vdir)
    assert len(nvs.calls) == 1 and res["cached"] is False
    assert gmr._load_cached_views(vdir) == [b"n0", b"n1"]


def test_nvs_error_is_reported_by_type_and_leaves_the_cache_alone(tmp_path, assets, db):
    vdir = tmp_path / "views"
    _write_cache(vdir, [b"old0", b"old1"])

    def boom(image_bytes, *, api_key):
        raise TimeoutError("replicate slow")

    res = gmr.run_subject(
        db, SUBJ, env=TOKENS, nvs_fn=boom, mv_providers={}, views_dir=vdir, refresh=True
    )
    assert res == {"subject": TITLE, "skipped": "nvs error: TimeoutError"}
    assert gmr._load_cached_views(vdir) == [b"old0", b"old1"]


@pytest.mark.parametrize("n", [0, 1])
def test_nvs_returning_fewer_than_two_views_is_skipped_and_not_cached(n, tmp_path, assets, db):
    vdir = tmp_path / "views"
    res = gmr.run_subject(
        db,
        SUBJ,
        env=TOKENS,
        nvs_fn=_nvs_returning([b"v"] * n),
        mv_providers={},
        views_dir=vdir,
    )
    assert res == {"subject": TITLE, "skipped": f"nvs returned {n} views"}
    assert not vdir.exists()


def test_views_dir_given_as_str_is_created_and_written(tmp_path, assets, db, monkeypatch):
    monkeypatch.setattr(gmr, "generate_api_multiview", Recorder())
    vdir = tmp_path / "a" / "b" / "views"
    gmr.run_subject(
        db,
        SUBJ,
        env=TOKENS,
        nvs_fn=_nvs_returning([b"n0", b"n1"]),
        mv_providers={},
        views_dir=str(vdir),
    )
    assert gmr._load_cached_views(str(vdir)) == [b"n0", b"n1"]


# --- 5. main(): one subject's failure must not stop the others --------------------------------


class _FakeSession:
    def __init__(self):
        self.rollbacks = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def rollback(self):
        self.rollbacks += 1


def _patch_main(monkeypatch, tmp_path, run):
    from app import database

    session = _FakeSession()
    monkeypatch.setattr(database, "SessionLocal", lambda: session)
    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    monkeypatch.setattr(gmr, "run_subject", run)
    monkeypatch.setattr(gmr, "NVS_PROVIDERS", {"zero123plusplus": ("NVS", "K", "n")})
    monkeypatch.setattr(gmr, "MULTIVIEW_PROVIDERS", {"recon:x": ("MV", "K", "x")})
    return session


def test_main_runs_every_subject_when_one_raises(tmp_path, monkeypatch, capsys):
    """main() ran the subjects in one loop with no per-subject scope, so the pinus subject's
    exception (a missing task, an unwritable cache) ended the run before arabidopsis started."""
    seen = []

    def run(db, subject, **kw):
        seen.append(subject["task_title"])
        if subject is gmr.SUBJECTS["pinus"]:
            raise RuntimeError("subject task not found: 'Pinus'")
        return {"subject": subject["task_title"], "n_views": 6}

    session = _patch_main(monkeypatch, tmp_path, run)
    monkeypatch.setattr(sys, "argv", ["generate_multiview_recon.py"])
    assert gmr.main() == 1
    assert seen == [gmr.SUBJECTS["pinus"]["task_title"], gmr.SUBJECTS["arabidopsis"]["task_title"]]
    out = capsys.readouterr().out.splitlines()
    assert out == [
        str(
            {
                "subject": gmr.SUBJECTS["pinus"]["task_title"],
                "error": "RuntimeError: subject task not found: 'Pinus'",
            }
        ),
        str({"subject": gmr.SUBJECTS["arabidopsis"]["task_title"], "n_views": 6}),
    ]
    assert session.rollbacks == 1


def test_main_passes_each_subject_its_own_cache_dir_and_exits_zero(tmp_path, monkeypatch, capsys):
    """Positive control: a clean run exits 0 and wires each subject to its own views dir."""
    from app import recon_service

    calls = []

    def run(db, subject, **kw):
        calls.append((subject, kw))
        return {"subject": subject["task_title"]}

    _patch_main(monkeypatch, tmp_path, run)
    monkeypatch.setattr(sys, "argv", ["generate_multiview_recon.py", "--subject", "arabidopsis"])
    assert gmr.main() == 0
    assert len(calls) == 1
    subject, kw = calls[0]
    assert subject is gmr.SUBJECTS["arabidopsis"]
    assert kw == {
        "env": os.environ,
        "nvs_fn": "NVS",
        "mv_providers": {"recon:x": ("MV", "K", "x")},
        "views_dir": tmp_path / "reference" / "views" / "arabidopsis",
        "score_fn": recon_service.score_and_store,
        "refresh": False,
    }
    monkeypatch.setattr(sys, "argv", ["generate_multiview_recon.py", "--refresh"])
    calls.clear()
    assert gmr.main() == 0
    assert [c[0] for c in calls] == [gmr.SUBJECTS["pinus"], gmr.SUBJECTS["arabidopsis"]]
    assert all(c[1]["refresh"] is True for c in calls)


def test_main_rejects_an_unknown_subject(tmp_path, monkeypatch):
    _patch_main(monkeypatch, tmp_path, lambda *a, **k: {})
    monkeypatch.setattr(sys, "argv", ["generate_multiview_recon.py", "--subject", "../etc"])
    with pytest.raises(SystemExit) as exc:
        gmr.main()
    assert exc.value.code == 2


def test_subjects_table_is_well_formed():
    for slug, subj in gmr.SUBJECTS.items():
        assert set(subj) == {"ref", "task_title"}
        assert subj["ref"] == f"reference/{slug}_ref.jpg"
        assert subj["task_title"].endswith("— single-image → 3D reconstruction")


# --- property-based invariants ------------------------------------------------------------------

_view_bytes = st.binary(min_size=0, max_size=8)
_SETTINGS = settings(max_examples=60, deadline=None, derandomize=True)


@_SETTINGS
@given(
    indices=st.sets(st.integers(min_value=0, max_value=40), max_size=12),
    junk=st.lists(
        st.text(alphabet=string.ascii_letters + "_-+ .0123456789٣²", max_size=6),
        max_size=6,
    ),
)
def test_property_loader_reads_exactly_the_canonical_names_in_index_order(indices, junk):
    """For any set of view_<i>.png files plus arbitrary other `view_*.png` names, the loader
    never raises and returns exactly the canonical files' bytes in ascending index order."""
    with tempfile.TemporaryDirectory() as d:
        vdir = Path(d)
        for i in indices:
            (vdir / f"view_{i}.png").write_bytes(b"%d" % i)
        for j in junk:
            name = f"view_{j}.png"
            stem = name[len("view_") : -len(".png")]
            if stem.isascii() and stem.isdigit():
                continue  # a canonical name, not junk
            try:
                (vdir / name).write_bytes(b"junk")
            except OSError:
                continue  # a name this filesystem refuses (e.g. containing '/')
        assert gmr._load_cached_views(vdir) == [b"%d" % i for i in sorted(indices)]


@_SETTINGS
@given(generations=st.lists(st.lists(_view_bytes, min_size=2, max_size=9), min_size=1, max_size=4))
def test_property_cache_always_holds_exactly_the_last_generation(generations):
    """After any sequence of NVS generations of any sizes, the cache read back is exactly the
    last generation: no view of an earlier one survives, in any order of growing/shrinking."""
    with tempfile.TemporaryDirectory() as d:
        vdir = Path(d) / "views"
        for views in generations:
            gmr._write_cached_views(vdir, views)
        assert gmr._load_cached_views(vdir) == generations[-1]
        assert sorted(os.listdir(vdir)) == sorted(
            f"view_{i}.png" for i in range(len(generations[-1]))
        )


@_SETTINGS
@example(cached=[b"o0", b"o1", b"o2"], fresh=[b"n0", b"n1"], refresh=True, has_token=True)
@example(cached=[b"o0"], fresh=[b"n0", b"n1", b"n2"], refresh=False, has_token=True)
@example(cached=[b"o0", b"o1"], fresh=[], refresh=False, has_token=False)
@given(
    cached=st.lists(_view_bytes, max_size=5),
    fresh=st.lists(_view_bytes, max_size=5),
    refresh=st.booleans(),
    has_token=st.booleans(),
)
def test_property_run_subject_uses_cache_iff_two_cached_and_not_refresh(
    cached, fresh, refresh, has_token
):
    """The decision table of run_subject: a cache hit needs ≥2 cached views and no --refresh and
    never calls NVS; otherwise NVS runs iff the token is set, and its result is used (and cached)
    iff it has ≥2 views. Whatever is sent to the recon core is what is reported in n_views."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "reference").mkdir()
        (root / SUBJ["ref"]).write_bytes(b"ref")
        vdir = root / "views"
        if cached:
            _write_cache(vdir, cached)
        rec = Recorder()
        nvs = _nvs_returning(fresh)
        env = {"FAL_KEY": "f", **({"REPLICATE_API_TOKEN": "r"} if has_token else {})}
        old_asset, old_core = config.ASSET_DIR, gmr.generate_api_multiview
        config.ASSET_DIR, gmr.generate_api_multiview = root, rec
        try:
            with private_db() as s:
                res = gmr.run_subject(
                    s, SUBJ, env=env, nvs_fn=nvs, mv_providers={}, views_dir=vdir, refresh=refresh
                )
        finally:
            config.ASSET_DIR, gmr.generate_api_multiview = old_asset, old_core
        if len(cached) >= 2 and not refresh:
            assert nvs.calls == [] and res["cached"] is True
            assert rec.calls[0]["views"] == cached
        elif not has_token:
            assert res == {"subject": TITLE, "skipped": "no REPLICATE_API_TOKEN"}
            assert nvs.calls == [] and rec.calls == []
        elif len(fresh) < 2:
            assert res == {"subject": TITLE, "skipped": f"nvs returned {len(fresh)} views"}
            assert len(nvs.calls) == 1 and rec.calls == []
            assert gmr._load_cached_views(vdir) == (cached if cached else [])
        else:
            assert res["cached"] is False and rec.calls[0]["views"] == fresh
            assert gmr._load_cached_views(vdir) == fresh
        if rec.calls:
            assert res["n_views"] == len(rec.calls[0]["views"])
