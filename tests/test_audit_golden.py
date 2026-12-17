"""Golden-output audit: exact rendered reports, tables, files and messages for representative inputs.

Every expected string here was derived by reading the code path that renders it, then confirmed
by running it. Each test pairs the golden output of a VALID input (the positive control: the path
works and the pinned text is what it renders) with the case under audit.

Tests marked ``xfail(strict=True)`` reproduce a real bug: they assert the CORRECT output and fail
on the current code. Strict, so the day a fix lands the xpass turns the suite red and the marker
has to come off — the test then guards the fix.

Nothing here reaches the network, a subprocess, Blender, a GPU or a paid API: each such seam is
replaced in-process. Databases are private in-memory SQLite engines, so counts are exact and no
row leaks into, or in from, the suite's shared engine.
"""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock
from xml.sax.saxutils import escape as xml_escape

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.models import (
    Base,
    Category,
    Completeness,
    Generator,
    ModelOutput,
    Task,
    TraitRubric,
)

# --------------------------------------------------------------------------- helpers


@pytest.fixture
def mem_db():
    """A private, empty, FK-enforcing in-memory database (one connection, so commits persist)."""
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    db = Session(engine, expire_on_commit=False)
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


class _Borrowed:
    """Stands in for a script's ``SessionLocal()``: hands out the test's session and does not close
    it, so the test can read back what the script wrote."""

    def __init__(self, db):
        self.db = db

    def __call__(self):
        return self

    def __enter__(self):
        return self.db

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):  # db.execute / db.commit / db.close when used without `with`
        if name == "close":
            return lambda: None
        return getattr(self.db, name)


def _stdout(fn, *args, **kwargs) -> tuple[object, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(*args, **kwargs)
    return rc, buf.getvalue()


def _gen(db, slug: str, *, paradigm: str = "", kind: str = "model", name: str | None = None):
    g = Generator(slug=slug, name=name or slug, kind=kind, paradigm=paradigm)
    db.add(g)
    db.flush()
    return g


def _task(db, title: str = "T", *, cat_slug: str = "plants"):
    cat = db.query(Category).filter_by(slug=cat_slug).first()
    if cat is None:
        cat = Category(slug=cat_slug, name=cat_slug.title())
        db.add(cat)
        db.flush()
    t = Task(category_id=cat.id, title=title, prompt="p")
    db.add(t)
    db.flush()
    return t


def _out(db, task, gen, path: str, **kw):
    o = ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=path, asset_format="glb", **kw)
    db.add(o)
    db.flush()
    return o


# ======================================================================= licence classification


def test_sourcing_licence_table_golden():
    """`classify_license` / `public_safe` over the label shapes the sourcing scripts actually see."""
    from app.sourcing import classify_license, public_safe

    table = {
        lic: (classify_license(lic), public_safe(lic))
        for lic in [
            "CC0",
            "by",
            "by-sa",
            "by-nc",
            "CC-BY 4.0",
            "CC BY-NC 4.0",
            "CC-BY-NC-ND",
            "Creative Commons Attribution",
            "Creative Commons Attribution-ShareAlike",
            "Public Domain",
            "All Rights Reserved",
            "st",
            "",
            None,
        ]
    }
    assert table == {
        "CC0": ("host", True),
        "by": ("host", True),
        "by-sa": ("host", True),
        "by-nc": ("host", False),
        "CC-BY 4.0": ("host", True),
        "CC BY-NC 4.0": ("host", False),
        "CC-BY-NC-ND": ("host", False),
        "Creative Commons Attribution": ("host", True),
        "Creative Commons Attribution-ShareAlike": ("host", True),
        "Public Domain": ("host", True),
        "All Rights Reserved": ("exclude", False),
        "st": ("exclude", False),
        "": ("exclude", False),
        None: ("exclude", False),
    }


@pytest.mark.xfail(
    strict=True,
    reason="sourcing.public_safe passes long-form NonCommercial/NoDerivatives CC names",
)
def test_sourcing_public_safe_rejects_long_form_nc_nd():
    from app.sourcing import classify_license, public_safe

    # Positive control: the long-form family is recognised as CC, and the short NC form is caught.
    assert (
        classify_license("Creative Commons Attribution-NonCommercial 4.0 International") == "host"
    )
    assert public_safe("CC BY-NC 4.0") is False
    assert public_safe("Creative Commons Attribution 4.0 International") is True
    # The bug: the same bar spelled out in words is waved through as public-safe.
    assert public_safe("Creative Commons Attribution-NonCommercial 4.0 International") is False
    assert public_safe("Creative Commons Attribution-NoDerivatives 4.0 International") is False


def test_normalize_license_golden():
    from app.licensing import REDISTRIBUTABLE_LICENSES, normalize_license

    got = {
        raw: normalize_license(raw)
        for raw in [
            "CC-BY 4.0",
            "by (Sketchfab, author)",
            "odbl 1.0",
            "by_nc",
            "cc0",
            "CC BY-NC 4.0",
            "  ",
            None,
        ]
    }
    assert got == {
        "CC-BY 4.0": "CC-BY-4.0",
        "by (Sketchfab, author)": "CC-BY-4.0",
        "odbl 1.0": "ODbL-1.0",
        "by_nc": "CC-BY-NC-4.0",
        "cc0": "CC0-1.0",
        "CC BY-NC 4.0": "CC-BY-NC-4.0",
        "  ": None,
        None: None,
    }
    assert got["odbl 1.0"] in REDISTRIBUTABLE_LICENSES
    assert got["by_nc"] not in REDISTRIBUTABLE_LICENSES


# ======================================================================= release LICENSE file

_LICENSE_HEAD = (
    "Taxon3D — Benchmark Dataset License\n"
    "\n"
    "Each 3D asset retains its original license and attribution, listed below. Assets\n"
    "authored by Taxon3D's own generation pipeline (source=bio3d-arena, commissioned,\n"
    "agentic:<model>, procedural:<generator>) are released CC-BY-4.0. Redistribution\n"
    "of any asset is bound by its stated license.\n"
    "\n"
    "Per-asset provenance (license | attribution | source):\n"
)


def test_render_license_golden():
    from app import dataset

    rows = [
        {"license": "CC-BY-4.0", "attribution": "Jane", "source": "objaverse"},
        {"license": "CC-BY-4.0", "attribution": "Jane", "source": "objaverse"},
        {"license": None, "attribution": None, "source": "commissioned"},
        {"license": None, "attribution": "", "source": "external"},
    ]
    assert dataset.render_license(dataset.license_rollup(rows)) == _LICENSE_HEAD + (
        "- (bio3d-arena CC-BY-4.0) | - | commissioned\n"
        "- (UNKNOWN — not cleared for redistribution) | - | external\n"
        "- CC-BY-4.0 | Jane | objaverse\n"
    )


@pytest.mark.xfail(
    strict=True,
    reason="dataset.render_license writes attribution raw: a '|' or newline breaks the 3-field line",
)
def test_render_license_one_line_three_fields_per_asset():
    from app import dataset

    ok = dataset.render_license(
        dataset.license_rollup(
            [{"license": "CC-BY-4.0", "attribution": "Model by A", "source": "sketchfab"}]
        )
    )
    assert ok.splitlines()[-1] == "- CC-BY-4.0 | Model by A | sketchfab"  # positive control

    rows = [
        {"license": "CC-BY-4.0", "attribution": "Model by A | B Studio", "source": "sketchfab"},
        {"license": "CC-BY-4.0", "attribution": "Line one\nLine two", "source": "objaverse"},
    ]
    text = dataset.render_license(dataset.license_rollup(rows))
    entries = text[len(_LICENSE_HEAD) :].splitlines()
    # One line per asset, and each line splits into exactly license | attribution | source.
    assert len(entries) == 2
    assert [len(e.split(" | ")) for e in entries] == [3, 3]


# ======================================================================= share cards / og text


def test_og_standing_and_description_golden():
    from app import og

    st = og.model_standing(
        modality="Text→3D",
        rank=2,
        rank_of=5,
        bt_score=1049.6,
        votes=12,
        firm=False,
        firm_label="18 more votes → firm",
    )
    assert (st["headline"], st["sub"], st["chip"]) == (
        "#2 of 5 in Text→3D",
        "provisional · 12 votes · 18 more votes → firm",
        "PROVISIONAL",
    )
    assert og.share_description(
        name="Gen X", modality="Text→3D", standing=st, bt_score=1049.6, votes=12
    ) == (
        "Gen X — #2 of 5 in Text→3D on Taxon3D (provisional — evaluation in progress). "
        "Bradley–Terry 1050 from 12 blind human votes, ranked within its own method "
        "(scores from different methods aren't comparable)."
    )
    none = og.model_standing(
        modality="Text→3D",
        rank=None,
        rank_of=None,
        bt_score=None,
        votes=0,
        firm=False,
        firm_label="",
    )
    assert og.share_description(
        name="Gen X", modality="Text→3D", standing=none, bt_score=None, votes=0
    ) == (
        "Gen X — Text→3D on Taxon3D. Not yet rated: no blind votes yet, so no rank. "
        "Vote in the arena to help place it."
    )


@pytest.mark.xfail(
    strict=True,
    reason="og.model_standing/share_description say 'no blind votes yet' for a model that has votes",
)
def test_og_unranked_model_with_votes_is_not_called_voteless():
    """`service.apply_vote` counts a `bad` vote in `n_comparisons` (the page's vote count) but not
    in `n_games`, so a model can have votes and no rank. The card and meta text then claim zero."""
    from app import og

    zero = og.model_standing(
        modality="Sketch→3D",
        rank=None,
        rank_of=None,
        bt_score=None,
        votes=0,
        firm=False,
        firm_label="",
    )
    assert zero["sub"] == "No blind votes yet in Sketch→3D — evaluation in progress"  # control

    four = og.model_standing(
        modality="Sketch→3D",
        rank=None,
        rank_of=None,
        bt_score=None,
        votes=4,
        firm=False,
        firm_label="",
    )
    desc = og.share_description(
        name="ZZBad", modality="Sketch→3D", standing=four, bt_score=None, votes=4
    )
    assert four["rated"] is False
    assert "no blind votes" not in four["sub"].lower()
    assert "no blind votes" not in desc.lower()


@pytest.mark.xfail(
    strict=True, reason="og.share_description renders '1 blind human votes' for a one-vote model"
)
def test_og_share_description_singular_vote():
    from app import og

    kw = dict(modality="Text→3D", rank=1, rank_of=1, bt_score=1012.0, firm=False, firm_label="x")
    two = og.model_standing(votes=2, **kw)
    assert "from 2 blind human votes," in og.share_description(
        name="G", modality="Text→3D", standing=two, bt_score=1012.0, votes=2
    )
    one = og.model_standing(votes=1, **kw)
    assert one["sub"] == "provisional · 1 vote · x"  # the card's own line is already singular
    assert "from 1 blind human vote," in og.share_description(
        name="G", modality="Text→3D", standing=one, bt_score=1012.0, votes=1
    )


def test_leaderboard_card_facts_golden(monkeypatch):
    from app import main

    rows = [
        {"paradigm": "image_recon", "n_games": 9},
        {"paradigm": "image_recon", "n_games": 3},
        {"paradigm": "text_native", "n_games": 5},
    ]
    monkeypatch.setattr(main, "_leaderboard_rows", lambda *a, **k: rows)
    monkeypatch.setattr(main.matchmaking, "total_votes", lambda db: 17)
    assert main._leaderboard_card_facts(None, "all") == (main.config.SITE_NAME, 3, 2, 17)


@pytest.mark.xfail(
    strict=True,
    reason="main._leaderboard_card_facts counts unrated rows (n_games == 0) as 'models ranked'",
)
def test_leaderboard_card_counts_only_ranked_models(monkeypatch):
    from app import main

    rows = [
        {"paradigm": "image_recon", "n_games": 9},
        {"paradigm": "image_recon", "n_games": 0},
        {"paradigm": "text_native", "n_games": 0},
    ]
    monkeypatch.setattr(main, "_leaderboard_rows", lambda *a, **k: rows)
    monkeypatch.setattr(main.matchmaking, "total_votes", lambda db: 9)
    label, n_models, n_methods, votes = main._leaderboard_card_facts(None, "all")
    assert (label, n_methods, votes) == (main.config.SITE_NAME, 2, 9)  # positive control
    assert n_models == 1  # drawn as "1 models ranked"; only one row has a rank


# ======================================================================= IndexNow submitter


def _indexnow_main(monkeypatch, sitemap: str, argv: list[str]) -> tuple[int, str]:
    from scripts import submit_indexnow as s

    def fake_fetch(url):
        if url.endswith("/sitemap.xml"):
            return sitemap.encode()
        if url.endswith("/indexnow-key.txt"):
            return b"abcd1234key\n"
        raise AssertionError(f"unexpected fetch {url}")

    monkeypatch.setattr(s, "_fetch", fake_fetch)
    monkeypatch.setattr(
        s.urllib.request, "urlopen", mock.Mock(side_effect=AssertionError("network"))
    )
    monkeypatch.setattr(sys, "argv", ["submit_indexnow.py", *argv])
    return _stdout(s.main)


def _sitemap(*locs: str) -> str:
    urls = "".join(f"<url><loc>{xml_escape(u)}</loc></url>" for u in locs)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>'
    )


def test_indexnow_dry_run_golden(monkeypatch):
    locs = [f"https://t.example/p{i}" for i in range(7)]
    rc, out = _indexnow_main(
        monkeypatch, _sitemap(*locs), ["--base-url", "https://t.example/", "--dry-run"]
    )
    assert rc == 0
    payload = {
        "host": "t.example",
        "key": "abcd1234key",
        "keyLocation": "https://t.example/indexnow-key.txt",
        "urlList": locs[:5] + ["..."],
    }
    # The key is checked on each URL origin's own host, so it is reported per origin.
    assert out == (
        "7 URLs from https://t.example/sitemap.xml\n"
        "7 URLs on https://t.example, key served at https://t.example/indexnow-key.txt\n"
        "submitting 7 URLs...\n" + json.dumps(payload, indent=2) + "\n"
    )


@pytest.mark.xfail(
    strict=True,
    reason="submit_indexnow.sitemap_urls submits XML-escaped <loc> text ('&amp;') as the URL",
)
def test_indexnow_sitemap_urls_are_unescaped(monkeypatch):
    from scripts import submit_indexnow as s

    body = _sitemap("https://t.example/", "https://t.example/models/r&d-gen")
    assert "&amp;" in body  # the app's sitemap escapes `&`, as XML requires
    monkeypatch.setattr(s, "_fetch", lambda url: body.encode())
    urls = s.sitemap_urls("https://t.example")
    assert urls[0] == "https://t.example/"  # positive control
    assert urls == ["https://t.example/", "https://t.example/models/r&d-gen"]


@pytest.mark.xfail(
    strict=True, reason="submit_indexnow --dry-run appends '...' even when no URL was elided"
)
def test_indexnow_dry_run_ellipsis_only_when_truncated(monkeypatch):
    seven = [f"https://t.example/p{i}" for i in range(7)]
    _, out = _indexnow_main(
        monkeypatch, _sitemap(*seven), ["--base-url", "https://t.example", "--dry-run"]
    )
    assert '"..."' in out  # positive control: 7 URLs, 5 shown, the rest elided

    two = ["https://t.example/a", "https://t.example/b"]
    _, out = _indexnow_main(
        monkeypatch, _sitemap(*two), ["--base-url", "https://t.example", "--dry-run"]
    )
    payload = json.loads(out.split("submitting 2 URLs...\n", 1)[1])
    assert payload["urlList"] == two


# ======================================================================= Hub / bucket uploaders


def _hf_tree(tmp_path: Path) -> tuple[Path, Path]:
    from scripts import publish_hf_dataset as pub

    tree = tmp_path / "tree"
    tree.mkdir()
    for name in pub.REQUIRED:
        body = json.dumps({"counts": {"meshes": 0}}) if name == "manifest.json" else "{}"
        (tree / name).write_text(body)
    tok = tmp_path / "tok"
    tok.write_text("hf_dummy\n")
    return tree, tok


def _publish(monkeypatch, tree: Path, tok: Path, *, private: bool, dry_run: bool = False) -> str:
    """Run publish_hf_dataset.main against an in-process stand-in for huggingface_hub."""
    from scripts import publish_hf_dataset as pub

    calls = []

    class FakeApi:
        def __init__(self, token):
            calls.append(("init", token))

        def whoami(self):
            return {"name": "u", "auth": {"accessToken": {"role": "write"}}}

        def create_repo(self, **kw):
            calls.append(("create_repo", kw))
            # exist_ok=True: an existing repo is returned as-is, its visibility untouched.
            return "https://huggingface.co/datasets/o/r"

        def upload_folder(self, **kw):
            calls.append(("upload_folder", kw["repo_id"]))

        def repo_info(self, **kw):
            return types.SimpleNamespace(private=private)

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = FakeApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    argv = ["x", "--tree", str(tree), "--repo", "o/r", "--token-file", str(tok)]
    monkeypatch.setattr(sys, "argv", argv + (["--dry-run"] if dry_run else []))
    rc, out = _stdout(pub.main)
    assert rc == 0
    assert calls[0] == ("init", "hf_dummy")
    return out.replace(str(tree), "<tree>")


def test_publish_hf_dry_run_golden(monkeypatch, tmp_path):
    tree, tok = _hf_tree(tmp_path)
    assert _publish(monkeypatch, tree, tok, private=True, dry_run=True) == (
        "tree      : <tree>\n"
        "counts    : {'meshes': 0}\n"
        "accounting: {}\n"
        "user      : u  token role: write\n"
        "\n"
        "dry run — nothing uploaded\n"
    )


@pytest.mark.xfail(
    strict=True,
    reason="publish_hf_dataset prints 'repo : <url> (PRIVATE)' before checking; an existing public repo stays public",
)
def test_publish_hf_repo_line_does_not_claim_private_for_public_repo(monkeypatch, tmp_path):
    tree, tok = _hf_tree(tmp_path)
    tail = "\nuploaded. Review at https://huggingface.co/datasets/o/r\nIt is {}\n"
    priv = _publish(monkeypatch, tree, tok, private=True)
    assert priv.endswith(
        "repo      : https://huggingface.co/datasets/o/r (PRIVATE)\n"
        + tail.format("PRIVATE. Flip it public yourself in Settings once you have looked it over.")
    )  # positive control: a private repo is reported private, twice, consistently
    pub = _publish(monkeypatch, tree, tok, private=False)
    assert pub.endswith(tail.format("PUBLIC: this upload is live to anyone right now."))
    assert "(PRIVATE)" not in pub  # the same output must not also call the public repo private


def _bundle(tmp_path: Path, files: dict[str, bytes]) -> Path:
    b = tmp_path / "bundle"
    (b / "assets").mkdir(parents=True)
    (b / "gt").mkdir()
    for rel, data in files.items():
        p = b / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return b


def test_import_public_upload_counts_golden(tmp_path):
    from app.storage import LocalStorageBackend
    from scripts.import_public import _upload_assets

    b = _bundle(
        tmp_path,
        {"assets/a.glb": b"AAAA", "assets/sub/b.glb": b"NEW-LONGER", "gt/g.glb": b"GT"},
    )
    st = LocalStorageBackend(tmp_path / "remote")
    st.save("a.glb", b"AAAA")  # identical: skipped
    st.save("sub/b.glb", b"OLD")  # different size: replaced
    assert _upload_assets(b, st) == {"uploaded": 2, "already_present": 1, "replaced": 1}
    assert (st.read("sub/b.glb"), st.read("gt/g.glb")) == (b"NEW-LONGER", b"GT")


@pytest.mark.xfail(
    strict=True,
    reason="import_public._upload_assets skips a changed blob whose byte size happens to match",
)
def test_import_public_replaces_same_size_changed_blob(tmp_path):
    from app.storage import LocalStorageBackend
    from scripts.import_public import _upload_assets

    b = _bundle(tmp_path, {"assets/m.glb": b"NEWv2", "assets/n.glb": b"N2-longer"})
    st = LocalStorageBackend(tmp_path / "remote")
    st.save("m.glb", b"OLDv1")
    st.save("n.glb", b"N1")
    counts = _upload_assets(b, st)
    assert st.read("n.glb") == b"N2-longer"  # positive control: a size change is replaced
    assert st.read("m.glb") == b"NEWv2"
    assert counts == {"uploaded": 2, "already_present": 0, "replaced": 2}


def _backup(monkeypatch, tmp_path: Path, *, dry: bool, n_old: int) -> list[str]:
    from scripts import backup_to_r2 as b

    now = datetime.now(UTC)
    objs = [
        {"Key": f"prod-db/arena.old{i}.db", "LastModified": now - timedelta(days=40 + i)}
        for i in range(n_old)
    ]

    class S3:
        def upload_file(self, f, bucket, key, ExtraArgs=None):
            objs.append({"Key": key, "LastModified": now})

        def head_object(self, Bucket, Key):
            return {"ContentLength": 10}

        def list_objects_v2(self, Bucket, Prefix):
            return {"Contents": list(objs)}

        def delete_object(self, Bucket, Key):
            pass

    boto = types.ModuleType("boto3")
    boto.client = lambda *a, **k: S3()
    monkeypatch.setitem(sys.modules, "boto3", boto)
    for k in (
        "BACKUP_S3_ENDPOINT",
        "BACKUP_S3_BUCKET",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
    ):
        monkeypatch.setenv(k, "x")
    db = tmp_path / "arena.new.db"
    db.write_bytes(b"x" * 10)
    monkeypatch.setattr(sys, "argv", ["x", str(db)] + (["--dry-run"] if dry else []))
    rc, out = _stdout(b.main)
    assert rc == 0
    lines = out.splitlines()
    assert lines[0].startswith(f"upload {db} -> s3://x/prod-db/arena.new.db (10 bytes, sha256 ")
    return lines[1:]


def test_backup_to_r2_real_run_golden(monkeypatch, tmp_path):
    assert _backup(monkeypatch, tmp_path, dry=False, n_old=8) == [
        "prune prod-db/arena.old6.db",
        "prune prod-db/arena.old7.db",
        "kept 7 copies",
    ]


@pytest.mark.xfail(
    strict=True,
    reason="backup_to_r2 --dry-run lists the bucket without the new copy, so it under-reports the prune",
)
def test_backup_to_r2_dry_run_reports_what_a_real_run_prunes(monkeypatch, tmp_path):
    # Positive control: under the 7-copy floor neither mode prunes anything.
    assert _backup(monkeypatch, tmp_path, dry=False, n_old=5) == ["kept 6 copies"]
    assert _backup(monkeypatch, tmp_path, dry=True, n_old=5) == ["kept 5 copies"]
    real = _backup(monkeypatch, tmp_path, dry=False, n_old=8)
    dry = _backup(monkeypatch, tmp_path, dry=True, n_old=8)
    assert [ln for ln in dry if ln.startswith("prune")] == [
        ln for ln in real if ln.startswith("prune")
    ]


# ======================================================================= ingest / registration


def _box_glb() -> bytes:
    import trimesh

    return trimesh.creation.box().export(file_type="glb")


@pytest.mark.xfail(
    strict=True,
    reason="benchmarks.register_benchmark_entry keeps a third-party asset's licence/attribution only in "
    "meta_json; the row reads source=bio3d-arena and the LICENSE claims it as ours",
)
def test_benchmark_entry_provenance_reaches_the_license_file(mem_db, tmp_path):
    from app import benchmarks, dataset
    from app.molec_gen import build_molecule_sdf
    from app.public_export import is_own_output

    (tmp_path / "assets").mkdir()
    build_molecule_sdf(1, tmp_path / "assets" / "lig.sdf")
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "task_slug": "bench-lig",
                    "category": "molecules",
                    "title": "Benchmark ligand",
                    "prompt": "p",
                    "generator_slug": "bench-native",
                    "file": "assets/lig.sdf",
                    "format": "sdf",
                    "source": "https://example.org/lig",
                    "license": "CC-BY-4.0",
                    "attribution": "Jane Doe",
                }
            ]
        )
    )
    assert benchmarks.load_benchmarks(mem_db, manifest, tmp_path) == {
        "tasks": 1,
        "outputs": 1,
        "skipped": 0,
    }
    o = mem_db.query(ModelOutput).one()
    meta = json.loads(o.meta_json)
    # Positive control: the provenance was read from the manifest.
    assert (meta["license"], meta["attribution"], meta["source"]) == (
        "CC-BY-4.0",
        "Jane Doe",
        "https://example.org/lig",
    )
    line = dataset.render_license(
        dataset.license_rollup(
            [{"license": o.license, "attribution": o.attribution, "source": o.source}]
        )
    ).splitlines()[-1]
    assert not is_own_output(o.source)
    assert line == "- CC-BY-4.0 | Jane Doe | https://example.org/lig"


def test_validate_asset_molecular_golden():
    from app import ingest

    sdf = b"benzene\n  RDKit\n\n  6  6  0  0  0  0  0  0  0  0999 V2000\nM  END\n$$$$\n"
    assert ingest.validate_asset(sdf, "SDF") == {
        "kind": "molecular",
        "atoms": 6,
        "molecules": 1,
        "subformat": "sdf",
    }
    cif = b"data_x\nloop_\n_atom_site.id\nATOM 1 C\nHETATM 2 O\n"
    assert ingest.validate_asset(cif, "cif") == {"kind": "molecular", "atoms": 2}
    with pytest.raises(ingest.IngestError, match=r"^PDB has no ATOM/HETATM records\.$"):
        ingest.validate_asset(b"HEADER x\nEND\n", "pdb")


@pytest.mark.xfail(
    strict=True,
    reason="ingest.validate_asset accepts an mmCIF whose _atom_site loop holds zero atoms (PDB raises)",
)
def test_validate_asset_rejects_atomless_cif():
    from app import ingest

    assert ingest.validate_asset(b"data_x\nloop_\n_atom_site.id\nATOM 1 C\n", "cif")["atoms"] == 1
    with pytest.raises(ingest.IngestError):
        ingest.validate_asset(b"data_x\nloop_\n_atom_site.id\n_atom_site.type_symbol\n", "cif")


@pytest.mark.xfail(
    strict=True,
    reason="ingest.register_output lets caller meta overwrite the computed sha256/vertices, defeating dedup",
)
def test_register_output_meta_cannot_forge_sha256(mem_db):
    import hashlib

    from app import ingest

    t = _task(mem_db)
    glb = _box_glb()
    o1, c1 = ingest.register_output(mem_db, t.id, "gen-x", glb, meta={"note": "a"})
    o2, c2 = ingest.register_output(mem_db, t.id, "gen-x", glb, meta={"note": "b"})
    assert (c1, c2, o2.id) == (True, False, o1.id)  # positive control: same bytes dedup
    stored = json.loads(o1.meta_json)
    assert (stored["sha256"], stored["vertices"], stored["note"]) == (
        hashlib.sha256(glb).hexdigest(),
        8,
        "a",
    )

    t2 = _task(mem_db, "T2")
    f1, d1 = ingest.register_output(
        mem_db, t2.id, "gen-y", glb, meta={"sha256": "client", "vertices": 1}
    )
    f2, d2 = ingest.register_output(
        mem_db, t2.id, "gen-y", glb, meta={"sha256": "client", "vertices": 1}
    )
    forged = json.loads(f1.meta_json)
    assert (forged["sha256"], forged["vertices"]) == (hashlib.sha256(glb).hexdigest(), 8)
    assert (d1, d2) == (True, False)


@pytest.mark.xfail(
    strict=True,
    reason="generate_api_text sets out.source after register_output, so text->3D slugs get the image_recon "
    "paradigm (or none) instead of text_native",
)
def test_generate_api_text_generators_land_on_the_text_board(mem_db):
    from app import paradigms
    from scripts.generate_api_text import generate_api_text

    _task(mem_db, "TT")
    slugs = ["fal:meshy-v6-text", "fal:hunyuan3d-v3-text", "fal:rodin-text"]
    providers = {s: ((lambda prompt, api_key: _box_glb()), "K", s) for s in slugs}
    report = generate_api_text(
        mem_db, "a tomato plant", providers=providers, env={"K": "k"}, task_title="TT"
    )
    assert (report["generated"], report["errors"]) == (3, 0)
    sources = {o.source for o in mem_db.query(ModelOutput)}
    assert sources == {f"api:text:{s}" for s in slugs}  # positive control: provenance stamped
    # The canonical classifier, given that source, says text_native for every one of them.
    assert {paradigms.classify_paradigm(s, "model", {f"api:text:{s}"}) for s in slugs} == {
        "text_native"
    }
    got = {g.slug: g.paradigm for g in mem_db.query(Generator)}
    assert got == {s: "text_native" for s in slugs}


# ======================================================================= commission harness


def test_extract_script_golden():
    from app.commission import extract_script

    assert extract_script("```python\nimport bpy\n```") == "import bpy"
    assert extract_script("```\nimport bpy\n```") == "import bpy"
    assert (
        extract_script("Here:\n```python\nimport bpy\n```\nand ```python\nx\n```") == "import bpy"
    )
    assert extract_script("```python\nimport bpy\nprint(1)") == "import bpy\nprint(1)"  # unclosed
    assert extract_script("  import bpy  ") == "import bpy"
    assert extract_script("") == ""


@pytest.mark.xfail(
    strict=True,
    reason="commission.extract_script leaves the fence in for ```py / ```Python / ```python3 / CRLF fences",
)
def test_extract_script_strips_common_fence_spellings():
    from app.commission import extract_script

    assert extract_script("```python\nimport bpy\n```") == "import bpy"  # positive control
    got = [
        extract_script(t)
        for t in (
            "```py\nimport bpy\n```",
            "```Python\nimport bpy\n```",
            "```python3\nimport bpy\n```",
            "```python\r\nimport bpy\r\n```",
        )
    ]
    assert got == ["import bpy"] * 4


def _commission_argv(monkeypatch, mem_db, argv: list[str]) -> list[list[str]]:
    """Run commission_arena.main with subprocess.run and run_batch replaced in-process; return
    every argv handed to subprocess.run (the preflight, then one run_bpy)."""
    from app import commission
    from scripts import commission_arena as ca

    t = _task(mem_db, "Zea mays")
    mem_db.add(TraitRubric(taxon="Zea mays", task_id=t.id))
    mem_db.commit()
    seen: list[list[str]] = []

    def fake_run(cmd, **kw):
        seen.append(list(cmd))
        import subprocess

        return subprocess.CompletedProcess(cmd, 0, "Blender 4.2\n", "")

    def fake_batch(db, **kw):
        kw["run_fn"]("import bpy", "/tmp/o.glb")  # nosec B108 - a path string handed to a stub, nothing is written
        return {"ok": 0}

    monkeypatch.setattr(ca, "SessionLocal", _Borrowed(mem_db))
    monkeypatch.setattr(commission.subprocess, "run", fake_run)
    monkeypatch.setattr(commission, "run_batch", fake_batch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    rc, out = _stdout(ca.main, argv)
    assert rc == 0
    assert out.splitlines()[0] == "commission plan: 1 models x 1 tasks; 1 calls needed"
    return seen


def test_commission_arena_sandbox_argv_golden(monkeypatch, mem_db):
    seen = _commission_argv(
        monkeypatch,
        mem_db,
        [
            "--roster",
            "a/x",
            "--sandbox-prefix",
            "heavy-run unshare -rn",
            "--blender-bin",
            "/opt/b 4.2/blender",
        ],
    )
    assert seen[0] == ["heavy-run", "unshare", "-rn", "/opt/b 4.2/blender", "--version"]
    assert seen[1][:5] == ["heavy-run", "unshare", "-rn", "/opt/b 4.2/blender", "--background"]
    assert seen[1][5] == "--python" and seen[1][6].endswith("runner.py")


@pytest.mark.xfail(
    strict=True,
    reason="commission_arena splits --sandbox-prefix on whitespace, so a wrapper path with a space breaks",
)
def test_commission_arena_sandbox_prefix_honours_quoting(monkeypatch, mem_db):
    seen = _commission_argv(
        monkeypatch,
        mem_db,
        ["--roster", "a/x", "--sandbox-prefix", "'/opt/my tools/heavy-run' --mem 4G"],
    )
    assert seen[0][-2:] == ["blender", "--version"]  # positive control: blender is still invoked
    assert seen[0] == ["/opt/my tools/heavy-run", "--mem", "4G", "blender", "--version"]


@pytest.mark.xfail(
    strict=True,
    reason="render_spotlight.render_outputs keeps a stale 'render failed' critic_note on a later successful render",
)
def test_render_spotlight_success_clears_stale_error_note(mem_db, monkeypatch, tmp_path):
    from app import config
    from app.models import Critique
    from scripts.render_spotlight import render_outputs

    monkeypatch.setattr(config, "ASSET_DIR", tmp_path)
    t = _task(mem_db)
    o = _out(mem_db, t, _gen(mem_db, "g1"), "a.glb")
    mem_db.commit()

    def bad(path):
        raise RuntimeError("wedged")

    assert render_outputs(mem_db, [o.id], capture=bad) == {"rendered": 0, "errors": 1}
    c = mem_db.query(Critique).filter_by(output_id=o.id).one()
    assert (c.status, c.critic_note) == ("error", "render failed: wedged")
    assert render_outputs(mem_db, [o.id], capture=lambda p: b"PNG") == {"rendered": 1, "errors": 0}
    c = mem_db.query(Critique).filter_by(output_id=o.id).one()
    assert (c.status, c.render_path) == ("ok", "renders/%d.png" % o.id)  # positive control
    assert (tmp_path / "renders" / f"{o.id}.png").read_bytes() == b"PNG"
    assert c.critic_note in (None, "")  # the public spotlight shows this note next to the render


# ======================================================================= VLM verdict parsing


def test_semantic_verdict_golden():
    from app import semantic

    v = semantic.verdict_from_code("sub_part", "n")
    assert (v.admit, v.reason, v.detail) == (False, "sub_part", {"code": "sub_part", "note": "n"})
    v = semantic.verdict_from_code("ok")
    assert (v.admit, v.reason, v.detail) == (True, "", {"code": "ok", "note": ""})
    v = semantic.verdict_from_code("something-new", "x")
    assert (v.admit, v.reason) == (True, "")


def test_semantic_list_verdict_does_not_crash():
    """A list-valued verdict used to reach verdict_from_code's set lookup and crash with a bare
    TypeError ("unhashable type"). _parse now refuses it as a malformed response, with the same
    ValueError it raises for a response with no record_admissibility block."""
    from app import semantic

    block = types.SimpleNamespace(
        type="tool_use", name="record_admissibility", input={"verdict": "multiple", "note": "two"}
    )
    parsed = semantic._parse(types.SimpleNamespace(content=[block]))
    assert parsed == {"verdict": "multiple", "note": "two"}  # positive control
    assert semantic.verdict_from_code(parsed["verdict"], parsed["note"]).admit is False

    block.input = {"verdict": ["multiple"], "note": "two"}
    with pytest.raises(ValueError) as e:
        semantic._parse(types.SimpleNamespace(content=[block]))
    assert str(e.value) == "record_admissibility: 'verdict' is list, not a string"


# ======================================================================= admin forms


@pytest.mark.xfail(
    strict=True,
    reason="admin POST /admin/category answers 500 on a duplicate slug (IntegrityError unhandled)",
)
def test_admin_duplicate_category_is_a_client_error():
    import uuid

    from fastapi.testclient import TestClient

    from app.main import app

    from app.database import SessionLocal

    c = TestClient(app, raise_server_exceptions=False)
    slug = f"dup-{uuid.uuid4().hex[:8]}"
    data = {"token": "test-token", "slug": slug, "name": "D"}
    try:
        first = c.post("/admin/category", data=data, follow_redirects=False)
        assert first.status_code == 303  # positive control: a new slug is created
        second = c.post("/admin/category", data=data, follow_redirects=False)
        assert 400 <= second.status_code < 500
    finally:  # the route commits to the suite's shared DB; leave nothing behind
        with SessionLocal() as db:
            db.query(Category).filter_by(slug=slug).delete()
            db.commit()


# ======================================================================= study reports


def _voters(db, cohort: str, ballots: list[int]):
    from app.models import VoterSession

    for i, n in enumerate(ballots):
        db.add(VoterSession(session_id=f"{cohort}-{i}", cohort=cohort, n_votes=n))
    db.add(VoterSession(session_id=f"{cohort}-lurker", cohort=cohort, n_votes=0))
    db.commit()


def test_analyse_wave_report_golden(mem_db):
    from scripts import analyse_wave as aw

    _voters(mem_db, "w", [1, 3, 10])
    assert aw.format_report(aw.analyse(mem_db, "w")) == (
        "cohort            : w\n"
        "sessions          : 4  (voters = n_votes>0: 3)\n"
        "votes             : 14  median/head 3\n"
        "checks SERVED     : 0 of 3 (0%)   [LOWER BOUND on a harvested DB - see module docstring]\n"
        "  of those ELIGIBLE: 0 of 1  <- the guarantee the scheduler actually makes\n"
        "checks MEASURED   : 0 of 3 (0%)  <- answers\n"
        "  failed a check  : 0\n"
        "  low trust       : 0\n"
        "gold answers      : 0  abstained 0 (0%)\n"
        "top voter share   : 71%  -> ABOVE the 20% pre-registered threshold"
    )
    assert aw.format_report(aw.analyse(mem_db, "nobody")).splitlines()[1:4] == [
        "sessions          : 0  (voters = n_votes>0: 0)",
        "votes             : 0  median/head 0",
        "checks SERVED     : 0 of 0 (n/a)   [LOWER BOUND on a harvested DB - see module docstring]",
    ]


@pytest.mark.xfail(
    strict=True,
    reason="analyse_wave reports the upper-middle ballot count as the median for an even number of voters",
)
def test_analyse_wave_median_of_even_cohort(mem_db):
    from scripts import analyse_wave as aw

    _voters(mem_db, "odd", [1, 3, 10])
    _voters(mem_db, "even", [1, 2, 3, 100])
    assert aw.analyse(mem_db, "odd")["median_votes"] == 3  # positive control
    assert aw.analyse(mem_db, "even")["median_votes"] == 2.5


def test_difficulty_report_golden(mem_db):
    from app import difficulty
    from app.models import Metric
    from scripts import difficulty_report as dr

    t = _task(mem_db)
    g = _gen(mem_db, "gen-a", name="Gen A")
    outs = [_out(mem_db, t, g, f"d{i}.glb") for i in range(3)]
    difficulty.set_task_difficulty(mem_db, t.id, "easy")
    common = dict(scorer_version="v", gt_version_hash="h")
    mem_db.add(
        Metric(
            output_id=outs[0].id,
            chamfer=0.1234,
            fscore=0.5,
            status="ok",
            species_verdict="PASS",
            **common,
        )
    )
    mem_db.add(
        Metric(
            output_id=outs[1].id,
            chamfer=None,
            fscore=None,
            status="ok",
            species_verdict="FAIL",
            **common,
        )
    )
    mem_db.add(
        Metric(
            output_id=outs[2].id,
            chamfer=9.9,
            fscore=0.9,
            status="error",
            species_verdict="PASS",
            **common,
        )
    )
    mem_db.commit()
    header = (
        "| generator | n | scored | mean chamfer↓ | mean F-score↑ | mean structural↑ | "
        "species PASS-rate↑ |\n|---|---|---|---|---|---|---|\n"
    )
    empty = "| _(no tasks in this tier)_ | | | | | | |\n"
    assert dr.build_report(mem_db) == (
        "# Difficulty-Tier Scorecard\n\n"
        "## Tier: easy\n\n" + header + "| Gen A | 3 | 2 | 0.123 | 0.500 | — | 0.500 |\n\n"
        "## Tier: moderate\n\n" + header + empty + "\n"
        "## Tier: hard\n\n" + header + empty + "\n"
        "## Tier: untiered\n\n" + header + empty
    )


def _recon_taxon(db, name: str, recon: list[float], text: list[float]):
    t = _task(db, f"{name} — x")
    db.add(TraitRubric(task_id=t.id, taxon=name))
    gr = _gen(db, f"{name}-r", paradigm="image_recon")
    gt = _gen(db, f"{name}-t", paradigm="text_native")
    for g, scores in ((gr, recon), (gt, text)):
        for j, s in enumerate(scores):
            o = _out(db, t, g, f"{g.slug}-{j}.glb")
            db.add(Completeness(output_id=o.id, category="x", score=s))
    db.commit()


def _recon_report(monkeypatch, db, argv=()) -> str:
    from scripts import flag_recon_reliability as f

    monkeypatch.setattr(f, "SessionLocal", _Borrowed(db))
    monkeypatch.setattr(sys, "argv", ["x", *argv])
    rc, out = _stdout(f.main)
    assert rc == 0
    return out


def test_flag_recon_reliability_report_golden(monkeypatch, mem_db):
    assert _recon_report(monkeypatch, mem_db) == (
        "no taxa have completeness in BOTH image_recon and text_native yet — nothing to compare\n"
    )
    _recon_taxon(mem_db, "Cucurbita pepo", [0.1, 0.15], [1.0])
    _recon_taxon(mem_db, "Zea mays", [0.75], [0.875])
    _recon_taxon(mem_db, "Recon only", [0.5], [])
    assert _recon_report(monkeypatch, mem_db) == (
        "taxon                            recon    text     gap  flag\n"
        "Cucurbita pepo                    0.12    1.00    0.88   (n_recon=2, n_text=1)"
        "  <= INSPECT reference/capture\n"
        "Zea mays                          0.75    0.88    0.12   (n_recon=1, n_text=1)\n"
        "\n1 flagged for inspection: ['Cucurbita pepo']\n"
    )


@pytest.mark.xfail(
    strict=True,
    reason="completeness.recon_reliability_flags compares a raw float gap: 0.7-0.3 prints 0.40 but is not flagged at --gap 0.4",
)
def test_flag_recon_reliability_flag_matches_printed_gap(monkeypatch, mem_db):
    _recon_taxon(mem_db, "Alpha", [0.3], [0.7])
    _recon_taxon(mem_db, "Beta", [0.5], [0.9])
    _recon_taxon(mem_db, "Gamma", [0.5], [0.875])
    out = _recon_report(monkeypatch, mem_db, ["--gap", "0.4"])
    lines = out.splitlines()
    gamma = next(ln for ln in lines if ln.startswith("Gamma"))
    beta = next(ln for ln in lines if ln.startswith("Beta"))
    assert "0.38" in gamma and "INSPECT" not in gamma  # positive control: below threshold
    assert "0.40" in beta and "INSPECT" in beta
    alpha = next(ln for ln in lines if ln.startswith("Alpha"))
    assert "0.40" in alpha  # printed exactly at the threshold, like Beta ...
    assert "INSPECT" in alpha  # ... so it must be flagged like Beta


def _flag_untextured(monkeypatch, db, argv, geometry_only: set[str]) -> str:
    from scripts import flag_untextured as fu

    class Store:
        def read(self, path):
            if path == "broken.glb":
                raise OSError("truncated")
            return path.encode()

    monkeypatch.setattr(fu, "get_storage", lambda: Store())
    monkeypatch.setattr(fu, "is_geometry_only_glb", lambda b: b.decode() in geometry_only)
    monkeypatch.setattr(fu, "SessionLocal", _Borrowed(db))
    monkeypatch.setattr(sys, "argv", ["x", *argv])
    rc, out = _stdout(fu.main)
    assert rc == 0
    return out


def _untextured_rows(db):
    t = _task(db)
    g = _gen(db, "g-untex")
    outs = [
        _out(db, t, g, "was-flagged-now-textured.glb", meta_json='{"untextured": true}'),
        _out(db, t, g, "grey1.glb"),
        _out(db, t, g, "grey2.glb"),
        _out(db, t, g, "fine.glb"),
        _out(db, t, g, "broken.glb"),
    ]
    db.commit()
    return outs


def test_flag_untextured_apply_golden(monkeypatch, mem_db):
    outs = _untextured_rows(mem_db)
    out = _flag_untextured(monkeypatch, mem_db, [], {"grey1.glb", "grey2.glb"})
    a, b, c = outs[0].id, outs[1].id, outs[2].id
    assert out == (
        "5 votable GLB outputs to inspect\n"
        f"  flag   id={b} source=bio3d-arena grey1.glb\n"
        f"  flag   id={c} source=bio3d-arena grey2.glb\n"
        f"  error id={outs[4].id} broken.glb: truncated\n"
        "done: flagged 2, cleared 1, errors 1\n"
    )
    mem_db.expire_all()
    assert [json.loads(mem_db.get(ModelOutput, i).meta_json) for i in (a, b, c)] == [
        {},
        {"untextured": True},
        {"untextured": True},
    ]


@pytest.mark.xfail(
    strict=True,
    reason="flag_untextured --dry-run prints 'cleared N' (past tense) although nothing was cleared",
)
def test_flag_untextured_dry_run_says_would_clear(monkeypatch, mem_db):
    outs = _untextured_rows(mem_db)
    out = _flag_untextured(monkeypatch, mem_db, ["--dry-run"], {"grey1.glb", "grey2.glb"})
    mem_db.expire_all()
    assert mem_db.get(ModelOutput, outs[0].id).meta_json == '{"untextured": true}'  # untouched
    last = out.splitlines()[-1]
    assert last.startswith("done: would flag 2, ")  # positive control: the flag verb is conditional
    assert last == "done: would flag 2, would clear 1, errors 1"


def _validate_completeness(monkeypatch, db, tmp_path, rows: list[tuple[str, str, str]]):
    """rows: (human_verdict, note, metric category) per output."""
    import csv

    from scripts import validate_completeness as vc

    study = tmp_path / "study"
    study.mkdir()
    t = _task(db)
    g = _gen(db, f"g-vc-{tmp_path.name}")
    with open(study / "calibration_labels_x.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["output_id", "human_verdict", "note"])
        w.writeheader()
        for i, (verdict, note, pred) in enumerate(rows):
            o = _out(db, t, g, f"vc{i}.glb")
            w.writerow({"output_id": o.id, "human_verdict": verdict, "note": note})
            db.add(Completeness(output_id=o.id, category=pred, score=1.0))
    db.commit()
    results = tmp_path / "out" / "results.md"
    monkeypatch.setattr(vc, "STUDY_DIR", str(study))
    monkeypatch.setattr(vc, "RESULTS", str(results))
    monkeypatch.setattr(vc, "confirm_write_target", lambda *a, **k: None)
    monkeypatch.setattr(vc, "init_db", lambda: None)
    monkeypatch.setattr(vc, "SessionLocal", _Borrowed(db))
    monkeypatch.setattr(sys, "argv", ["x"])
    rc, _ = _stdout(vc.main)
    return rc, results.read_text()


_COMPLETE = ("present_correct", "", "complete")
_FRAGMENT = ("absent", "not a plant, junk", "fragment")


def test_validate_completeness_pass_golden(monkeypatch, mem_db, tmp_path):
    rc, text = _validate_completeness(
        monkeypatch, mem_db, tmp_path, [_COMPLETE] * 3 + [_FRAGMENT] * 3
    )
    assert rc == 0
    lines = text.splitlines()
    assert lines[:11] == [
        "# Completeness metric — validation results",
        "",
        "**Verdict:** binary complete/incomplete kappa = 1.0  →  PASS (>= 0.6)",
        "",
        "## Headline",
        "- eval outputs (in BOTH human GT and metric prediction): **6**",
        "- **binary complete/incomplete kappa: 1.0**  (the PASS gate)",
        "- 4-way category kappa: 1.0  (experimental — small per-class n)",
        "- isolated-organ recall: None  (experimental)",
        "- GT outputs with no metric prediction (dropped): 0",
        "",
    ]
    assert lines[12] == (
        "- Binary agreement kappa=1.000 — MODERATE, clearing the preregistered 0.6 gate → the "
        "metric is VALIDATED."
    )


@pytest.mark.xfail(
    strict=True,
    reason="validate_completeness calls a kappa of 0.000 'LOW, just below the preregistered 0.6 gate'",
)
def test_validate_completeness_zero_kappa_is_not_just_below(monkeypatch, mem_db, tmp_path):
    rows = [
        ("present_correct", "", "complete"),
        ("present_correct", "", "fragment"),
        ("present_correct", "", "complete"),
        ("absent", "not a plant, junk", "complete"),
        ("absent", "not a plant, junk", "fragment"),
        ("absent", "not a plant, junk", "complete"),
    ]
    rc, text = _validate_completeness(monkeypatch, mem_db, tmp_path, rows)
    assert rc == 2
    assert "**Verdict:** binary complete/incomplete kappa = 0.0  →  below the 0.6 PASS gate" in text
    interp = next(ln for ln in text.splitlines() if ln.startswith("- Binary agreement kappa="))
    assert interp.startswith("- Binary agreement kappa=0.000 — LOW")  # positive control
    assert "just below" not in interp


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="validate_completeness crashes formatting a None kappa when no output is in both GT and the metric",
)
def test_validate_completeness_with_nothing_to_compare_writes_a_report(
    monkeypatch, mem_db, tmp_path
):
    rc, text = _validate_completeness(monkeypatch, mem_db, tmp_path, [_COMPLETE, _FRAGMENT])
    assert rc == 0  # positive control: the same harness runs end to end with data

    other = tmp_path / "second"
    other.mkdir()
    rc, text = _validate_completeness(monkeypatch, mem_db, other, [])
    assert rc == 2
    assert "kappa = None  →  below the 0.6 PASS gate" in text


# ======================================================================= cross-DB movers


_HARVEST_SCHEMA = """
create table comparison (id integer primary key, task_id integer, output_a_id integer,
  output_b_id integer, criterion_id integer, session_id text, is_gold integer default 0);
create table vote (id integer primary key, comparison_id integer references comparison(id),
  winner text, session_id text);
create table voter_session (session_id text primary key, trust real, gold_seen integer,
  gold_passed integer, n_votes integer, cohort text);
"""


def _harvest(monkeypatch, tmp_path, *, gold_already_in_study: bool) -> str:
    from scripts import harvest_live_votes as h

    study, pub = tmp_path / "study.db", tmp_path / "pub.db"
    for p in (study, pub):
        c = sqlite3.connect(p)
        c.executescript(_HARVEST_SCHEMA)
        c.execute("insert into voter_session values ('s', 1, 0, 0, 1, 'w')")
        if gold_already_in_study or p == pub:
            c.execute(
                "insert into comparison (id, task_id, session_id, is_gold) values (1, 7, 's', 1)"
            )
        c.commit()
        c.close()
    c = sqlite3.connect(pub)
    c.execute("insert into comparison (id, task_id, session_id, is_gold) values (2, 7, 's', 0)")
    c.execute("insert into vote values (1, 1, 'a', 's')")
    c.execute("insert into vote values (2, 2, 'b', 's')")
    c.commit()
    c.close()
    monkeypatch.setenv("BIO3D_PUBLIC_DATABASE_URL", f"sqlite:///{pub}")
    monkeypatch.setattr(sys, "argv", ["x", "--dry-run", "--study", str(study)])
    rc, out = _stdout(h.main)
    assert rc == 0
    return out


def test_harvest_live_votes_dry_run_golden(monkeypatch, tmp_path):
    assert _harvest(monkeypatch, tmp_path, gold_already_in_study=False) == (
        "study max vote id      : 0\n"
        "live votes to harvest  : 2  (1 distinct sessions)\n"
        "new comparisons needed : 2\n"
        "  gold among them      : 1  (attention checks; never feed rankings)\n"
        "voter sessions to add  : 0  cohorts=-  (provenance: cohort/trust/gold)\n"
        "pk collisions          : votes=0 comparisons=0\n"
        "\n--dry-run: nothing written.\n"
    )


@pytest.mark.xfail(
    strict=True,
    reason="harvest_live_votes 'gold among them' counts gold comparisons the study already holds, not the new ones",
)
def test_harvest_live_votes_gold_count_is_of_new_comparisons(monkeypatch, tmp_path):
    out = _harvest(monkeypatch, tmp_path, gold_already_in_study=True).splitlines()
    assert out[2] == "new comparisons needed : 1"  # positive control: only comparison 2 is new
    assert out[5] == "pk collisions          : votes=0 comparisons=1"
    assert out[3] == "  gold among them      : 0  (attention checks; never feed rankings)"


def _promote_db(path: Path) -> None:
    e = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(e)
    e.dispose()
    c = sqlite3.connect(path)
    c.execute("INSERT INTO category (id, slug, name, description) VALUES (1,'c','C','')")
    c.execute(
        "INSERT INTO task (id, category_id, title, prompt, criteria_note, active, created) "
        "VALUES (1,1,'t','p','',1,'2026-01-01')"
    )
    c.commit()
    c.close()


def _promote_fixture(tmp_path: Path, target_gens: list[tuple[int, str]]) -> tuple[str, str]:
    src, dst = tmp_path / "src.db", tmp_path / "dst.db"
    _promote_db(src)
    _promote_db(dst)
    c = sqlite3.connect(src)
    c.execute(
        "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
        "VALUES (85,'fal:new','New','','model',0,'image_recon')"
    )
    c.execute(
        "INSERT INTO model_output (id, task_id, generator_id, title, asset_path, asset_format, "
        "meta_json, n_comparisons, is_gold, created, source) "
        "VALUES (600,1,85,'o','b.glb','glb','{}',7,0,'2026-01-01','api:fal:new')"
    )
    c.commit()
    c.close()
    c = sqlite3.connect(dst)
    for gid, slug in target_gens:
        c.execute(
            "INSERT INTO generator (id, slug, name, description, kind, is_anonymous, paradigm) "
            "VALUES (?, ?, ?, '', 'model', 0, 'image_recon')",
            (gid, slug, slug),
        )
    c.commit()
    c.close()
    return str(src), str(dst)


def _owner_of_600(dst: str) -> tuple:
    c = sqlite3.connect(dst)
    try:
        return c.execute(
            "SELECT g.slug, mo.n_comparisons FROM model_output mo "
            "JOIN generator g ON g.id = mo.generator_id WHERE mo.id = 600"
        ).fetchone()
    finally:
        c.close()


def test_promote_generators_fresh_golden(tmp_path):
    from scripts.promote_generators import promote

    src, dst = _promote_fixture(tmp_path, [])
    s = promote(src, dst, ["fal:new"], apply=True)
    assert (s["generators"], s["model_output"]) == (1, 1)
    assert _owner_of_600(dst) == ("fal:new", 0)  # counter reset: rule 2


@pytest.mark.xfail(
    strict=True,
    reason="promote_generators inserts outputs with the SOURCE generator_id even when the slug already "
    "exists in the target under another id, attaching them to an unrelated generator",
)
def test_promote_generators_attaches_outputs_to_the_same_slug(tmp_path):
    from scripts.promote_generators import promote

    src, dst = _promote_fixture(tmp_path, [(40, "fal:new"), (85, "other")])
    s = promote(src, dst, ["fal:new"], apply=True)
    assert (s["generators"], s["model_output"]) == (0, 1)  # positive control: slug already there
    assert _owner_of_600(dst) == ("fal:new", 0)


# ======================================================================= public headline counts


def _hidden_and_visible(db):
    t = _task(db)
    t.active = True
    vis = _gen(db, "gen-alpha", paradigm="image_recon")
    hid = _gen(db, "trellis", paradigm="image_recon")  # config.APP_HIDDEN_GENERATOR_SLUGS
    _gen(db, "decoy-x", kind="decoy")
    _out(db, t, vis, "v1.glb")
    _out(db, t, vis, "v2.glb")
    _out(db, t, hid, "h1.glb")
    db.commit()
    return vis, hid


def test_readme_stats_golden(mem_db):
    from scripts.readme_stats import compute

    t = _task(mem_db)
    a = _gen(mem_db, "gen-alpha")
    b = _gen(mem_db, "gen-beta")
    d = _gen(mem_db, "decoy-x", kind="decoy")
    _out(mem_db, t, a, "a1.glb")
    _out(mem_db, t, a, "a2.glb")
    _out(mem_db, t, b, "b1.glb", hidden_at=datetime(2026, 1, 1))
    _out(mem_db, t, d, "d1.glb")
    _out(mem_db, t, a, "gold.glb", is_gold=True)
    mem_db.commit()
    assert compute(mem_db) == {"outputs_votable": 3, "entrants": 1, "tasks_active": 1, "votes": 0}


@pytest.mark.xfail(
    strict=True,
    reason="readme_stats counts app-hidden generators (e.g. trellis) and their outputs in the README headline",
)
def test_readme_stats_excludes_app_hidden_generators(mem_db):
    from app import service
    from scripts.readme_stats import compute

    vis, hid = _hidden_and_visible(mem_db)
    assert service.app_hidden_generator_ids(mem_db) == {hid.id}  # positive control
    assert compute(mem_db) == {"outputs_votable": 2, "entrants": 1, "tasks_active": 1, "votes": 0}


@pytest.mark.xfail(
    strict=True,
    reason="web_common._hero_stats counts app-hidden generators in the home page's 'N generators'",
)
def test_hero_stats_excludes_app_hidden_generators(mem_db):
    from app.web_common import _hero_stats

    vis, hid = _hidden_and_visible(mem_db)
    hs = _hero_stats(mem_db)
    assert (hs["total_votes"], hs["tasks_count"]) == (0, 1)  # positive control
    assert hs["models_count"] == 1
