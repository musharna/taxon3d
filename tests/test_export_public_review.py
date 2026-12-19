"""Correctness review of `scripts/export_public.py`: regressions for the bugs it found, plus
controls showing the valid path still works.

Every external effect is faked: the Node/gltf-transform toolchain (`mesh_compress`, `mesh_lod`,
`texture_downscale`), the database session in `main`, and storage (a `LocalStorageBackend` in a
tmp dir). Nothing here needs Node, Blender, a GPU or the network.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine as real_create_engine
from sqlalchemy import event, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import config
from app.models import (
    Category,
    Comparison,
    Generator,
    KBallot,
    ModelOutput,
    Task,
    Vote,
)
from app.storage import LocalStorageBackend
from scripts import export_public
from scripts.export_public import (
    ReferenceLicenseError,
    _stage_assets,
    _stamp_lod,
    copy_reference_gallery,
    export_bundle,
)
from tests.factories import mark_evaluated, overall_criterion


# --------------------------------------------------------------------------- fixtures


def _seed(db, n_outputs: int = 3):
    """A fresh category/generator/task with `n_outputs` own-output meshes, all evaluated.

    Unique slugs per call so nothing collides with rows other test modules leak onto the
    suite's shared engine. Own outputs (`source="bio3d-arena"`) are exempt from the licence
    gate, so the bundle is about referential filtering and nothing else.
    """
    tag = uuid.uuid4().hex[:10]
    cat = Category(slug=f"rv-{tag}", name="Review")
    gen = Generator(slug=f"rv-{tag}", name=f"Review {tag}", kind="model")
    db.add_all([cat, gen])
    db.flush()
    task = Task(category_id=cat.id, title=f"Review task {tag}", prompt="p", active=True)
    db.add(task)
    db.flush()
    outs = [
        ModelOutput(
            task_id=task.id,
            generator_id=gen.id,
            asset_path=f"rv/{tag}/{i}.glb",
            source="bio3d-arena",
            license=None,
        )
        for i in range(n_outputs)
    ]
    db.add_all(outs)
    db.flush()
    mark_evaluated(db, *outs)
    return SimpleNamespace(tag=tag, cat=cat, gen=gen, task=task, outs=outs)


def _store_for(tmp_path: Path, outs) -> LocalStorageBackend:
    store = LocalStorageBackend(tmp_path / "src_assets")
    for o in outs:
        store.save(o.asset_path, f"MESH-{o.id}".encode())
    return store


def _export(db, s, tmp_path, store, **kw):
    out = tmp_path / "bundle"
    manifest = export_bundle(
        db,
        store,
        task_titles=[s.task.title],
        generator_slugs=[s.gen.slug],
        out_dir=out,
        **kw,
    )
    return out, manifest


def _no_gallery(monkeypatch, tmp_path):
    """Point the gallery source at an empty dir so the export is about rows only."""
    empty = tmp_path / "no-gallery-assets"
    empty.mkdir(exist_ok=True)
    monkeypatch.setattr(config, "ASSET_DIR", empty)


def _fk_enforcing_create_engine(*args, **kwargs):
    """`create_engine` that turns SQLite FK enforcement on, as Postgres always has it.

    The import's own engine leaves SQLite at its default (FKs parsed and ignored), which is
    exactly why a bundle with a dangling reference imports cleanly in tests and dies on the
    public Postgres instance.
    """
    eng = real_create_engine(*args, **kwargs)

    @event.listens_for(eng, "connect")
    def _fk_on(dbapi_conn, _record):  # noqa: ANN001
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    return eng


# --------------------------------------------------------------------------- K-ballot closure


def _k_ballot(db, s, crit, *, best, shown, sid="kb-session"):
    kb = KBallot(
        task_id=s.task.id,
        criterion_id=crit.id,
        session_id=sid,
        output_ids_json=json.dumps([o.id for o in shown]),
        best_output_id=best.id,
        resolved=True,
    )
    db.add(kb)
    db.flush()
    comps = []
    for loser in shown:
        if loser.id == best.id:
            continue
        c = Comparison(
            task_id=s.task.id,
            output_a_id=best.id,
            output_b_id=loser.id,
            criterion_id=crit.id,
            session_id=sid,
            ballot_id=kb.id,
        )
        db.add(c)
        db.flush()
        db.add(Vote(comparison_id=c.id, winner="a", session_id=sid))
        db.flush()
        comps.append(c)
    return kb, comps


def test_k_ballot_comparisons_ship_their_ballot(db_session, tmp_path, monkeypatch):
    """A comparison resolved from a 4-up ballot carries `ballot_id`, an FK to `kballot`. The
    bundle never shipped `kballot`, so every such row referenced nothing and the import into
    an FK-enforcing database (the public Postgres instance) was refused outright."""
    _no_gallery(monkeypatch, tmp_path)
    s = _seed(db_session, 3)
    crit = overall_criterion(db_session)
    kb, comps = _k_ballot(db_session, s, crit, best=s.outs[0], shown=s.outs)
    store = _store_for(tmp_path, s.outs)

    out, _ = _export(db_session, s, tmp_path, store)
    rows = json.loads((out / "rows.json").read_text())

    shipped_ballots = {r["id"] for r in rows.get("kballot", [])}
    shipped = {r["id"]: r for r in rows["comparison"]}
    for c in comps:
        assert c.id in shipped  # the comparisons themselves still ship
        assert shipped[c.id]["ballot_id"] in shipped_ballots, (
            f"comparison {c.id} ships ballot_id={kb.id}, which the bundle does not contain"
        )


def test_k_ballot_bundle_imports_into_an_fk_enforcing_db(db_session, tmp_path, monkeypatch):
    """The end-to-end failure: the importer refuses the bundle once FKs are enforced."""
    from scripts import import_public

    _no_gallery(monkeypatch, tmp_path)
    s = _seed(db_session, 3)
    crit = overall_criterion(db_session)
    kb, comps = _k_ballot(db_session, s, crit, best=s.outs[1], shown=s.outs)
    store = _store_for(tmp_path, s.outs)
    out, _ = _export(db_session, s, tmp_path, store)

    monkeypatch.setattr(import_public, "create_engine", _fk_enforcing_create_engine)
    url = f"sqlite:///{tmp_path / 'public.db'}"
    counts = import_public.import_bundle(
        out, database_url=url, storage=LocalStorageBackend(tmp_path / "dst")
    )
    assert counts["comparison"] == len(comps)
    with Session(real_create_engine(url)) as pub:
        got = pub.get(KBallot, kb.id)
        assert got is not None and got.best_output_id == s.outs[1].id
        ballot_ids = set(pub.execute(select(Comparison.ballot_id)).scalars())
        assert ballot_ids == {kb.id}


@pytest.mark.xfail(
    strict=True,
    raises=IntegrityError,
    reason=(
        "task.reference_asset_id -> model_output -> task is a cycle; import_public merges row by "
        "row with autoflush, so the task is inserted before the output it names and an "
        "FK-enforcing database refuses it. Needs a fix in scripts/import_public.py, not here."
    ),
)
def test_a_task_reference_asset_survives_an_fk_enforcing_import(db_session, tmp_path, monkeypatch):
    from scripts import import_public

    _no_gallery(monkeypatch, tmp_path)
    s = _seed(db_session, 2)
    s.task.reference_asset_id = s.outs[0].id
    db_session.flush()
    out, _ = _export(db_session, s, tmp_path, _store_for(tmp_path, s.outs))
    monkeypatch.setattr(import_public, "create_engine", _fk_enforcing_create_engine)
    url = f"sqlite:///{tmp_path / 'public.db'}"
    import_public.import_bundle(out, database_url=url, storage=LocalStorageBackend(tmp_path / "d"))
    with Session(real_create_engine(url)) as pub:
        assert pub.get(Task, s.task.id).reference_asset_id == s.outs[0].id


def test_only_ballots_behind_shipped_comparisons_ship(db_session, tmp_path, monkeypatch):
    """Positive control on the filter: a pairwise vote still ships with ballot_id NULL, and a
    ballot whose comparisons were all dropped (a loser outside the bundle) does not ship."""
    _no_gallery(monkeypatch, tmp_path)
    s = _seed(db_session, 2)
    other = _seed(db_session, 1)  # a generator NOT in the allowlist
    crit = overall_criterion(db_session)
    # Pairwise, no ballot.
    pw = Comparison(
        task_id=s.task.id,
        output_a_id=s.outs[0].id,
        output_b_id=s.outs[1].id,
        criterion_id=crit.id,
        session_id="pw",
    )
    db_session.add(pw)
    db_session.flush()
    # A ballot whose only derived comparison references an output outside the bundle.
    foreign = ModelOutput(
        task_id=s.task.id,
        generator_id=other.gen.id,
        asset_path="rv/foreign.glb",
        source="bio3d-arena",
    )
    db_session.add(foreign)
    db_session.flush()
    mark_evaluated(db_session, foreign)
    dropped_kb, _ = _k_ballot(db_session, s, crit, best=s.outs[0], shown=[s.outs[0], foreign])
    store = _store_for(tmp_path, s.outs)

    out, manifest = _export(db_session, s, tmp_path, store)
    rows = json.loads((out / "rows.json").read_text())
    by_id = {r["id"]: r for r in rows["comparison"]}
    assert by_id[pw.id]["ballot_id"] is None
    assert dropped_kb.id not in {r["id"] for r in rows.get("kballot", [])}
    assert manifest["counts"].get("kballot", 0) == 0


# --------------------------------------------------------------------------- gallery manifests


def _gallery_root(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "assets"
    (root / "reference" / "gallery").mkdir(parents=True)
    monkeypatch.setattr(config, "ASSET_DIR", root)
    return root / "reference" / "gallery"


def _photo(slug_dir: Path, name: str, data: bytes = b"\xff\xd8\xff jpeg") -> None:
    p = slug_dir / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


@pytest.mark.parametrize("payload", ["null", '{"items": []}', '"1.jpg"', "3"])
def test_a_gallery_manifest_that_is_not_a_list_is_named(tmp_path, monkeypatch, payload):
    """`service._gallery_manifest` refuses a manifest that is not a list. The export iterated
    it anyway: `null` died with a bare TypeError naming no slug, and an object iterated its
    KEYS, kept none, and shipped an empty manifest as though the gallery had none."""
    gal = _gallery_root(tmp_path, monkeypatch)
    d = gal / "quercus_robur"
    d.mkdir()
    (d / "manifest.json").write_text(payload)
    with pytest.raises(ReferenceLicenseError, match="quercus_robur"):
        copy_reference_gallery(tmp_path / "out", "display")


def test_a_list_manifest_still_ships(tmp_path, monkeypatch):
    gal = _gallery_root(tmp_path, monkeypatch)
    d = gal / "quercus_robur"
    d.mkdir()
    _photo(d, "1.jpg")
    (d / "manifest.json").write_text(
        json.dumps([{"file": "1.jpg", "license": "cc0", "passed_qa": True}])
    )
    out = tmp_path / "out"
    assert copy_reference_gallery(out, "redistribute") == 1
    assert (out / "assets/reference/gallery/quercus_robur/1.jpg").is_file()


def test_a_manifest_entry_cannot_reach_outside_its_gallery(tmp_path, monkeypatch):
    """`file` is joined onto the gallery dir unchecked. `../other/x.jpg` copied ANOTHER
    taxon's photo — one that taxon's own manifest withholds as QA-failed — into the bundle,
    past the gate that withholds it. The good entry beside it still ships."""
    gal = _gallery_root(tmp_path, monkeypatch)
    rose, rubus = gal / "rosa_canina", gal / "rubus_fruticosus"
    rose.mkdir()
    rubus.mkdir()
    _photo(rose, "ok.jpg")
    _photo(rubus, "rejected.jpg", b"QA-FAILED")
    (rubus / "manifest.json").write_text(
        json.dumps([{"file": "rejected.jpg", "license": "cc0", "passed_qa": False}])
    )
    (rose / "manifest.json").write_text(
        json.dumps(
            [
                {"file": "ok.jpg", "license": "cc0", "passed_qa": True},
                {"file": "../rubus_fruticosus/rejected.jpg", "license": "cc0", "passed_qa": True},
            ]
        )
    )
    out = tmp_path / "out"
    n = copy_reference_gallery(out, "display")
    shipped = out / "assets" / "reference" / "gallery"
    assert not (shipped / "rubus_fruticosus" / "rejected.jpg").exists()
    assert n == 1
    assert json.loads((shipped / "rosa_canina" / "manifest.json").read_text()) == [
        {"file": "ok.jpg", "license": "cc0", "passed_qa": True}
    ]


def test_an_absolute_file_entry_is_not_shipped(tmp_path, monkeypatch):
    gal = _gallery_root(tmp_path, monkeypatch)
    d = gal / "rosa_canina"
    d.mkdir()
    secret = tmp_path / "elsewhere.jpg"
    secret.write_bytes(b"not a gallery photo")
    (d / "manifest.json").write_text(
        json.dumps([{"file": str(secret), "license": "cc0", "passed_qa": True}])
    )
    out = tmp_path / "out"
    assert copy_reference_gallery(out, "display") == 0
    assert (
        json.loads((out / "assets/reference/gallery/rosa_canina/manifest.json").read_text()) == []
    )


def test_a_photo_in_a_subfolder_ships_at_its_key(tmp_path, monkeypatch):
    """`service.reference_images_for_task` serves `reference/gallery/<slug>/<file>`, so a
    `file` with a subfolder is a valid key. The export crashed on it with FileNotFoundError
    because only the slug dir was created."""
    gal = _gallery_root(tmp_path, monkeypatch)
    d = gal / "rosa_canina"
    d.mkdir()
    _photo(d, "2026/1.jpg")
    (d / "manifest.json").write_text(
        json.dumps([{"file": "2026/1.jpg", "license": "cc0", "passed_qa": True}])
    )
    out = tmp_path / "out"
    assert copy_reference_gallery(out, "display") == 1
    assert (out / "assets/reference/gallery/rosa_canina/2026/1.jpg").is_file()


@pytest.mark.parametrize("bad", [5, None, "", ".", ["1.jpg"], {"f": 1}])
def test_a_malformed_file_entry_is_skipped_not_fatal(tmp_path, monkeypatch, bad):
    """Control: one malformed entry costs that entry, not the gallery or the export."""
    gal = _gallery_root(tmp_path, monkeypatch)
    d = gal / "rosa_canina"
    d.mkdir()
    _photo(d, "ok.jpg")
    (d / "manifest.json").write_text(
        json.dumps(
            [
                {"file": bad, "license": "cc0", "passed_qa": True},
                {"file": "ok.jpg", "license": "cc0", "passed_qa": True},
            ]
        )
    )
    out = tmp_path / "out"
    assert copy_reference_gallery(out, "display") == 1
    shipped = json.loads((out / "assets/reference/gallery/rosa_canina/manifest.json").read_text())
    assert [i["file"] for i in shipped] == ["ok.jpg"]


# --------------------------------------------------------------------------- LOD stamping


@pytest.mark.parametrize("meta", ["[1, 2]", '"text"', "5", "true", "1.5"])
def test_stamp_lod_on_valid_json_that_is_not_an_object(meta):
    """`"[1]"`, `"5"`, `'"x"'` and `"true"` are valid JSON but not objects, and stamping one
    raised TypeError — inside the asset loop, after every earlier mesh had been compressed.
    Unparseable meta is already replaced by a fresh object (pinned in
    test_mesh_lod_serving.py); a non-object must get the same treatment, not a crash."""
    row = {"meta_json": meta}
    _stamp_lod(row)
    assert json.loads(row["meta_json"]) == {"lod": True}


def test_stamp_lod_keeps_an_object(tmp_path):
    row = {"meta_json": json.dumps({"sha256": "abc", "lod": False})}
    _stamp_lod(row)
    assert json.loads(row["meta_json"]) == {"sha256": "abc", "lod": True}


# --------------------------------------------------------------------------- staging: fakes


class _FakeToolchain:
    """Stands in for gltf-transform. Records calls; behaviour set per test."""

    def __init__(self, tmp_path: Path, monkeypatch):
        cli = tmp_path / "cli.js"
        cli.write_text("// fake")
        from app import mesh_compress, mesh_lod, texture_downscale

        monkeypatch.setattr(mesh_compress, "node_binary", lambda: "node")
        monkeypatch.setattr(mesh_compress, "require_node", lambda _n: 22)
        monkeypatch.setattr(mesh_compress, "cli_entry", lambda: str(cli))
        monkeypatch.setattr(texture_downscale, "downscale_glb", lambda data: (data, {"resized": 0}))
        self.compress_behaviour = "shrink"
        self.lod_behaviour = "geometry"
        monkeypatch.setattr(mesh_compress, "compress_glb", self._compress)
        monkeypatch.setattr(mesh_lod, "write_best_lod", self._lod)
        monkeypatch.setattr(mesh_lod, "is_lod_candidate", lambda rel, size: True)

    def _compress(self, src, dst, *, node, cli_entry):
        from app.mesh_compress import CompressionResult

        b = self.compress_behaviour
        if b == "crash_after_partial_write":
            Path(dst).write_bytes(b"half a mesh")
            raise RuntimeError("gltf-transform draco failed (exit 137)")
        if b == "keep_original":
            return CompressionResult(Path(src).stat().st_size, 0, kept=False)
        Path(dst).write_bytes(b"D")
        return CompressionResult(Path(src).stat().st_size, 1, kept=True)

    def _lod(self, src, dst, *, node, cli_entry):
        from app import mesh_lod

        b = self.lod_behaviour
        if b == "crash_after_partial_write":
            Path(dst).write_bytes(b"half an lod")
            raise RuntimeError("gltf-transform simplify failed (exit 1)")
        if b == "refused":
            raise mesh_lod.LodCollapsed("collapsed")
        if b == "none":
            return None
        Path(dst).write_bytes(b"L")
        return b


def _rows(*paths, meta="{}"):
    return [{"asset_path": p, "meta_json": meta} for p in paths]


def test_a_failed_compression_leaves_no_temp_file_in_the_bundle(tmp_path, monkeypatch):
    """gltf-transform can write part of its output and then fail. `_stage_assets` let the
    RuntimeError through (correctly — the export must stop) but left `*.tmpdraco.glb` under
    `assets/`, and the importer uploads every file under `assets/`."""
    fake = _FakeToolchain(tmp_path, monkeypatch)
    fake.compress_behaviour = "crash_after_partial_write"
    store = LocalStorageBackend(tmp_path / "src")
    store.save("m/a.glb", b"GLB-A" * 10)
    out = tmp_path / "bundle"
    with pytest.raises(RuntimeError, match="draco failed"):
        _stage_assets(out, store, _rows("m/a.glb"), compress=True, lod=True)
    leftovers = [p.name for p in (out / "assets").rglob("*") if p.is_file()]
    assert leftovers == ["a.glb"], leftovers


def test_a_failed_lod_leaves_no_partial_companion(tmp_path, monkeypatch):
    fake = _FakeToolchain(tmp_path, monkeypatch)
    fake.lod_behaviour = "crash_after_partial_write"
    store = LocalStorageBackend(tmp_path / "src")
    store.save("m/a.glb", b"GLB-A" * 10)
    out = tmp_path / "bundle"
    with pytest.raises(RuntimeError, match="simplify failed"):
        _stage_assets(out, store, _rows("m/a.glb"), compress=True, lod=True)
    leftovers = sorted(p.name for p in (out / "assets").rglob("*") if p.is_file())
    assert leftovers == ["a.glb"], leftovers


def test_successful_compression_and_lod_still_ship(tmp_path, monkeypatch):
    """Positive control for the cleanup: the happy path keeps both files and stamps the row."""
    _FakeToolchain(tmp_path, monkeypatch)
    store = LocalStorageBackend(tmp_path / "src")
    store.save("m/a.glb", b"GLB-A" * 10)
    store.save("m/b.ply", b"PLY")
    rows = _rows("m/a.glb", "m/b.ply")
    out = tmp_path / "bundle"
    stats = _stage_assets(out, store, rows, compress=True, lod=True)
    files = sorted(p.name for p in (out / "assets").rglob("*") if p.is_file())
    assert files == ["a.glb", "a.lod.glb", "b.ply"]
    assert (out / "assets/m/a.glb").read_bytes() == b"D"
    assert stats["compressed"] == 1 and stats["skipped_not_glb"] == 1
    assert stats["lod_generated"] == 1 and stats["lod_geometry"] == 1
    assert json.loads(rows[0]["meta_json"]) == {"lod": True}
    assert json.loads(rows[1]["meta_json"]) == {}
    assert stats["bytes_before"] == 50 + 3 and stats["bytes_after"] == 1 + 3


@pytest.mark.parametrize(
    "lod_behaviour, key",
    [("refused", "lod_refused"), ("none", "lod_not_worth_it"), ("texture", "lod_texture")],
)
def test_lod_outcomes_are_counted(tmp_path, monkeypatch, capsys, lod_behaviour, key):
    fake = _FakeToolchain(tmp_path, monkeypatch)
    fake.lod_behaviour = lod_behaviour
    fake.compress_behaviour = "keep_original"
    store = LocalStorageBackend(tmp_path / "src")
    store.save("a.glb", b"GLB" * 5)
    rows = _rows("a.glb")
    stats = _stage_assets(tmp_path / "b", store, rows, compress=True, lod=True)
    assert stats[key] == 1
    assert stats["kept_original"] == 1 and stats["compressed"] == 0
    stamped = json.loads(rows[0]["meta_json"]).get("lod") is True
    assert stamped is (lod_behaviour == "texture")
    if lod_behaviour == "refused":
        assert "LOD refused for a.glb" in capsys.readouterr().err


def test_a_glb_that_does_not_parse_is_named(tmp_path, monkeypatch):
    from app import texture_downscale

    _FakeToolchain(tmp_path, monkeypatch)

    def _boom(_data):
        raise ValueError("bad magic")

    monkeypatch.setattr(texture_downscale, "downscale_glb", _boom)
    store = LocalStorageBackend(tmp_path / "src")
    store.save("x/broken.glb", b"nope")
    with pytest.raises(ValueError, match=r"x/broken\.glb: not a readable GLB"):
        _stage_assets(tmp_path / "b", store, _rows("x/broken.glb"), compress=True)


def _png_glb(side: int) -> bytes:
    """A GLB carrying one embedded `side`x`side` PNG and nothing else."""
    import io
    import struct

    from PIL import Image

    b = io.BytesIO()
    Image.new("RGB", (side, side), (90, 140, 60)).save(b, "PNG")
    png = b.getvalue() + b"\x00" * (-len(b.getvalue()) % 4)
    js = json.dumps(
        {
            "asset": {"version": "2.0"},
            "images": [{"bufferView": 0, "mimeType": "image/png"}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(png)}],
            "buffers": [{"byteLength": len(png)}],
        }
    ).encode()
    js += b" " * (-len(js) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(png), 0x004E4942)
    body += png
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


@pytest.mark.parametrize(
    "side, lod",
    # 2048 is resized by the export's own downscale; 1024 is not (it fits the 1536 cap) but is
    # by the LOD texture tier (768 cap), so the encoder first runs inside write_best_lod.
    [(2048, False), (1024, True)],
)
def test_a_missing_webp_encoder_names_the_asset(tmp_path, monkeypatch, side, lod):
    """A Pillow without WebP fails the export loudly (texture_downscale raises rather than
    skip), and the failure names the asset as every other per-file stop here does, without
    calling the GLB unreadable: the file is fine, the machine cannot encode."""
    from PIL import Image

    from app import mesh_lod, texture_downscale

    real_downscale, real_best = texture_downscale.downscale_glb, mesh_lod.write_best_lod
    fake = _FakeToolchain(tmp_path, monkeypatch)
    fake.compress_behaviour = "keep_original"
    monkeypatch.setattr(texture_downscale, "downscale_glb", real_downscale)
    monkeypatch.setattr(mesh_lod, "write_best_lod", real_best)

    def no_geometry_tier(*_a, **_k):
        raise mesh_lod.LodCollapsed("collapsed")

    monkeypatch.setattr(mesh_lod, "generate_lod", no_geometry_tier)
    store = LocalStorageBackend(tmp_path / "src")
    store.save("x/big.glb", _png_glb(side))

    # Positive control: with the encoder present the same file stages and is reduced.
    stats = _stage_assets(tmp_path / "ok", store, _rows("x/big.glb"), compress=True, lod=lod)
    assert stats["lod_texture" if lod else "textures_resized"] == 1

    monkeypatch.delitem(Image.SAVE, "WEBP")
    out = tmp_path / "b"
    with pytest.raises(texture_downscale.TextureEncodeFailed) as ei:
        _stage_assets(out, store, _rows("x/big.glb"), compress=True, lod=lod)
    assert str(ei.value).startswith("x/big.glb: ")
    assert "WEBP" in str(ei.value) and "not a readable GLB" not in str(ei.value)
    assert not (out / "assets/x/big.lod.glb").exists()


def test_resized_textures_are_written_and_counted(tmp_path, monkeypatch):
    from app import texture_downscale

    fake = _FakeToolchain(tmp_path, monkeypatch)
    fake.compress_behaviour = "keep_original"
    monkeypatch.setattr(texture_downscale, "downscale_glb", lambda d: (b"SMALL", {"resized": 2}))
    store = LocalStorageBackend(tmp_path / "src")
    store.save("a.glb", b"BIG" * 20)
    out = tmp_path / "b"
    stats = _stage_assets(out, store, _rows("a.glb"), compress=True, lod=False)
    assert stats["textures_resized"] == 2
    assert (out / "assets/a.glb").read_bytes() == b"SMALL"
    assert stats["bytes_after"] == len(b"SMALL")


def test_compress_without_a_cli_fails_before_any_file_is_staged(tmp_path, monkeypatch):
    from app import mesh_compress

    _FakeToolchain(tmp_path, monkeypatch)
    monkeypatch.setattr(mesh_compress, "cli_entry", lambda: None)
    store = LocalStorageBackend(tmp_path / "src")
    store.save("a.glb", b"GLB")
    out = tmp_path / "b"
    with pytest.raises(mesh_compress.ToolchainUnavailable, match="BIO3D_GLTF_TRANSFORM_CLI"):
        _stage_assets(out, store, _rows("a.glb"), compress=True)
    assert not (out / "assets").exists()


def test_empty_staging_reports_a_zero_ratio(tmp_path):
    stats = _stage_assets(tmp_path / "b", LocalStorageBackend(tmp_path), [], compress=False)
    assert stats["bytes_before"] == stats["bytes_after"] == 0
    assert stats["ratio"] == 0.0


# --------------------------------------------------------------------------- export_bundle


def test_dry_run_writes_nothing(db_session, tmp_path, monkeypatch):
    _no_gallery(monkeypatch, tmp_path)
    s = _seed(db_session, 2)
    store = _store_for(tmp_path, s.outs)
    out, manifest = _export(db_session, s, tmp_path, store, dry_run=True)
    assert manifest["dry_run"] is True
    assert manifest["n_outputs"] == 2
    assert not out.exists()


def test_baked_gt_ships_only_when_present(db_session, tmp_path, monkeypatch):
    from app.models import ReconTask

    _no_gallery(monkeypatch, tmp_path)
    s = _seed(db_session, 1)
    s2 = _seed(db_session, 1)
    db_session.add_all(
        [
            ReconTask(task_id=s.task.id, species_slug=f"sp_{s.tag}"),
            ReconTask(task_id=s2.task.id, species_slug=f"sp_{s2.tag}"),
        ]
    )
    db_session.flush()
    store = _store_for(tmp_path, s.outs + s2.outs)
    store.save(f"{config.GT_ASSET_SUBDIR}/sp_{s.tag}.glb", b"GT")
    out = tmp_path / "bundle"
    export_bundle(
        db_session,
        store,
        task_titles=[s.task.title, s2.task.title],
        generator_slugs=[s.gen.slug, s2.gen.slug],
        out_dir=out,
    )
    assert sorted(p.name for p in (out / "gt").iterdir()) == [f"sp_{s.tag}.glb"]
    assert (out / "gt" / f"sp_{s.tag}.glb").read_bytes() == b"GT"


# --------------------------------------------------------------------------- main


@pytest.fixture
def fake_main(monkeypatch):
    calls = SimpleNamespace(export_kwargs=None, closed=False, flags=[])

    class _DB:
        def close(self):
            calls.closed = True

    def _export(db, storage, **kw):
        calls.export_kwargs = kw
        if calls.flags == "raise":
            raise RuntimeError("export failed")
        return {"ok": True}

    import app.completeness as completeness

    monkeypatch.setattr(export_public, "SessionLocal", _DB)
    monkeypatch.setattr(export_public, "get_storage", lambda: object())
    monkeypatch.setattr(export_public, "export_bundle", _export)
    monkeypatch.setattr(completeness, "recon_reliability_flags", lambda db: calls.flags)
    return calls


def _run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["export_public", *argv])
    return export_public.main()


def test_main_wires_flags_through(monkeypatch, fake_main, capsys):
    rc = _run_main(
        monkeypatch, "--tasks", "Quercus robur — x,Rosa canina — y", "--generators", "a,b",
        "--out", "o", "--posture", "display", "--dry-run",
    )  # fmt: skip
    assert rc == 0
    kw = fake_main.export_kwargs
    assert kw["task_titles"] == ["Quercus robur — x", "Rosa canina — y"]
    assert kw["generator_slugs"] == ["a", "b"]
    assert kw["posture"] == "display" and kw["dry_run"] is True
    assert kw["compress"] is True and kw["lod"] is True
    assert fake_main.closed
    assert json.loads(capsys.readouterr().out) == {"ok": True}


def test_main_no_compress_also_disables_lod(monkeypatch, fake_main):
    _run_main(monkeypatch, "--tasks", "t", "--generators", "g", "--out", "o", "--no-compress")
    assert fake_main.export_kwargs["compress"] is False
    assert fake_main.export_kwargs["lod"] is False


def test_main_no_lod_keeps_compression(monkeypatch, fake_main):
    _run_main(monkeypatch, "--tasks", "t", "--generators", "g", "--out", "o", "--no-lod")
    assert fake_main.export_kwargs["compress"] is True
    assert fake_main.export_kwargs["lod"] is False


def test_main_prints_the_recon_advisory_for_exported_taxa_only(monkeypatch, fake_main, capsys):
    fake_main.flags = [
        {"taxon": "Quercus robur", "flag": True},
        {"taxon": "Rosa canina", "flag": False},
        {"taxon": "Zea mays", "flag": True},
    ]
    _run_main(
        monkeypatch, "--tasks", "Quercus robur — recon,Rosa canina — recon",
        "--generators", "g", "--out", "o",
    )  # fmt: skip
    err = capsys.readouterr().err
    assert "1 exported taxon(s)" in err and "Quercus robur" in err
    assert "Zea mays" not in err and "Rosa canina" not in err


def test_main_closes_the_session_when_the_export_fails(monkeypatch, fake_main):
    fake_main.flags = "raise"
    with pytest.raises(RuntimeError, match="export failed"):
        _run_main(monkeypatch, "--tasks", "t", "--generators", "g", "--out", "o")
    assert fake_main.closed
