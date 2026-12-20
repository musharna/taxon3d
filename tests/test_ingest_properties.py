"""Property and table tests for app/ingest.py's invariants.

- validate_asset answers a stats dict or raises IngestError, for any bytes and any extension,
  and is case-insensitive in the extension.
- Molecular stats count what was written: atoms in a V2000/V3000 counts line, ATOM/HETATM
  records in a PDB, molecules in an SDF, under every real line ending.
- register_output stores each distinct payload once per (task, generator), whatever meta the
  caller sends, and the recorded sha256 is always the digest of the stored bytes.
- The upserts are idempotent and only heal a blank paradigm.

Derandomized and bounded like tests/test_property_fuzz.py: no example database, the same run
every time. Nothing here touches a GPU, Blender, a subprocess or the network.
"""

from __future__ import annotations

import io
import json
import logging
import uuid

import pytest
import trimesh
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app import config, ingest
from app.database import SessionLocal, init_db
from app.ingest import IngestError, validate_asset
from app.models import Category, Generator, ModelOutput, Task


def setup_module(_m):
    init_db()


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(200)
SLOW = _settings(25)


def _glb(mesh_or_scene) -> bytes:
    buf = io.BytesIO()
    mesh_or_scene.export(buf, file_type="glb")
    return buf.getvalue()


# Three distinct valid payloads, built once.
PAYLOADS = [_glb(trimesh.creation.box((s, s, s))) for s in (1.0, 2.0, 3.0)]


def _task(db) -> Task:
    cat = Category(slug=f"ip-{uuid.uuid4().hex[:8]}", name="C")
    db.add(cat)
    db.flush()
    t = Task(category_id=cat.id, title=f"ip-{uuid.uuid4().hex[:8]}", prompt="p")
    db.add(t)
    db.commit()
    return t


# ------------------------------------------------------------------ line splitting

_ORDINARY = st.text(
    alphabet=st.characters(
        blacklist_characters="\n\r\x0b\x0c\x1c\x1d\x1e\x85  ",
        blacklist_categories=("Cs",),
    ),
    max_size=12,
)


@FAST
@given(st.lists(_ORDINARY, max_size=8), st.sampled_from(["\n", "\r\n", "\r"]), st.booleans())
def test_text_lines_matches_splitlines_on_real_line_breaks(lines, nl, trailing):
    text = nl.join(lines) + (nl if trailing and lines else "")
    assert ingest._text_lines(text) == text.splitlines()


@FAST
@given(st.text(max_size=60))
def test_text_lines_never_leaves_a_real_break_inside_a_line(text):
    out = ingest._text_lines(text)
    assert all("\n" not in ln and "\r" not in ln for ln in out)
    # Rejoining on \n loses only the original break style, never content.
    assert "".join(out) == text.replace("\r\n", "").replace("\r", "").replace("\n", "")


# ------------------------------------------------------------------ validate_asset

_EXTS = sorted(ingest.ALLOWED_FORMATS) + ["xyz", "", "GLB", "Pdb", "obj", "glb ", ".glb"]


@FAST
@given(st.binary(max_size=300), st.sampled_from(_EXTS))
def test_validate_asset_answers_stats_or_raises_ingesterror(data, ext):
    try:
        stats = validate_asset(data, ext)
    except IngestError:
        return
    assert ext.lower() in ingest.ALLOWED_FORMATS
    assert stats["kind"] in {"mesh", "molecular"}


@FAST
@given(st.text(max_size=8))
def test_an_unsupported_extension_is_always_refused(ext):
    if ext.lower() in ingest.ALLOWED_FORMATS:
        return
    with pytest.raises(IngestError, match="Unsupported format"):
        validate_asset(PAYLOADS[0], ext)


@pytest.mark.parametrize("ext", ["glb", "GLB", "Glb"])
def test_the_extension_is_case_insensitive(ext):
    assert validate_asset(PAYLOADS[0], ext) == {"kind": "mesh", "vertices": 8, "meshes": 1}


def _v2000(n_atoms: int, title: str = "m") -> str:
    atoms = "".join(
        f"{i:10.4f}    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        for i in range(n_atoms)
    )
    return f"{title}\n  prog\n\n{n_atoms:3d}  0  0  0  0  0  0  0  0  0999 V2000\n{atoms}M  END\n"


def _v3000(n_atoms: int) -> str:
    return (
        "m\n  prog\n\n  0  0  0     0  0            999 V3000\n"
        "M  V30 BEGIN CTAB\n"
        f"M  V30 COUNTS {n_atoms} 0 0 0 0\n"
        "M  V30 END CTAB\nM  END\n"
    )


@FAST
@given(
    st.integers(1, 999),
    st.integers(1, 4),
    st.sampled_from(["\n", "\r\n", "\r"]),
    st.sampled_from(["sdf", "mol", "SDF"]),
)
def test_v2000_stats_count_what_was_written(n_atoms, n_mols, nl, ext):
    text = "".join(_v2000(n_atoms) + "$$$$\n" for _ in range(n_mols)).replace("\n", nl)
    stats = validate_asset(text.encode(), ext)
    assert stats == {"kind": "molecular", "atoms": n_atoms, "molecules": n_mols, "subformat": "sdf"}


@FAST
@given(st.integers(1, 10**6), st.sampled_from(["\n", "\r\n"]))
def test_v3000_atoms_come_from_the_counts_record(n_atoms, nl):
    stats = validate_asset(_v3000(n_atoms).replace("\n", nl).encode(), "mol")
    assert stats["atoms"] == n_atoms and stats["molecules"] == 1


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("", "too short"),
        ("a\nb\nc\n", "too short"),
        ("a\nb\nc\n  1  0  0\n", "missing V2000/V3000"),
        ("a\nb\nc\n  0  0  0  0  0  0  0  0  0  0999 V2000\n", "zero atoms"),
        ("a\nb\nc\nabc  0  0  0  0  0  0  0  0  0999 V2000\n", "zero atoms"),
        ("a\nb\nc\n -5  0  0  0  0  0  0  0  0  0999 V2000\n", "zero atoms"),
        ("a\nb\nc\n  0  0  0     0  0            999 V3000\nM  END\n", "zero atoms"),
        ("a\nb\nc\n  0  0  0  999 V3000\nM  V30 COUNTS\n", "zero atoms"),
        ("a\nb\nc\n  0  0  0  999 V3000\nM  V30 COUNTS x 0 0\n", "zero atoms"),
        ("a\nb\nc\n  0  0  0  999 V3000\nM  V30 COUNTS 0 0 0\n", "zero atoms"),
    ],
)
def test_a_malformed_molfile_is_refused_with_a_named_reason(text, says):
    with pytest.raises(IngestError, match=says):
        validate_asset(text.encode(), "sdf")


@FAST
@given(
    st.lists(st.sampled_from(["ATOM", "HETATM", "REMARK", "HEADER", "TER", "END"]), max_size=20),
    st.sampled_from(["\n", "\r\n", "\r"]),
    st.sampled_from(["pdb", "ent", "PDB"]),
)
def test_pdb_atoms_count_atom_and_hetatm_records(records, nl, ext):
    text = nl.join(f"{r:<6}    1  N   ALA A   1       0.0   0.0   0.0" for r in records)
    want = sum(r in ("ATOM", "HETATM") for r in records)
    if want == 0:
        with pytest.raises(IngestError, match="no ATOM/HETATM"):
            validate_asset(text.encode(), ext)
    else:
        assert validate_asset(text.encode(), ext) == {"kind": "molecular", "atoms": want}


@pytest.mark.parametrize("ext", ["cif", "mmcif", "MMCIF"])
def test_mmcif_counts_atom_site_rows(ext):
    text = (
        "data_x\nloop_\n_atom_site.group_PDB\n_atom_site.id\n"
        "ATOM   1 N\nATOM   2 C\nHETATM 3 O\n#\n"
    )
    assert validate_asset(text.encode(), ext) == {"kind": "molecular", "atoms": 3}


def test_mmcif_without_an_atom_site_loop_is_refused():
    with pytest.raises(IngestError, match="_atom_site"):
        validate_asset(b"data_x\n_cell.length_a 1.0\n", "cif")


def test_unparseable_mesh_bytes_name_the_format():
    with pytest.raises(IngestError, match="Could not parse gltf asset"):
        validate_asset(b"{not json", "gltf")


@pytest.mark.parametrize(
    ("loaded", "want"),
    [
        (trimesh.creation.box((1, 1, 1)), {"kind": "mesh", "vertices": 8, "meshes": 1}),
        (trimesh.Trimesh(), None),
        (trimesh.Scene(), None),  # a scene with no geometry in it
        (object(), None),  # a loader result with no vertices at all
    ],
)
def test_a_single_geometry_load_is_counted_or_refused(monkeypatch, loaded, want):
    """trimesh may answer a bare geometry rather than a Scene; it is counted the same way, and
    nothing to draw is refused whichever shape it came in."""
    monkeypatch.setattr(trimesh, "load", lambda *a, **k: loaded)
    # real GLB bytes: validation also reads the glTF JSON itself (its image URIs), not only
    # what trimesh returns
    if want is None:
        with pytest.raises(IngestError, match="zero vertices"):
            validate_asset(PAYLOADS[0], "glb")
    else:
        assert validate_asset(PAYLOADS[0], "glb") == want


def test_the_mesh_vertex_count_sums_every_geometry_in_the_scene():
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box((1, 1, 1)), geom_name="a")
    scene.add_geometry(trimesh.creation.box((2, 2, 2)), geom_name="b")
    assert validate_asset(_glb(scene), "glb") == {"kind": "mesh", "vertices": 16, "meshes": 2}


# ------------------------------------------------------------------ register_output

_META_KEYS = st.sampled_from(
    ["sha256", "kind", "vertices", "meshes", "ingested", "seed", "depiction", "é", ""]
)
_META = st.dictionaries(_META_KEYS, st.one_of(st.integers(), st.text(max_size=5)), max_size=4)


@SLOW
@given(st.lists(st.tuples(st.integers(0, len(PAYLOADS) - 1), _META), min_size=1, max_size=6))
def test_each_distinct_payload_is_stored_once_whatever_the_meta(posts):
    with SessionLocal() as db:
        t = _task(db)
        slug = f"ip-{uuid.uuid4().hex}"
        seen: dict[int, int] = {}
        for idx, meta in posts:
            out, created = ingest.register_output(
                db, t.id, slug, PAYLOADS[idx], meta=meta, paradigm="text_native"
            )
            db.commit()
            assert created == (idx not in seen)
            if idx in seen:
                assert out.id == seen[idx]
            seen[idx] = out.id
            recorded = json.loads(out.meta_json)
            assert recorded["sha256"] == ingest.sha256(PAYLOADS[idx])
            assert recorded["kind"] == "mesh" and recorded["ingested"] is True
        stored = db.query(ModelOutput).filter_by(task_id=t.id).count()
        assert stored == len(seen)


def test_the_same_bytes_under_another_generator_or_task_are_separate_outputs():
    with SessionLocal() as db:
        t1, t2 = _task(db), _task(db)
        a, b = f"ip-{uuid.uuid4().hex}", f"ip-{uuid.uuid4().hex}"
        ids = {
            ingest.register_output(db, t, g, PAYLOADS[0], paradigm="text_native")[0].id
            for t, g in ((t1.id, a), (t1.id, b), (t2.id, a))
        }
        db.commit()
        assert len(ids) == 3


def test_register_output_records_the_documented_fields():
    with SessionLocal() as db:
        t = _task(db)
        slug = f"ip-{uuid.uuid4().hex}"
        out, created = ingest.register_output(
            db,
            t.id,
            slug,
            PAYLOADS[1],
            ext="GLB",
            generator_name="Pretty Name",
            source="procedural:blender",
        )
        db.commit()
        assert created
        assert out.asset_format == "glb" and out.asset_path.endswith(".glb")
        assert out.title == f"{t.title} — Pretty Name"
        assert out.source == "procedural:blender"
        gen = db.get(Generator, out.generator_id)
        assert gen.slug == slug and gen.paradigm == "procedural_expert"


def test_register_output_without_a_source_keeps_the_column_default():
    with SessionLocal() as db:
        t = _task(db)
        out, _ = ingest.register_output(
            db, t.id, f"ip-{uuid.uuid4().hex}", PAYLOADS[2], title="T", paradigm="text_native"
        )
        db.commit()
        db.refresh(out)
        assert out.title == "T" and out.source == "bio3d-arena"


# ------------------------------------------------------------------ upserts + create_task


@SLOW
@given(st.text(min_size=1, max_size=12), st.one_of(st.none(), st.text(max_size=8)))
def test_upsert_category_is_idempotent(slug_tail, name):
    slug = f"ip-{uuid.uuid4().hex[:6]}-{slug_tail}"
    with SessionLocal() as db:
        first = ingest.upsert_category(db, slug, name)
        again = ingest.upsert_category(db, slug)
        assert again.id == first.id
        assert first.name == (name or slug.replace("-", " ").title())
        db.rollback()


def test_upsert_category_renames_only_when_a_name_is_given():
    with SessionLocal() as db:
        slug = f"ip-{uuid.uuid4().hex[:8]}"
        cat = ingest.upsert_category(db, slug, "First")
        assert ingest.upsert_category(db, slug, "").name == "First"
        assert ingest.upsert_category(db, slug, "Second").id == cat.id
        assert cat.name == "Second"
        db.rollback()


@pytest.mark.parametrize(
    ("existing", "passed", "want"),
    [
        (None, "procedural", "procedural"),  # blank is healed
        ("", "procedural", "procedural"),
        ("text_native", "procedural", "text_native"),  # a deliberate paradigm is kept
        ("text_native", None, "text_native"),
        (None, None, None),
    ],
)
def test_upsert_generator_only_heals_a_blank_paradigm(existing, passed, want):
    with SessionLocal() as db:
        slug = f"ip-{uuid.uuid4().hex}"
        db.add(Generator(slug=slug, name="n", kind="model", description="", paradigm=existing))
        db.flush()
        gen = ingest.upsert_generator(db, slug, paradigm=passed)
        assert (gen.paradigm or None) == want  # a NULL and the column's '' are both blank
        db.rollback()


def test_upsert_generator_warns_only_when_creating_off_roster(caplog, monkeypatch):
    monkeypatch.setattr(config, "ARENA_VOTE_PARADIGMS", {"procedural"})
    with SessionLocal() as db, caplog.at_level(logging.WARNING, logger="app.ingest"):
        slug = f"ip-{uuid.uuid4().hex}"
        ingest.upsert_generator(db, slug)
        ingest.upsert_generator(db, slug)  # existing row: no second warning
        ingest.upsert_generator(db, f"ip-{uuid.uuid4().hex}", paradigm="procedural")
        assert [r.getMessage().count(slug) for r in caplog.records] == [1]
        db.rollback()


def test_create_task_needs_an_existing_category():
    with SessionLocal() as db:
        with pytest.raises(IngestError, match="Unknown category 'ip-missing'"):
            ingest.create_task(db, "ip-missing", "t", "p")
        slug = f"ip-{uuid.uuid4().hex[:8]}"
        cat = ingest.upsert_category(db, slug)
        task = ingest.create_task(db, slug, "Title", "Prompt", "note")
        assert task.category_id == cat.id and task.criteria_note == "note"
        assert db.execute(select(Task).where(Task.id == task.id)).scalars().one() is task
        db.rollback()
