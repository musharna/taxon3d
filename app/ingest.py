"""Programmatic ingestion — register generator outputs (3D assets) into the arena.

The bridge from "demo blobs" to real content: a generator pipeline bakes its
output to a GLB and POSTs it here. Assets are validated (must parse + have
geometry), deduplicated by content hash within a (task, generator), and stored
with free-form provenance in `meta_json`.

Pure helpers over a Session — the FastAPI routes are thin wrappers.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import uuid
from pathlib import Path

from sqlalchemy import BigInteger, Integer, SmallInteger, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import config, gltf_shape, mesh_compress, paradigms
from .models import Category, Generator, ModelOutput, Task
from .storage import get_storage

logger = logging.getLogger(__name__)

MESH_FORMATS = {"glb", "gltf"}  # rendered by <model-viewer>
PDB_FORMATS = {"pdb", "cif", "mmcif", "ent"}  # rendered by 3Dmol.js (atomic coords)
SDF_FORMATS = {"sdf", "mol"}  # rendered by 3Dmol.js (connection-table molfiles)
MOLECULAR_FORMATS = PDB_FORMATS | SDF_FORMATS
ALLOWED_FORMATS = MESH_FORMATS | MOLECULAR_FORMATS

# MOL/SDF/PDB/mmCIF are line-oriented on \n, \r\n and \r, which is what 3Dmol.js splits on.
# str.splitlines() also breaks on \x0b, \x0c, \x1c-\x1e, \x85, U+2028 and U+2029, which a
# free-text title or REMARK line may hold.
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


class IngestError(ValueError):
    """Raised for client errors (bad format, unparseable asset, missing task)."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _integer_bits(dialect: str, column_type) -> int:
    """How many bits a signed integer column of `column_type` holds on `dialect`.

    SQLite stores every INTEGER value as a 64-bit signed integer, whatever width was declared.
    Elsewhere the declared type sets it: Postgres and MySQL compile `Integer` to a 32-bit
    INTEGER, `BigInteger` to BIGINT and `SmallInteger` to SMALLINT.
    """
    if dialect == "sqlite" or isinstance(column_type, BigInteger):
        return 64
    if isinstance(column_type, SmallInteger):
        return 16
    if isinstance(column_type, Integer):
        return 32
    raise TypeError(f"{column_type!r} is not an integer column type")


def _id_fits(db: Session, column, value: int) -> bool:
    """Whether `value` is an id `column` can hold on the database `db` is bound to.

    An id outside the column's range names no row, but the database does not say so: SQLite's
    driver raises OverflowError past 64 bits and Postgres raises "integer out of range" past 32
    (and aborts the transaction). Asking the database is therefore not how such an id is found
    to be unknown."""
    bits = _integer_bits(db.get_bind(clause=column.table).dialect.name, column.type)
    return -(2 ** (bits - 1)) <= value < 2 ** (bits - 1)


def _text_lines(text: str) -> list[str]:
    """`text` split on real line breaks only; otherwise the same list as str.splitlines()."""
    lines = _LINE_BREAK.split(text)
    if lines[-1] == "":  # a trailing break ends the last line; it does not start a new one
        lines.pop()
    return lines


def validate_asset(data: bytes, ext: str) -> dict:
    """Validate an asset by format family and return provenance stats.

    Meshes (GLB/GLTF) must load with geometry; PDB/mmCIF must contain atom
    records; SDF/MOL must have a V2000/V3000 counts line with ≥1 atom. Raises
    IngestError on unknown/unparseable/empty assets.
    """
    ext = ext.lower()
    if ext in MESH_FORMATS:
        return _validate_mesh(data, ext)
    if ext in SDF_FORMATS:
        return _validate_sdf(data, ext)
    if ext in PDB_FORMATS:
        return _validate_molecular(data, ext)
    raise IngestError(f"Unsupported format '{ext}'. Arena renders {sorted(ALLOWED_FORMATS)}.")


# Backwards-compatible alias.


def _validate_mesh(data: bytes, ext: str) -> dict:
    import trimesh  # local import: heavy, not needed for most routes

    try:
        loaded = trimesh.load(io.BytesIO(data), file_type=ext)
    except Exception as exc:  # noqa: BLE001 — surface the real parse error to the client
        raise IngestError(f"Could not parse {ext} asset: {exc}") from exc

    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        vtx = int(sum(len(g.vertices) for g in geoms))
        n_meshes = len(geoms)
    else:
        vtx = int(len(getattr(loaded, "vertices", [])))
        n_meshes = 1
    if vtx == 0:
        raise IngestError("Asset has no geometry (zero vertices).")
    # trimesh only tries each image URI and drops a texture it cannot resolve, so a file that
    # loads can still name an image outside itself, which every viewer's browser then fetches.
    # An image must live inside the asset: a bufferView or a data: URI.
    try:
        doc = (
            mesh_compress.glb_json(data) if ext == "glb" else gltf_shape.document(json.loads(data))
        )
        images = gltf_shape.items(doc, "images", dict, "glTF")
    except (ValueError, RecursionError) as exc:
        raise IngestError(f"Could not parse {ext} asset: {exc}") from exc
    for i, image in enumerate(images):
        uri = image.get("uri")
        if uri is not None and not (isinstance(uri, str) and uri[:5].lower() == "data:"):
            raise IngestError(
                f"glTF images[{i}] points outside the asset; embed it (bufferView or data: URI)."
            )
    return {"kind": "mesh", "vertices": vtx, "meshes": n_meshes}


def _validate_molecular(data: bytes, ext: str) -> dict:
    try:
        text = data.decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        raise IngestError(f"Could not decode {ext} text: {exc}") from exc

    if ext in ("pdb", "ent"):
        atoms = sum(1 for line in _text_lines(text) if line.startswith(("ATOM", "HETATM")))
        if atoms == 0:
            raise IngestError("PDB has no ATOM/HETATM records.")
        return {"kind": "molecular", "atoms": atoms}

    # mmCIF / CIF
    if "_atom_site" not in text:
        raise IngestError("mmCIF/CIF missing the _atom_site loop (no atoms).")
    atoms = sum(1 for line in _text_lines(text) if line.startswith(("ATOM ", "HETATM")))
    if atoms == 0:
        raise IngestError("mmCIF/CIF _atom_site loop has no ATOM/HETATM rows.")
    return {"kind": "molecular", "atoms": atoms}


def _validate_sdf(data: bytes, ext: str) -> dict:
    """Validate an MDL MOL/SDF connection-table file (V2000 or V3000)."""
    text = data.decode("utf-8", errors="replace")
    lines = _text_lines(text)
    # MOL/SDF layout: 3 header lines, then the counts line.
    if len(lines) < 4:
        raise IngestError("SDF/MOL too short — missing the counts line.")
    counts = lines[3]
    if "V2000" not in counts and "V3000" not in counts:
        raise IngestError("SDF/MOL counts line missing V2000/V3000 tag.")
    n_atoms = 0
    if "V3000" in counts:
        for ln in lines:
            if ln.strip().startswith("M  V30 COUNTS"):
                try:
                    n_atoms = int(ln.split()[3])
                except (IndexError, ValueError):
                    n_atoms = 0
                break
    else:  # V2000 packs atom count in the first 3 columns of the counts line
        try:
            n_atoms = int(counts[:3])
        except ValueError:
            n_atoms = 0
    if n_atoms <= 0:
        raise IngestError("SDF/MOL has zero atoms.")
    n_mols = text.count("$$$$") or 1
    return {"kind": "molecular", "atoms": n_atoms, "molecules": n_mols, "subformat": "sdf"}


def upsert_category(
    db: Session, slug: str, name: str | None = None, description: str = ""
) -> Category:
    cat = db.execute(select(Category).where(Category.slug == slug)).scalars().first()
    if cat is None:
        cat = Category(
            slug=slug, name=name or slug.replace("-", " ").title(), description=description
        )
        db.add(cat)
        db.flush()
    elif name:
        cat.name = name
    return cat


def upsert_generator(
    db: Session,
    slug: str,
    name: str | None = None,
    kind: str = "model",
    description: str = "",
    paradigm: str | None = None,
) -> Generator:
    """Fetch or create a generator.

    `paradigm` is load-bearing, not decorative: the arena vote pool is an allowlist over
    paradigms (config.ARENA_VOTE_PARADIGMS) and a NULL paradigm is off-roster, so a generator
    created without one is ingested, displayed, and then never served for voting. That is a
    silent dead end, so it warns rather than passing quietly.

    A pre-existing row with a blank paradigm is healed here, matching what
    commission.get_or_create_generator and agentic already do. Without that, warning at
    creation time is useless to every generator that predates its caller learning the
    paradigm: the row is already there, so the warning never fires again and the row stays
    off-roster forever. A row that already carries a deliberate, non-blank paradigm is left
    alone.

    A concurrent request can create the same slug between the read and the insert here (two
    moderators approving submissions under one new slug), and `slug` is UNIQUE. A plain ORM
    flush raised IntegrityError into the caller, which no route answers, so it was a 500. Now the
    request that loses reads back and uses the row the other one committed, without renaming it
    (see `_insert_generator`).
    """

    def _by_slug() -> Generator | None:
        return db.execute(select(Generator).where(Generator.slug == slug)).scalars().first()

    gen = _by_slug()
    if gen is None:
        db.flush()  # the caller's pending writes go first, never inside the conflict handling
        row = Generator(
            slug=slug,
            name=name or slug,
            kind=kind,
            description=description,
            is_anonymous=True,
            # Omitted, not NULL, when unknown: the column is NOT NULL with a "" default.
            **({"paradigm": paradigm} if paradigm else {}),
        )
        if _insert_generator(db, row):
            gen = _by_slug()
            if not paradigm and config.ARENA_VOTE_PARADIGMS:
                logger.warning(
                    "generator %r created with no paradigm — it is OFF the arena vote roster "
                    "(config.ARENA_VOTE_PARADIGMS=%s) and will never be served for voting. "
                    "Pass paradigm= to make it votable.",
                    slug,
                    sorted(config.ARENA_VOTE_PARADIGMS),
                )
            return gen
        gen = _committed_generator(db, slug)
        name = None  # a concurrent request created and named it; this call did not
    if name:
        gen.name = name
    if paradigm and not gen.paradigm:
        gen.paradigm = paradigm
    return gen


def _insert_ignores_conflict(dialect: str) -> bool:
    """Whether `_insert_generator` uses SQLite's INSERT ... ON CONFLICT DO NOTHING."""
    return dialect == "sqlite"


def _insert_generator(db: Session, row: Generator) -> bool:
    """Insert `row` unless its slug already exists. True when this call created it.

    Every other dialect (Postgres, MySQL, ...) gets the portable form: the ORM insert inside a
    SAVEPOINT, so losing the UNIQUE race costs only the savepoint and the caller's transaction
    survives, as in `integrity.get_or_create_session`. SQLite cannot use that: through pysqlite
    a released outermost SAVEPOINT commits, so the row would be kept even when the caller then
    rolls back. There ON CONFLICT DO NOTHING keeps the insert in the caller's transaction."""
    if _insert_ignores_conflict(db.get_bind().dialect.name):
        values = {c.key: getattr(row, c.key) for c in Generator.__table__.c if c.key != "id"}
        values = {k: v for k, v in values.items() if v is not None}  # unset: column default
        stmt = (
            sqlite_insert(Generator)
            .values(**values)
            .on_conflict_do_nothing(index_elements=[Generator.slug])
        )
        return db.execute(stmt).rowcount == 1
    try:
        with db.begin_nested():
            db.add(row)
    except IntegrityError:
        if _committed_generator(db, row.slug) is None:
            raise  # the conflict was not this slug after all
        return False
    return True


def _committed_generator(db: Session, slug: str) -> Generator | None:
    """The generator a concurrent transaction committed under `slug`, read after losing the race.

    A locking read (FOR SHARE; LOCK IN SHARE MODE on MySQL), not a plain SELECT: under MySQL's
    default REPEATABLE READ a plain read answers from the snapshot this transaction's first read
    took, before the winner committed, so it would find no row and the conflict would surface as
    an IntegrityError again. A locking read sees the latest committed row. Postgres (READ
    COMMITTED) would see it either way; SQLite renders no lock clause."""
    stmt = select(Generator).where(Generator.slug == slug).with_for_update(read=True)
    return db.execute(stmt).scalars().first()


def create_task(
    db: Session, category_slug: str, title: str, prompt: str, criteria_note: str = ""
) -> Task:
    cat = db.execute(select(Category).where(Category.slug == category_slug)).scalars().first()
    if cat is None:
        raise IngestError(f"Unknown category '{category_slug}'. Create it first.")
    task = Task(category_id=cat.id, title=title, prompt=prompt, criteria_note=criteria_note)
    db.add(task)
    db.flush()
    return task


def register_output(
    db: Session,
    task_id: int,
    generator_slug: str,
    data: bytes,
    ext: str = "glb",
    title: str = "",
    meta: dict | None = None,
    generator_name: str | None = None,
    paradigm: str | None = None,
    source: str | None = None,
) -> tuple[ModelOutput, bool]:
    """Validate + store a generator's 3D asset for a task. Returns (output, created).

    Idempotent within a (task, generator): re-posting identical bytes returns the
    existing output instead of duplicating it.

    `source` is the provenance prefix this asset arrived by ("procedural:blender",
    "api:text:meshy", "found:sketchfab", …). Pass it here rather than assigning
    `out.source` after the call: paradigms.classify_paradigm keys off exactly these
    prefixes, so setting it afterwards means the generator is created, classified as
    nothing, and left off the arena vote roster until somebody remembers to run
    backfill_paradigms.

    `paradigm` is the override for when the caller knows better than the classifier —
    a slug the rules cannot resolve, or a deliberate re-tag. Prefer `source`: the
    classifier is the single place these rules live, and a paradigm hardcoded at each
    call site is that table copied N times, drifting independently.

    Neither is defaulted. This is the generic registration path — a recon bake-off, a
    text-to-3D run and a procedural sweep all arrive here, and guessing one for all of
    them is how the wrong board gets populated silently.
    """
    task = db.get(Task, task_id) if _id_fits(db, Task.__table__.c.id, task_id) else None
    if task is None:
        raise IngestError(f"Unknown task_id {task_id}.")
    # Validate before the generator upsert: that upsert flushes a new row (or renames an
    # existing one) into the caller's session, so a rejected asset would otherwise leave a
    # phantom generator behind for any batch that skips bad items and commits at the end.
    stats = validate_asset(data, ext)
    digest = sha256(data)
    if paradigm is None:
        # The canonical rules, not a local copy of them — and attempted for EVERY caller,
        # not only those that pass a source. classify_paradigm resolves a good share of
        # slugs on keyword rules alone ("lpy", "infinigen", "helios", "sketchfab",
        # "trellis", "recon", "scan", …), so the ~19 existing call sites that state
        # nothing get classified without being touched. A source, when given, is stronger:
        # its prefix rules take priority and catch what the slug cannot.
        #
        # Returns None when nothing matches, which leaves the generator blank exactly as
        # before. Unclassifiable is not the same as wrong: backfill_paradigms still covers
        # those, and guessing here is how the wrong board gets populated silently.
        paradigm = paradigms.classify_paradigm(
            generator_slug, "model", {source} if source else set()
        )
    gen = upsert_generator(db, generator_slug, name=generator_name, paradigm=paradigm)

    # Dedup: same content for the same (task, generator) → return existing.
    existing = (
        db.execute(
            select(ModelOutput).where(
                ModelOutput.task_id == task_id, ModelOutput.generator_id == gen.id
            )
        )
        .scalars()
        .all()
    )
    for out in existing:
        # meta_json is NOT NULL and always written by json.dumps, so a parse failure is a
        # corrupt row. Skipping it would store and register these bytes a second time.
        # TypeError: a NULL meta_json (json.loads(None)), which gets the same named error.
        try:
            recorded = json.loads(out.meta_json)
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"output {out.id}: meta_json is not valid JSON ({e}), so it cannot be checked "
                f"for a duplicate of these bytes (sha256 {digest}); repair the row and retry"
            ) from e
        if not isinstance(recorded, dict):
            raise ValueError(
                f"output {out.id}: meta_json is a {type(recorded).__name__}, not an object, so "
                f"it cannot be checked for a duplicate of these bytes (sha256 {digest}); "
                "repair the row and retry"
            )
        if recorded.get("sha256") == digest:
            return out, False

    # Caller keys first, server-computed ones last: "sha256" is the dedup key read above, so a
    # caller meta that restated it would make identical bytes register again. Serialized before
    # the write so a meta json cannot encode fails with nothing stored.
    provenance = {**(meta or {}), "sha256": digest, "ingested": True, **stats}
    meta_json = json.dumps(provenance)
    rel = str(Path("uploads") / f"{uuid.uuid4().hex}.{ext.lower()}").replace("\\", "/")
    get_storage().save(rel, data)

    output = ModelOutput(
        task_id=task_id,
        generator_id=gen.id,
        title=title or f"{task.title} — {gen.name}",
        asset_path=str(rel).replace("\\", "/"),
        asset_format=ext.lower(),
        meta_json=meta_json,
        # Omitted rather than passed as None so the column default ("bio3d-arena") still
        # applies for callers that do not state a source.
        **({"source": source} if source else {}),
    )
    db.add(output)
    db.flush()
    # Structural admissibility verdict so new assets are gated from first appearance. A bad asset
    # is recorded as a reject inside evaluate_outputs and never raises. Anything that does raise
    # is the hook itself failing, and it propagates: an output left with no verdict is kept from
    # every voter by the fail-closed gate, which looks like success to whoever ingested it.
    from . import structural

    with db.begin_nested():
        structural.evaluate_outputs(db, [output.id])
    return output, True
