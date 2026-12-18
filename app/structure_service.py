"""DB wiring for the Mode-B organ-structure fidelity axis (botanical_organ_fidelity_v1).

The structure-known counterpart to recon_service (which scores recon *appearance* vs GT). For
each STRUCTURE-KNOWN (procedural) ModelOutput that carries a declared organ record, POST the
record to AgriGen's /score_structure and upsert an OrganMetric row (one per output). Recon/
scan/found/volumetric outputs are N/A — no declared structure — and get no row (rendered "—").

Mirrors recon_service's concurrency discipline: the (multi-second) scorer HTTP round-trip runs
FIRST with read-only DB access; the OrganMetric write holds the SQLite write lock only for the
millisecond field-mapping + flush, never across the network call. Best-effort: a scorer/IO
failure, or a card that does not match the contract, stores status='error' on that output's row
and never raises (so a batch never aborts on one output). The one exception is ScoringDisabled:
scoring switched off is the instance's state, not any output's failure, so it is raised and no
row is touched (rescore_all reports it instead of overwriting promoted scores).
"""

from __future__ import annotations

import json
import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import config
from .models import ModelOutput, OrganMetric
from .recon_client import ScorerError, score_structure
from .sourcing import source_class
from .storage import get_storage
from .structure_records import VARIANT_SPECIES, load_sidecar, seed_record_for_species

MESH_FORMATS = {"glb", "gltf"}

logger = logging.getLogger(__name__)


class ScoringDisabled(RuntimeError):
    """Raised by the default scorer when SCORING_ENABLED is False (public instance)."""


# OrganMetric.species_slug is a VARCHAR(64). SQLite ignores the width; Postgres refuses a longer
# value at the flush, which is outside any output's error handling.
_SLUG_WIDTH = OrganMetric.__table__.c.species_slug.type.length


def _slug(species: str) -> str:
    """Canonical species slug — 'Zea mays' and 'zea_mays' both → 'zea_mays' (mirrors the
    AgriGen-side slugifier; the endpoint slugifies too, this keeps our stored slug consistent)."""
    return species.strip().lower().replace(" ", "_")


def resolve_record(db: Session, output: ModelOutput) -> tuple[dict | None, str]:
    """The declared organ record (a /score_structure request body) for a structure-known output,
    plus the resolved species slug. Returns (None, "") when no record is declared.

    Source priority (§ contract): a ``…__structure.json`` sidecar next to the GLB (verbatim) →
    else a seed-PD record keyed by the species slug resolved from the output's recon Task
    (ReconTask.species_slug) → else from the procedural generator's meta_json 'variant'."""
    storage = get_storage()
    sidecar = load_sidecar(storage, output.asset_path)
    if sidecar is not None:
        species = sidecar.get("species")
        # The species becomes the stored slug: str() of a null or a list stored "none" or
        # "['zea_mays']" and posted the record on regardless.
        if not isinstance(species, str) or not species.strip():
            raise ValueError(
                f"output {output.id}: structure sidecar species is not a name ({species!r})"
            )
        slug = _slug(species)
        if len(slug) > _SLUG_WIDTH:
            raise ValueError(
                f"output {output.id}: structure sidecar species is longer than the slug column "
                f"({len(slug)} > {_SLUG_WIDTH})"
            )
        return sidecar, slug

    # Resolve species: prefer the recon Task's GT-bundle slug (authoritative), else the
    # procedural generator's declared variant.
    from .recon_service import species_slug_for_task

    slug = species_slug_for_task(db, output.task_id)
    if not slug:
        # Read as "no variant", an unparseable meta_json made the output silently N/A here.
        try:
            meta = json.loads(output.meta_json or "{}")
        except ValueError as e:
            raise ValueError(f"output {output.id}: meta_json is not valid JSON ({e})") from e
        # "null", "[]" and the like parse, then `.get` raised an AttributeError naming nothing.
        if not isinstance(meta, dict):
            raise ValueError(
                f"output {output.id}: meta_json is a {type(meta).__name__}, not an object"
            )
        variant = meta.get("variant")
        if isinstance(variant, (list, dict)):  # unhashable: VARIANT_SPECIES.get raised TypeError
            raise ValueError(
                f"output {output.id}: meta_json variant is a {type(variant).__name__}, not a name"
            )
        slug = VARIANT_SPECIES.get(variant) if variant else None
    record = seed_record_for_species(slug)
    return record, (slug or "")


def _default_scorer(record: dict) -> dict:
    """Live /score_structure call. Injectable so tests run without the microservice."""
    if not config.SCORING_ENABLED:
        raise ScoringDisabled("scoring disabled on this instance (empty RECON_SCORER_URL)")
    return score_structure(record, base_url=config.RECON_SCORER_URL)


def _get_or_create(db: Session, output_id: int) -> OrganMetric:
    m = db.execute(select(OrganMetric).where(OrganMetric.output_id == output_id)).scalars().first()
    if m is None:
        m = OrganMetric(output_id=output_id)
        db.add(m)
        db.flush()
    return m


# OrganMetric.n_attributes is `Integer`, which Postgres compiles to a 4-byte INTEGER (SQLite
# stores any int, so a test database cannot show it); a larger count fails the flush, which is
# outside any output's error handling.
_MAX_COUNT = 2**31 - 1


def _parse_card(card) -> dict:
    """Validate a /score_structure card and return the OrganMetric fields it maps to, or raise
    ValueError naming the field that breaks the contract. Nothing is written to the row until the
    whole card has passed, so a card that fails half way leaves no field of it behind."""
    if not isinstance(card, dict):
        raise ValueError(f"structure scorer card is not an object ({type(card).__name__})")
    fidelity = card.get("botanical_fidelity")
    note = card.get("note")
    if fidelity is None:
        if not note:
            # Not an honest N/A: that is a null fidelity WITH a note. A card with neither is
            # an error body or a changed schema, and storing it as no_reference showed "—".
            raise ValueError(
                f"structure scorer card has neither botanical_fidelity nor a note "
                f"(keys: {sorted(card)})"
            )
    # The chained comparison is False for NaN and both infinities, and (unlike math.isfinite)
    # does not overflow on an integer too large for a float.
    elif (
        isinstance(fidelity, bool)
        or not isinstance(fidelity, (int, float))
        or not 0.0 <= fidelity <= 1.0
    ):
        raise ValueError(
            f"structure scorer botanical_fidelity is not a number in [0, 1] ({fidelity!r})"
        )
    n = card.get("n_attributes")
    if n is None:
        n = 0
    if isinstance(n, float) and n.is_integer():
        n = int(n)
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= _MAX_COUNT:
        raise ValueError(f"structure scorer n_attributes is not a count ({n!r})")
    attributes = card.get("attributes")
    if attributes is None:
        attributes = {}
    if not isinstance(attributes, dict):
        # The board template iterates organ_attributes.items(); a list here 500'd /benchmark.
        raise ValueError(
            f"structure scorer attributes is not an object ({type(attributes).__name__})"
        )
    species = card.get("species")
    if species is not None and not isinstance(species, str):
        raise ValueError(f"structure scorer species is not a name ({species!r})")
    if species and len(species) > _SLUG_WIDTH:
        # Stored as species_slug as it is (an empty echo falls back to the resolved slug).
        raise ValueError(
            f"structure scorer species is longer than its column ({len(species)} > {_SLUG_WIDTH})"
        )
    return {
        "botanical_fidelity": None if fidelity is None else float(fidelity),
        "n_attributes": n,
        "attributes": json.dumps(attributes),
        "note": str(note or ""),
        # A 200 with a null fidelity + note = the species has no botanical reference (honest
        # N/A); an honest 0.0 structural gap is 'scored' (a valid finding).
        "status": "no_reference" if fidelity is None else "scored",
        "species": species,
    }


def _store_error(m: OrganMetric, detail: str) -> None:
    """Mark the row as this run's error. Every result field is reset: the row may hold an
    earlier run's score, and the difficulty scorecard reads botanical_fidelity without status."""
    m.status = "error"
    m.detail = detail
    m.botanical_fidelity = None
    m.n_attributes = 0
    m.attributes = "{}"
    m.note = ""


def score_and_store(
    db: Session, output: ModelOutput, *, scorer=_default_scorer
) -> OrganMetric | None:
    """Score one structure-known output's organ record → upsert its OrganMetric (best-effort).

    Returns None (and writes NO row) for outputs that are N/A on this axis: non-procedural
    source-classes (recon/scan/found/volumetric), or procedural outputs with no declared
    organ record (un-covered species, no sidecar). That NULL renders "—" on the board.

    Raises ScoringDisabled, writing nothing, when the scorer refuses because scoring is off.
    """
    if source_class(output.source) != "procedural":
        return None  # N/A: no declared organ structure (do NOT extract from mesh)

    # read-only; no write lock held. A failure here (a corrupt meta_json, a sidecar the storage
    # cannot read) is THIS output's, so it is recorded on its row like a scorer failure: raising
    # out of here aborted rescore_all for every output after it and 500'd /admin/rescore.
    try:
        record, slug = resolve_record(db, output)
    except Exception as e:  # noqa: BLE001 — recorded per output below, logged at ERROR
        logger.error("organ record for output %s unresolvable: %s", output.id, e, exc_info=True)
        m = _get_or_create(db, output.id)
        prefix = f"output {output.id}:"
        # startswith, not `in`: output 1's detail must not pass for named by "output 12: ...".
        _store_error(m, str(e) if str(e).startswith(prefix) else f"{prefix} {e}")
        m.species_slug = ""
        db.flush()
        return m
    if record is None:
        return None  # structure-known source but no declared record yet → "—"

    card = None
    scorer_err: str | None = None
    try:
        card = scorer(record)
    except ScoringDisabled:
        raise  # the instance's state, not this output's failure: leave its row alone
    except ScorerError as e:
        scorer_err = str(e)
    except Exception as e:  # noqa: BLE001 — best-effort; capture and continue the batch
        scorer_err = str(e)
    fields: dict | None = None
    if scorer_err is None:
        if card is None:
            scorer_err = "structure scorer returned no card"
        else:
            try:
                fields = _parse_card(card)
            except ValueError as e:
                scorer_err = str(e)

    # --- write phase: short-lived lock only ---
    m = _get_or_create(db, output.id)
    m.species_slug = slug
    if fields is None:
        _store_error(m, scorer_err or "structure scorer returned no card")
        db.flush()
        return m
    m.botanical_fidelity = fields["botanical_fidelity"]
    m.n_attributes = fields["n_attributes"]
    m.attributes = fields["attributes"]
    m.note = fields["note"]
    m.status = fields["status"]
    # The endpoint echoes the resolved slug; prefer it (handles binomial sidecar species).
    m.species_slug = str(fields["species"] or slug)
    m.detail = ""
    db.flush()
    return m


def rescore_all(db: Session, *, scorer=_default_scorer) -> dict:
    """Batch: (re)score every structure-known output's organ fidelity. Commits per-output so a
    concurrent arena request never waits on the whole run (the write lock is held for a single
    output's write, not the run).

    When the scorer refuses because scoring is off (the public instance, whose scores are
    promoted, never recomputed) the run stops at the first output it would have scored, no
    score is overwritten, and the tally carries a "disabled" key with the reason. (Recording the
    refusal as each output's error would overwrite every promoted score with status="error".)"""
    outs = db.execute(select(ModelOutput).where(ModelOutput.is_gold.is_(False))).scalars().all()
    scored = errors = skipped = 0
    for o in outs:
        if (o.asset_format or "").lower() not in MESH_FORMATS:
            skipped += 1
            continue
        try:
            m = score_and_store(db, o, scorer=scorer)
        except ScoringDisabled as e:
            # Raised before this output's write phase, so there is nothing of it to undo.
            return {
                "outputs": len(outs),
                "scored": scored,
                "errors": errors,
                "skipped": skipped,
                "disabled": str(e),
            }
        if m is None:
            skipped += 1  # N/A axis (non-procedural or no declared record)
            continue
        if m.status == "error":
            errors += 1
        else:
            scored += 1  # 'scored' or 'no_reference' — both are successful service answers
        db.commit()
    return {"outputs": len(outs), "scored": scored, "errors": errors, "skipped": skipped}
