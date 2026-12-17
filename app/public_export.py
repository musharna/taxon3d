"""Curated promotion boundary for the public instance (SP1).

Resolves the exact row-id sets that may be published, and enforces the license gate.
Pure DB reads; no filesystem, no serialization (that's scripts/export_public.py).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

# Defined in app.licensing (one allowlist for outputs AND reference photos); imported here rather
# than re-declared, and still importable from this module, which was its home.
from .licensing import REDISTRIBUTABLE_LICENSES
from .models import Generator, GoldPair, ModelOutput, Task

logger = logging.getLogger(__name__)

# Generators never promoted to the public instance, regardless of the curator's --generators
# allowlist. Demeter + Helios are internal procedural_expert testers (agrigen) whose outputs are
# inconsistent on the public arena (some render untextured/colorless); kept internal-only. A
# deny-list here makes the exclusion durable — an operator can't accidentally publish them.
PUBLIC_EXCLUDED_GENERATORS = frozenset({"agrigen", "demeter", "helios"})


# Sources never promoted to a public bundle, in EITHER posture (checked before the posture
# predicate). found:xfrog = licensed commercial botanical assets; frontier:partcrafter is a
# frontier: commercial model that would otherwise survive the display posture — both are
# internal-data-only (see config.APP_HIDDEN_SOURCES, which hides them from the app UI too).
HARD_EXCLUDE_SOURCES = frozenset(
    {"found:xfrog", "frontier:partcrafter", "procedural:demeter", "procedural:agrigen"}
)
_COMMERCIAL_MODEL_PREFIXES = ("api:", "recon:", "frontier:")

# Sources our OWN pipeline produces. Ownership is a property of the harness that made the
# artifact, not a permission someone granted us — so our own work has no third-party license
# string to carry, and a NULL license on these rows is correct rather than a gap.
#
# This set exists because ownership used to be spelled as the single literal
# `source == "bio3d-arena"` in three separate places, while our generators actually write
# `commissioned` / `agentic:<model>` / `procedural:<gen>`. Equally-ours work therefore missed
# the exemption and was gated as if it were an unlicensed third-party asset (441 outputs).
# Adding a source here is the ONE place that decision now lives.
#
# Orthogonal to exclusion: `procedural:demeter` / `procedural:agrigen` are also ours, and are
# kept out of public bundles by HARD_EXCLUDE_SOURCES for quality reasons — not rights ones.
_OWN_OUTPUT_SOURCES = frozenset({"bio3d-arena", "commissioned"})
_OWN_OUTPUT_PREFIXES = ("agentic:", "procedural:")


def is_commercial_model(source: str | None) -> bool:
    return (source or "").startswith(_COMMERCIAL_MODEL_PREFIXES)


def is_own_output(source: str | None) -> bool:
    """True iff WE produced this artifact, so no redistribution license is required for it.

    Covers every generation harness we run: the legacy `bio3d-arena` label, LLM code-gen
    (`commissioned`), the render-critique-revise loop (`agentic:<model>`), and our authored
    L-systems (`procedural:<gen>`). Third-party assets (objaverse, crops3d, sketchfab, …) and
    commercial model APIs (`api:`/`recon:`/`frontier:`) are NOT ours and stay gated."""
    s = source or ""
    return s in _OWN_OUTPUT_SOURCES or s.startswith(_OWN_OUTPUT_PREFIXES)


def _gold_twins(db: Session, o: ModelOutput) -> list[ModelOutput]:
    """Every non-gold ModelOutput sharing a gold output's asset_path, lowest id first.

    ORDERED, and ALL of them: the gold row ships those bytes, and each twin is a claim about
    whose bytes they are. An unordered `.first()` let the row order the engine happened to
    return decide which claim gated the gold row."""
    return list(
        db.execute(
            select(ModelOutput)
            .where(ModelOutput.asset_path == o.asset_path, ModelOutput.is_gold.is_(False))
            .order_by(ModelOutput.id)
        ).scalars()
    )


def _byte_owners(db: Session, o: ModelOutput) -> list[ModelOutput]:
    """The rows whose provenance gates `o`'s bytes: a gold output's non-gold twins when it has
    any, else `o` itself (a non-gold output, or a gold decoy that aliases nothing)."""
    return (_gold_twins(db, o) if o.is_gold else []) or [o]


def effective_provenance(db: Session, o: ModelOutput) -> tuple[str | None, str | None]:
    """True (source, license) for gating: for a gold output, that of the non-gold
    ModelOutput sharing its asset_path (the real asset it silently aliases) if one
    exists, else its own; for a non-gold output, always its own.

    When several non-gold rows share the path, this is the lowest-id one's; the posture
    filter gates a gold row on every one of them (see filter_gold_for_posture)."""
    owner = _byte_owners(db, o)[0]
    return owner.source, owner.license


_POSTURES = frozenset({"redistribute", "display"})


def _check_posture(posture: str) -> None:
    # Up front, not in the per-output branch: there it ran only for a candidate that survived
    # the gated/hard-exclude skips, so an empty or fully filtered set accepted any posture.
    if posture not in _POSTURES:
        raise ValueError(f"unknown posture {posture!r}")


def _passes_posture(source: str | None, license_: str | None, posture: str) -> bool:
    """The one posture predicate for outputs AND gold rows. redistribute = strict
    redistributable, no commercial-model. display = redistributable OR commercial-model recon.
    Hard-excluded sources fail both."""
    from .licensing import normalize_license

    if source in HARD_EXCLUDE_SOURCES:
        return False
    redistributable = is_own_output(source) or (
        normalize_license(license_) in REDISTRIBUTABLE_LICENSES
    )
    if posture == "redistribute":
        return redistributable and not is_commercial_model(source)
    return redistributable or is_commercial_model(source)


class LicenseError(RuntimeError):
    def __init__(self, output_id: int, license_: str | None):
        self.output_id = output_id
        self.license = license_
        super().__init__(f"output {output_id}: non-redistributable license {license_!r}")


@dataclass
class IncludeSet:
    generator_ids: set[int] = field(default_factory=set)
    task_ids: set[int] = field(default_factory=set)
    output_ids: set[int] = field(default_factory=set)
    gold_output_ids: set[int] = field(default_factory=set)


def resolve_include_ids(
    db: Session, *, task_titles: list[str], generator_slugs: list[str]
) -> IncludeSet:
    from .service import app_hidden_generator_ids

    inc = IncludeSet()
    # Anything hidden from the app UI everywhere (internal-only — retrieval + procedural_expert
    # paradigms, xfrog/partcrafter sources, AgriGen testers, the pruned self-hosted recon dups)
    # must never enter the public redistribute dataset either, regardless of the curator allowlist.
    hidden = app_hidden_generator_ids(db)
    allowed = [s for s in generator_slugs if s not in PUBLIC_EXCLUDED_GENERATORS]
    inc.generator_ids = {
        g.id
        for g in db.execute(select(Generator).where(Generator.slug.in_(allowed))).scalars()
        if g.slug not in PUBLIC_EXCLUDED_GENERATORS and g.id not in hidden
    }
    inc.task_ids = {
        t.id
        for t in db.execute(
            select(Task).where(Task.title.in_(task_titles), Task.active.is_(True))
        ).scalars()
    }
    rows = (
        db.execute(
            select(ModelOutput).where(
                ModelOutput.task_id.in_(inc.task_ids),
                ModelOutput.generator_id.in_(inc.generator_ids),
            )
        )
        .scalars()
        .all()
    )
    for o in rows:
        (inc.gold_output_ids if o.is_gold else inc.output_ids).add(o.id)
    # Gold decoys referenced by GoldPairs on included tasks travel too (integrity checks).
    for gp in db.execute(select(GoldPair)).scalars():
        for oid in (gp.good_output_id, gp.bad_output_id):
            o = db.get(ModelOutput, oid)
            if o and o.task_id in inc.task_ids:
                inc.gold_output_ids.add(oid)
    # A gold row ships its twin's bytes, so the never-promote rules above apply to whoever made
    # those bytes, not to the gold row's own (calibration) generator. Drop only that row: the
    # other half of its pair, and every other gold row, still travel.
    barred = hidden | {
        g.id
        for g in db.execute(
            select(Generator).where(Generator.slug.in_(PUBLIC_EXCLUDED_GENERATORS))
        ).scalars()
    }
    leaked = {
        oid
        for oid in inc.gold_output_ids
        if (o := db.get(ModelOutput, oid)) is not None
        and any(owner.generator_id in barred for owner in _byte_owners(db, o))
    }
    if leaked:
        logger.info(
            "dropped %d gold output ids aliasing an excluded generator's asset: %s",
            len(leaked),
            sorted(leaked),
        )
        inc.gold_output_ids -= leaked
    return inc


def filter_include_for_posture(
    db: Session, inc: "IncludeSet", posture: str, gated: set[int]
) -> None:
    """Narrow inc.output_ids in place per posture. redistribute = strict redistributable, no
    commercial-model. display = redistributable OR commercial-model recon. Both drop the hard-
    excludes and admissibility-gated. Attribution/labeling is carried by the row export. An
    unknown posture raises ValueError whatever the set holds."""
    _check_posture(posture)
    keep: set[int] = set()
    for oid in inc.output_ids:
        if oid in gated:
            continue
        o = db.get(ModelOutput, oid)
        if o is not None and _passes_posture(o.source, o.license, posture):
            keep.add(oid)
    dropped = inc.output_ids - keep
    if dropped:
        logger.info("posture %s dropped %d output ids: %s", posture, len(dropped), sorted(dropped))
    inc.output_ids = keep


def filter_gold_for_posture(db: Session, inc: "IncludeSet", posture: str, gated: set[int]) -> None:
    """Narrow inc.gold_output_ids in place per posture, using the SAME predicate as
    filter_include_for_posture but evaluated against the underlying asset's true
    (effective_provenance) source/license -- a gold output's own source/license is a
    calibration-generator decoy value and must never gate itself. When several non-gold rows
    share the gold row's asset_path, EVERY one of them must pass: each is a claim about whose
    bytes ship, and one permissive claim does not outweigh a commercial or hard-excluded one.
    An unknown posture raises ValueError whatever the set holds."""
    _check_posture(posture)
    keep: set[int] = set()
    for oid in inc.gold_output_ids:
        if oid in gated:
            continue
        o = db.get(ModelOutput, oid)
        if o is not None and all(
            _passes_posture(owner.source, owner.license, posture) for owner in _byte_owners(db, o)
        ):
            keep.add(oid)
    dropped = inc.gold_output_ids - keep
    if dropped:
        logger.info(
            "posture %s dropped %d gold output ids: %s", posture, len(dropped), sorted(dropped)
        )
    inc.gold_output_ids = keep


def check_licenses(db: Session, output_ids: set[int]) -> None:
    from .licensing import normalize_license

    for oid in sorted(output_ids):
        o = db.get(ModelOutput, oid)
        if o is None:
            continue
        if is_own_output(o.source):  # our own asset — exempt, nothing licenses us to ourselves
            continue
        if normalize_license(o.license) not in REDISTRIBUTABLE_LICENSES:
            raise LicenseError(oid, o.license)
