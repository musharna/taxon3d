"""Subject Spotlight: deterministic failure-flag derivation + page-data assembly.

A Spotlight is a curated deep-dive on one benchmark subject, showing every model we
have for it with all metrics, failure flags, and (Phase 2) critic notes. Internal
inspection tool.
"""

from __future__ import annotations

import json
import logging
import math

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import Critique, Generator, Metric, ModelOutput, Task
from .sourcing import source_class
from .storage import get_storage

# Tunable thresholds (initial; see spec §Components).
COVERAGE_MIN = 0.5
FSCORE_MIN = 0.5

logger = logging.getLogger(__name__)


def derive_flags(metric: Metric | None) -> list[tuple[str, str]]:
    """Deterministic failure/ok flags from a Metric. Each flag is (kind, label);
    kind drives a CSS severity class. Never raises."""
    # A NaN chamfer (storable on Postgres) fails every comparison below, so it read as
    # ("ok", "scored"): it is no objective score.
    if (
        metric is None
        or metric.status != "ok"
        or metric.chamfer is None
        or math.isnan(metric.chamfer)
    ):
        return [("unscored", "no objective score")]
    flags: list[tuple[str, str]] = []
    lo, hi, ch = metric.gt_band_lo, metric.gt_band_hi, metric.chamfer
    if hi is not None and ch > hi:
        flags.append(("shape", "outside natural variation"))
    elif lo is not None and hi is not None and lo <= ch <= hi:
        flags.append(("ok", "within natural variation"))
    if metric.coverage is not None and metric.coverage < COVERAGE_MIN:
        flags.append(("coverage", "missing geometry"))
    if metric.fscore is not None and metric.fscore < FSCORE_MIN:
        flags.append(("surface", "low F-score@τ"))
    return flags or [("ok", "scored")]


# Curated subjects (internal, hand-picked). reference_image is an optional public
# real-photo path under the asset store; None ⇒ no reference image (Phase 1).
SPOTLIGHTS: list[dict] = [
    {
        "slug": "tomato",
        "kingdom": "plants",  # all current spotlight subjects are plant taxa (crop/model species); resolved by taxon identity, not a DB lookup (SPOTLIGHTS is a module-level constant, no per-request Session)
        "task_title": "Solanum lycopersicum — single-image → 3D reconstruction",
        "emoji": "\U0001f345",  # 🍅
        "lineage": "Plantae › Solanales › Solanaceae › Solanum",
        "common": "Tomato",
        "featured": True,
        "order": 0,
        "blurb": "How current image→3D models handle a whole tomato plant.",
        "reference_image": "reference/tomato_ref.jpg",
        # CC-BY-SA-4.0 canonical photo (the original potted seedling — won the input A/B over a
        # Roma-on-white product shot, whose black pot got misread as a bin). The Roma set is kept on
        # the page as a private/non-CC A/B demo (reference/tomato_ref_roma.jpg, relicense before public).
        "reference_credit": "Photo: Kolforn / Wikimedia Commons, CC-BY-SA-4.0",
    },
    {
        "slug": "maize",
        "kingdom": "plants",  # all current spotlight subjects are plant taxa (crop/model species); resolved by taxon identity, not a DB lookup (SPOTLIGHTS is a module-level constant, no per-request Session)
        "task_title": "Zea mays — single-image → 3D reconstruction",
        "emoji": "\U0001f33d",  # 🌽
        "lineage": "Plantae › Poales › Poaceae › Zea",
        "common": "Maize",
        "featured": True,
        "order": 1,
        "blurb": "How current image→3D models handle a whole maize plant — a tall, two-ranked "
        "monocot (distichous strap leaves, apical tassel, axillary ears).",
        "reference_image": "reference/maize_ref.jpg",
        # PRIVATE / non-CC: single corn plant isolated on white (faint stock watermark). Relicense
        # before public use (prior CC0 field photo at reference/maize_ref_field_old.jpg).
        "reference_credit": "Photo: stock comp (PRIVATE/watermarked — replace before public use)",
    },
    {
        "slug": "arabidopsis",
        "kingdom": "plants",  # all current spotlight subjects are plant taxa (crop/model species); resolved by taxon identity, not a DB lookup (SPOTLIGHTS is a module-level constant, no per-request Session)
        "task_title": "Arabidopsis thaliana — single-image → 3D reconstruction",
        "emoji": "\U0001f331",  # 🌱
        "lineage": "Plantae › Brassicales › Brassicaceae › Arabidopsis",
        "common": "Thale cress",
        "featured": False,
        "order": 2,
        "blurb": "Thale cress rosette — fine structure stress test.",
        "reference_image": None,
    },
    {
        "slug": "barley-mri",
        "kingdom": "plants",  # all current spotlight subjects are plant taxa (crop/model species); resolved by taxon identity, not a DB lookup (SPOTLIGHTS is a module-level constant, no per-request Session)
        "task_title": "Hordeum vulgare — barley root system (3D MRI)",
        "emoji": "\U0001f33e",  # 🌾
        "lineage": "Plantae › Poales › Poaceae › Hordeum",
        "common": "Barley root",
        "featured": False,
        "order": 3,
        "blurb": "The volumetric sensor axis: a real 3D MRI of a barley root system, surfaced via "
        "marching cubes. A cereal stand-in — no open maize anatomy volume exists yet (logged gap). "
        "The mesh is an approximate, threshold-dependent iso-surface, not a polished asset.",
        "reference_image": None,
    },
    {
        "slug": "rose",
        "kingdom": "plants",  # all current spotlight subjects are plant taxa (crop/model species); resolved by taxon identity, not a DB lookup (SPOTLIGHTS is a module-level constant, no per-request Session)
        "task_title": "Rosa — single-image → 3D reconstruction",
        "emoji": "\U0001f339",  # 🌹
        "lineage": "Plantae › Rosales › Rosaceae › Rosa",
        "common": "Rose",
        "featured": True,
        "order": 4,
        "blurb": "How 3D methods handle a rose (Rosa) — the 3rd crop spotlight. Spans a real CC0 "
        "Rosa rugosa X-ray CT (scan + the volumetric sensor axis), found artist roses, image→3D "
        "recon, and procedural generators (whose bloom fidelity is the open frontier).",
        # The CC re-sourced recon input (sidecar rose_ref.json covers rose_ref_clean.jpg). The
        # earlier private product photo (reference/rose_ref.jpg) has no provenance record and
        # must not be shown anywhere; its recon outputs are hidden as the licensing control.
        "reference_image": "reference/rose_ref_clean.jpg",
        "reference_credit": "Photo: Acabashi / Wikimedia Commons, CC-BY-SA-4.0",
    },
    {
        "slug": "soybean",
        "kingdom": "plants",  # all current spotlight subjects are plant taxa (crop/model species); resolved by taxon identity, not a DB lookup (SPOTLIGHTS is a module-level constant, no per-request Session)
        "task_title": "Glycine max — single-image → 3D reconstruction",
        "emoji": "\U0001fad8",  # 🫘
        "lineage": "Plantae › Fabales › Fabaceae › Glycine",
        "common": "Soybean",
        "featured": True,
        "order": 5,
        "blurb": "How 3D methods handle soybean (Glycine max) — the Track-A2 legume spotlight. "
        "Found artist + phenotyping scans, image→3D recon, and procedural (Demeter). The scan tier "
        "is a CC-BY common-bean point-cloud stand-in — no open-licensed soybean scan exists.",
        # Sidecar soybean_ref.json covers soybean_ref_clean.jpg; the older private photo
        # (reference/soybean_ref.jpg) has no record and stays off every page.
        "reference_image": "reference/soybean_ref_clean.jpg",
        "reference_credit": "Photo: H. Zell / Wikimedia Commons, CC-BY-SA-3.0",
    },
]


def find_spotlight(slug: str) -> dict | None:
    return next((s for s in SPOTLIGHTS if s["slug"] == slug), None)


def _subject_task_ids(db: Session, titles: list[str]) -> dict[str, int]:
    """title -> id of the task a spotlight with that title shows. Task titles are not unique
    (the seed keys tasks by title AND category), so with two tasks of one title both the page
    and its index badge use the oldest one."""
    rows = db.execute(
        select(Task.title, Task.id).where(Task.title.in_(titles)).order_by(Task.id)
    ).all()
    chosen: dict[str, int] = {}
    for title, task_id in rows:
        chosen.setdefault(title, task_id)
    return chosen


def model_counts(db: Session) -> dict[str, int]:
    """slug -> count of non-gold outputs on that subject's task, i.e. the same population
    `build_spotlight` lists as `models` — so the index's "N models" badge always matches
    what you actually see after clicking through. Two queries, not one per card.

    Counting by title summed every task with the subject's title, while the page lists one,
    so the badge disagreed with the page whenever two tasks shared a title."""
    from sqlalchemy import func

    task_ids = _subject_task_ids(db, [s["task_title"] for s in SPOTLIGHTS])
    rows = db.execute(
        select(ModelOutput.task_id, func.count(ModelOutput.id))
        .where(ModelOutput.task_id.in_(list(task_ids.values())), ModelOutput.is_gold.is_(False))
        .group_by(ModelOutput.task_id)
    ).all()
    count_by_task = dict(rows)
    return {
        s["slug"]: count_by_task[task_ids[s["task_title"]]]
        for s in SPOTLIGHTS
        if task_ids.get(s["task_title"]) in count_by_task
    }


def _metrics_dict(m: Metric | None) -> dict:
    return {
        "chamfer": m.chamfer if m else None,
        "fscore": m.fscore if m else None,
        "coverage": m.coverage if m else None,
        "tau": m.tau if m else None,
        "gt_band_lo": m.gt_band_lo if m else None,
        "gt_band_hi": m.gt_band_hi if m else None,
        "within_variation": m.species_verdict if m else None,
    }


def _read_meta(o: ModelOutput) -> tuple[dict, str | None]:
    """(provenance record, None), or ({}, why) when `o.meta_json` cannot be read as one: not
    JSON, JSON that is not an object, or an `input_image` that is not a storage path."""
    try:
        meta = json.loads(o.meta_json or "{}")
    except ValueError as e:
        return {}, f"output {o.id}: meta_json {o.meta_json!r} is not valid JSON ({e})"
    if not isinstance(meta, dict):
        return {}, f"output {o.id}: meta_json {o.meta_json!r} is not a JSON object"
    image = meta.get("input_image")
    if image is not None and not isinstance(image, str):
        return {}, f"output {o.id}: meta_json {o.meta_json!r} has an input_image that is not a path"
    return meta, None


def build_spotlight(db: Session, slug: str) -> dict | None:
    spot = find_spotlight(slug)
    if spot is None:
        return None
    task_id = _subject_task_ids(db, [spot["task_title"]]).get(spot["task_title"])
    if task_id is None:
        return None
    storage = get_storage()
    outs = (
        db.execute(
            select(ModelOutput).where(
                ModelOutput.task_id == task_id, ModelOutput.is_gold.is_(False)
            )
        )
        .scalars()
        .all()
    )
    models = []
    for o in outs:
        metric = db.execute(select(Metric).where(Metric.output_id == o.id)).scalars().first()
        crit = db.execute(select(Critique).where(Critique.output_id == o.id)).scalars().first()
        gen = db.get(Generator, o.generator_id)
        found = o.source != "bio3d-arena"
        # One unreadable record raised out of here and 500'd the whole page. It is that card's
        # failure: nothing is read from the record, the card names it, and it is logged.
        meta, meta_error = _read_meta(o)
        if meta_error is not None:
            logger.error("spotlight %s: %s", slug, meta_error)
        depiction = meta.get("depiction")
        input_image = meta.get("input_image")  # the photo this recon was generated from (if any)
        cls = source_class(o.source)
        dataset = meta.get("dataset")
        render = meta.get("render", "mesh")
        label = o.title if (found and o.title) else (gen.name if gen else "?")
        models.append(
            {
                "id": o.id,  # distinguishes multiple outputs from the same generator
                "generator": gen.slug if gen else "?",
                "generator_name": gen.name if gen else "?",
                "cls": cls,
                "dataset": dataset,
                "render": render,
                "found": found,
                "label": label,
                "depiction": depiction,
                "input_image_url": storage.url_for(input_image) if input_image else None,
                "caveat": meta.get("caveat"),
                "format": o.asset_format,
                "asset_url": storage.url_for(o.asset_path),
                "thumbnail_url": storage.url_for(crit.render_path)
                if crit and crit.render_path
                else None,
                "metrics": _metrics_dict(metric),
                "flags": derive_flags(metric),
                "critic_note": crit.critic_note if crit else "",
                "provenance": {
                    "source": o.source,
                    "license": o.license,
                    "attribution": o.attribution,
                    "external_url": o.external_url,
                },
            }
        )
        if meta_error is not None:
            models[-1]["meta_error"] = meta_error
    return {
        "slug": spot["slug"],
        "title": spot["task_title"],
        "blurb": spot["blurb"],
        "featured": spot["featured"],
        "reference_image": (
            storage.url_for(spot["reference_image"]) if spot["reference_image"] else None
        ),
        "reference_credit": spot.get("reference_credit"),
        "models": models,
    }
