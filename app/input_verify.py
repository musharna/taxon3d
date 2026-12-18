"""Verify a recon INPUT photo actually depicts its claimed species — the in-domain, strong use
of BioCLIP (2026-07-06 probe: multi-class species-ID 13/13, and it classifies a mislabeled photo
by its TRUE content). A mismatch raises a NON-HIDING advisory flag for human triage; it never
auto-hides (precision-first — a human confirms). Uses `reference_qa.species_matches` (multi-class),
NOT the retired binary species_rep_score."""

from __future__ import annotations

import json
import logging

logger = logging.getLogger(__name__)

INPUT_SUBJECT_SESSION = "input-subject-v1"
# The flag's reason is a short machine code, like every other writer's: output_flag.reason is
# VARCHAR(32), which Postgres enforces. What the photo reads as goes in the triage list.
INPUT_SUBJECT_REASON = "input_subject_mismatch"


def candidate_panel() -> list[str]:
    """The universe of plausible taxa to classify against — every taxon with an organ inventory."""
    from .organ_inventory import ORGAN_INVENTORY

    return list(ORGAN_INVENTORY.keys())


def verify_input_subject(
    bundle,
    png: bytes,
    *,
    claimed_taxon: str,
    panel: list[str] | None = None,
    min_margin: float = 0.0,
) -> dict:
    """Return species_matches() for the input photo against the candidate panel: ok iff BioCLIP's
    top-1 IS the claimed taxon. `panel` defaults to the full inventory universe.

    Each taxon is classified once: the classifier ranks every panel entry, so a taxon listed
    twice was its own runner-up (a margin of 0 that refused any `min_margin`) and took a second
    share of the softmax."""
    from .reference_qa import species_matches

    panel = list(dict.fromkeys(panel or candidate_panel()))
    if claimed_taxon not in panel:
        panel = [claimed_taxon, *panel]
    return species_matches(
        bundle, png, claimed_taxon=claimed_taxon, panel=panel, min_margin=min_margin
    )


def _input_image(output):
    """The output's meta.input_image, or None when it has none. Raises ValueError naming the
    output when meta_json does not parse, or parses to something other than an object (so
    there is no input_image key to read)."""
    try:
        meta = json.loads(output.meta_json or "{}") or {}
    except ValueError as e:
        raise ValueError(f"output {output.id}: meta_json is not valid JSON ({e})") from e
    if not isinstance(meta, dict):
        raise ValueError(
            f"output {output.id}: meta_json is a JSON {type(meta).__name__}, not an object"
        )
    return meta.get("input_image")


def scan_and_flag(
    db, *, bundle, resolve_png, taxon_of, apply: bool, min_margin: float = 0.0
) -> list[dict]:
    """Scan every visible ModelOutput carrying a meta.input_image; classify the input photo and,
    on a species mismatch, record a non-hiding advisory flag. `resolve_png(rel)->bytes|None` reads
    the asset; `taxon_of(output)->str|None` maps an output to its claimed binomial (None -> skip).
    Returns a triage list. Never auto-hides (threshold 10**9).

    A row that cannot be read (meta_json that is not a JSON object, or an input photo Pillow
    cannot decode) is that row's failure: it is logged at ERROR naming the output and left out,
    and every other row is still classified and flagged. Any other classifier error (a broken
    model, CUDA out of memory) would fail every row alike, so it raises."""
    from PIL import Image
    from sqlalchemy import select

    from . import flags
    from .models import ModelOutput

    ADVISORY = 10**9
    # What decoding a bad photo raises: UnidentifiedImageError and "image file is truncated"
    # are OSErrors; a decompression bomb is its own Exception subclass.
    UNDECODABLE = (OSError, Image.DecompressionBombError)
    triage: list[dict] = []
    for o in db.execute(select(ModelOutput).where(ModelOutput.hidden_at.is_(None))).scalars():
        try:
            img = _input_image(o)
        except ValueError as e:
            logger.error("%s; left out of this scan until the row is repaired", e)
            continue
        if not img:
            continue
        claimed = taxon_of(o)
        if claimed is None:
            continue
        png = resolve_png(img)
        if png is None:
            continue
        try:
            r = verify_input_subject(bundle, png, claimed_taxon=claimed, min_margin=min_margin)
        except UNDECODABLE as e:
            logger.error(
                "output %s: input photo %r could not be decoded (%s); left out of this scan",
                o.id,
                img,
                e,
            )
            continue
        if not r["ok"]:
            triage.append(
                {
                    "output_id": o.id,
                    "input_image": img,
                    "claimed": claimed,
                    "reads_as": r["top"],
                    "prob": round(r["prob"], 3),
                }
            )
            if apply:
                flags.record_flag(
                    db,
                    o.id,
                    INPUT_SUBJECT_SESSION,
                    INPUT_SUBJECT_REASON,
                    ADVISORY,
                )
    if apply:
        db.commit()
    return triage
