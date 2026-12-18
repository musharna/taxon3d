"""Enforce that every recon input reference photo has a cleared provenance sidecar before its recon
outputs may be REDISTRIBUTED: a redistributed recon mesh is a derivative of its input photo, so
that photo must itself be redistributable. Display is exempt — showing an AI-labeled mesh with no
download does not redistribute the photo — and export_public calls this gate only under posture
'redistribute' (scripts/export_public.py). Under display the uncleared photo is instead suppressed
from the vote UI (service.reference_images_for_task): show the mesh, never the photo."""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath

from sqlalchemy.orm import Session

from . import config
from .licensing import REDISTRIBUTABLE_LICENSES
from .models import ModelOutput

_REQUIRED = {
    "subject",
    "file",
    "source",
    "source_url",
    "download_url",
    "license",
    "author",
    "attribution",
    "title",
    "note",
}


class ReferenceProvenanceError(RuntimeError):
    pass


# Life-stage vocabulary, split into the two claims that contradict each other. A task prompt is
# free to say nothing about life stage; what it may not do is assert one the photo it describes
# does not record. See `unsupported_life_stage_claim`.
_LIFE_STAGES = {
    "juvenile": ("sapling", "seedling", "juvenile", "young"),
    "mature": ("mature", "adult", "full-grown", "fully grown", "old-growth"),
}


def unsupported_life_stage_claim(prompt: str, subject: str) -> str | None:
    """Return the life-stage word a prompt asserts and its own photo fails to corroborate.

    A recon prompt and its reference sidecar are two independent records of a single fact —
    what the subject is — and swapping the photo updates only one of them. On 2026-06-27 the
    Pinus photo went from a 4-5 year old sapling to a mature tree and the prompt kept saying
    "Scots pine sapling", which `arena.js` renders straight into the ballot; voters were told
    sapling while judging meshes of a mature tree for six weeks.

    The check is deliberately one-directional. A prompt that claims a life stage must have it
    corroborated by the subject line of the photo being reconstructed; a sidecar that records a
    stage the prompt omits misleads nobody. Returns the offending word, or None when the prompt
    makes no life-stage claim at all — the ordinary case for the other recon subjects, whose
    prompts describe morphology ("whole plant", "rosette") rather than age.
    """
    p, s = prompt.lower(), subject.lower()
    for terms in _LIFE_STAGES.values():
        claimed = next((t for t in terms if _says(p, t)), None)
        if claimed and not any(_says(s, t) for t in terms):
            return claimed
    return None


def _says(text: str, term: str) -> bool:
    """`term` occurs in `text` as a whole word. A substring test read "immature" as "mature",
    so an immature subject line corroborated a prompt claiming a mature tree, and a prompt about
    immature fruit was flagged as claiming maturity."""
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text) is not None


def _ref_dir():
    return config.ASSET_DIR / "reference"


def cleared_reference_images() -> set[str]:
    """Filenames of reference photos carrying a valid CC provenance record.

    Keyed by the IMAGE a record covers -- its `file` field -- NOT by taxon. Copyright attaches to
    an individual photograph, so a cleared photo must never launder a different, unrecorded photo
    that merely shares a taxon prefix. The previous taxon key was wrong in BOTH directions:
    `tomato_ref_roma.jpg` (7 outputs) read as cleared because a *different* tomato photo had a
    record, while `rose_ref_clean.jpg` / `soybean_ref_clean.jpg` (21 outputs) read as uncleared
    even though their records were present and valid -- those sidecars are named off the
    `{taxon}_ref.json` convention, so the old `*_ref.json` glob never saw them.

    A record's own filename is therefore irrelevant; only its `file` field is. `*_old` records are
    skipped: they describe a superseded photo, yet their `file` field can still name the current
    one, which would attach stale provenance to a live image.
    """
    ok: set[str] = set()
    d = _ref_dir()
    if not d.exists():
        return ok
    from .licensing import normalize_license

    for meta in d.glob("*_ref*.json"):
        if meta.stem.endswith("_old"):
            continue
        # A record that does not parse is not "no record": skipping it reported the photo as
        # having no provenance record at all, and the error never named the file at fault.
        # Likewise a record that cannot be READ (a dangling symlink, a directory under a sidecar
        # name): it surfaced as a bare OSError, which the ballot does not catch. Sidecars are
        # JSON, which is UTF-8; the locale's encoding is not the record's.
        try:
            text = meta.read_text(encoding="utf-8")
        except OSError as e:
            raise ReferenceProvenanceError(f"{meta}: provenance record is unreadable ({e})") from e
        except ValueError as e:
            raise ReferenceProvenanceError(f"{meta}: provenance record is not UTF-8 ({e})") from e
        try:
            data = json.loads(text)
        except (ValueError, RecursionError) as e:
            raise ReferenceProvenanceError(
                f"{meta}: provenance record is not valid JSON ({e})"
            ) from e
        if not isinstance(data, dict):
            raise ReferenceProvenanceError(
                f"{meta}: provenance record is a {type(data).__name__}, not an object"
            )
        # The attribution fields and the license must be TEXT. `str(None)` is "None", so a null
        # author read as an author; and a list/number license reached normalize_license, whose
        # `.strip()` raised AttributeError out of the whole listing. Neither names anything: the
        # record clears nothing, and every other record is still read.
        lic = data.get("license")
        if (
            _REQUIRED <= set(data)
            and all(_is_text(data.get(k)) for k in ("author", "attribution", "title", "subject"))
            and isinstance(lic, str)
            and normalize_license(lic) in REDISTRIBUTABLE_LICENSES
        ):
            covered = str(data.get("file") or "").strip()
            if covered:
                ok.add(covered)
    return ok


def _is_text(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _input_image(o: ModelOutput, label: str):
    """The `input_image` an output's meta_json records, or None. Called only for an output that
    is (or may be) a recon, so a meta bag that is not a JSON object is refused with a
    ReferenceProvenanceError naming the output: its input photo cannot be identified."""
    try:
        meta = json.loads(o.meta_json or "{}")
    except (ValueError, RecursionError) as e:
        raise ReferenceProvenanceError(
            f"{label}: meta_json is not valid JSON ({e}) — cannot verify provenance"
        ) from e
    if not isinstance(meta, dict):
        raise ReferenceProvenanceError(
            f"{label}: meta_json is a {type(meta).__name__}, not an object — cannot verify"
            " provenance"
        )
    return meta.get("input_image")


def _image_name(input_image: str | None) -> str | None:
    """Basename of a recorded recon input, e.g. 'reference/rose_ref.jpg' -> 'rose_ref.jpg'."""
    if not input_image:
        return None
    return PurePosixPath(str(input_image)).name or None


def assert_recon_photos_cleared(db: Session, output_ids: set[int]) -> None:
    """Raise if any recon output in the set uses a reference photo that lacks a cleared sidecar."""
    from .public_export import _COMMERCIAL_MODEL_PREFIXES

    cleared = cleared_reference_images()
    for oid in sorted(output_ids):
        o = db.get(ModelOutput, oid)
        if o is None:
            continue
        is_commercial = (o.source or "").startswith(_COMMERCIAL_MODEL_PREFIXES)
        # A recon derives from its input photo regardless of who ran it. Commercial-model recon
        # is always a recon; a bio3d-arena output is a recon iff it recorded an input_image (a
        # held-out GT mesh / scan has none) — those internal recons must ALSO be input-cleared to
        # ship in the dataset, else an internal recon from a non-CC photo would slip through.
        # Any other source is not a recon, so its meta bag is not read: a corrupt one used to
        # abort the whole export with a raw JSONDecodeError.
        if not (is_commercial or o.source == "bio3d-arena"):
            continue
        img = _input_image(o, f"output {oid}")
        is_internal_recon = (o.source == "bio3d-arena") and (img is not None)
        if not (is_commercial or is_internal_recon):
            continue
        name = _image_name(img)
        if name is None:
            raise ReferenceProvenanceError(
                f"output {oid}: recon input '{img}' has no identifiable reference-photo filename —"
                " cannot verify provenance"
            )
        if name not in cleared:
            raise ReferenceProvenanceError(
                f"output {oid}: recon input '{img}' has no cleared CC provenance record for"
                f" {name!r} (a record for another photo of the same taxon does not cover it)"
            )


def assert_recon_photos_cleared_for_gold(db: Session, gold_output_ids: set[int]) -> None:
    """Raise if any gold output's underlying non-gold twin (the ModelOutput sharing its
    asset_path, per effective_provenance's resolution) is a commercial-model recon whose
    reference photo lacks a cleared CC sidecar. A gold output's own `source`/`meta_json` are
    calibration-generator decoy values (see public_export.effective_provenance) -- the twin's
    asset is what actually ships under the gold row, so the twin's reference photo -- not the
    gold row's own (absent) one -- must be checked."""
    from sqlalchemy import select

    from .public_export import _COMMERCIAL_MODEL_PREFIXES

    cleared = cleared_reference_images()
    for oid in sorted(gold_output_ids):
        o = db.get(ModelOutput, oid)
        if o is None:
            continue
        twin = (
            db.execute(
                select(ModelOutput).where(
                    ModelOutput.asset_path == o.asset_path,
                    ModelOutput.is_gold.is_(False),
                )
            )
            .scalars()
            .first()
        )
        asset = twin if twin is not None else o
        # Same recon-to-verify test as assert_recon_photos_cleared: a commercial-model asset OR a
        # bio3d-arena internal recon (identified by a recorded input_image; a GT mesh/scan has
        # none). A gold row aliasing a non-CC bio3d-arena recon twin must not slip past unchecked.
        is_commercial = (asset.source or "").startswith(_COMMERCIAL_MODEL_PREFIXES)
        if not (is_commercial or asset.source == "bio3d-arena"):
            continue
        img = _input_image(asset, f"gold output {oid} (twin asset {asset.id})")
        is_internal_recon = (asset.source == "bio3d-arena") and (img is not None)
        if not (is_commercial or is_internal_recon):
            continue
        name = _image_name(img)
        if name is None:
            raise ReferenceProvenanceError(
                f"gold output {oid} (twin asset {asset.id}): recon input '{img}' has no"
                " identifiable reference-photo filename — cannot verify provenance"
            )
        if name not in cleared:
            raise ReferenceProvenanceError(
                f"gold output {oid} (twin asset {asset.id}): recon input '{img}' has no cleared"
                f" CC provenance record for {name!r}"
            )
