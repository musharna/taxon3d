"""License classification + depiction labeling for externally-sourced 3D models.

Pure functions, no I/O.
Private-tool policy: host any CC/public-domain license (incl. NC/ND); exclude
all-rights-reserved/unmarked. `public_safe` marks the stricter set for the future
pre-public cleanup.
"""

from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)

_CC_MARKERS = ("cc0", "cc-by", "cc by", "creativecommons", "creative commons", "public domain")
# Sketchfab short codes returned by objaverse.load_annotations (license field).
# "by*" codes are all CC licenses; "cc0" is public domain.
_SKETCHFAB_SHORT_CODES = frozenset(("cc0", "by", "by-sa", "by-nc", "by-nc-sa", "by-nc-nd", "by-nd"))
# Non-commercial / no-derivatives → not public-safe. A label names them as a short code token,
# which may carry its version glued on ("CC-BY-NC4.0"), or in Creative Commons' own long form
# ("Attribution-NonCommercial", "NoDerivatives", "NoDerivs", "non-commercial").
_PUBLIC_SAFE_BAD_TOKEN = re.compile(r"(?:nc|nd)[0-9]*")
_PUBLIC_SAFE_BAD_WORDS = ("noncommercial", "noderiv")


def classify_license(license_str: str | None) -> str:
    """'host' for any CC/public-domain license; 'exclude' for ARR/proprietary/unmarked."""
    if not license_str:
        return "exclude"
    s = license_str.strip().lower()
    # Accept Sketchfab short codes (as returned by objaverse.load_annotations)
    if s in _SKETCHFAB_SHORT_CODES:
        return "host"
    return "host" if any(m in s for m in _CC_MARKERS) else "exclude"


def public_safe(license_str: str | None) -> bool:
    """True only for CC0 / CC-BY / CC-BY-SA (no NC, no ND). For the future public re-vet."""
    if classify_license(license_str) != "host":
        return False
    s = license_str.strip().lower()
    # Tokens split on non-alphanumerics so 'nc'/'nd' match as license components, not substrings
    # ('andy' or '2nd' is not ND); the long forms are matched with separators removed.
    if any(_PUBLIC_SAFE_BAD_TOKEN.fullmatch(t) for t in re.split(r"[^a-z0-9]+", s)):
        return False
    letters = re.sub(r"[^a-z]+", "", s)
    return not any(w in letters for w in _PUBLIC_SAFE_BAD_WORDS)


# Words that mark a canned product rather than the fruit ("tomato soup can"). Matched as whole
# words: as a substring "can" also hit "scan", "American", "Mexican", "pecan", "Canon".
_CANNED_WORDS = frozenset(("can", "cans", "canned", "canning"))


def _words(text: str) -> set[str]:
    """Lower-cased words of a name, split at non-letters and at camelCase joins ("TomatoCan")."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return set(filter(None, re.split(r"[\W\d_]+", spaced.lower())))


def label_depiction(text: str) -> str:
    """Coarse subject label from an object's name/caption."""
    s = (text or "").lower()
    if any(w in s for w in ("plant", "vine", "bush", "seedling", "sapling", "potted")):
        return "whole_plant"
    if "leaf" in s or "foliage" in s:
        return "leaf"
    if (
        any(w in s for w in ("tomato", "fruit", "cherry", "produce"))
        and not _CANNED_WORDS & _words(text or "")
        and "soup" not in s
    ):
        return "fruit"
    return "other"


# --- Source classes for the spotlight grid (ai recon / real scan / artist-found) ---
SCAN_DATASETS: dict[str, dict] = {
    "plant3d": {
        "name": "Plant3D (Salk)",
        "license": "CC-BY 4.0",
        "attribution": "Salk Institute / Navlakha lab — Plant3D, Mendeley 10.17632/9k7zctdyhs.1",
        "url": "https://data.mendeley.com/datasets/9k7zctdyhs/1",
    },
    "tomatowur": {
        "name": "TomatoWUR",
        "license": "CC-BY 4.0",
        "attribution": "Wageningen University & Research — TomatoWUR (4TU.ResearchData)",
        "url": "https://data.4tu.nl/",
    },
    "crops3d": {
        # License discrepancy: the article text is CC-BY-NC-ND 4.0 but the Figshare data record
        # is tagged CC0. Keep the conservative NC-ND here (→ internal-only) until the pre-public
        # re-vet confirms which governs the point-cloud data.
        "name": "Crops3D",
        "license": "CC-BY-NC-ND 4.0",
        "attribution": "Crops3D (Nature Scientific Data 2024, 10.1038/s41597-024-04290-0); "
        "data on Figshare 10.6084/m9.figshare.27313272 (record tagged CC0)",
        "url": "https://doi.org/10.6084/m9.figshare.27313272",
    },
    "rose-x": {
        "name": "ROSE-X (Rosa rugosa)",
        "license": "CC0 1.0",
        "attribution": "ROSE-X — 11 annotated Rosa rugosa plants, X-ray CT + labelled point "
        "clouds (Dutagaci et al., Plant Methods 2020, 10.1186/s13007-020-00573-w); CC0",
        "url": "https://doi.org/10.1186/s13007-020-00573-w",
    },
    "icrisat-legume": {
        "name": "ICRISAT broad-leaf legumes",
        "license": "CC-BY 4.0",
        "attribution": "ICRISAT — annotated 3D point clouds of broad-leaf legumes (common bean, "
        "mungbean, cowpea, lima), PlantEye F600 structured-light; Figshare 10.6084/m9.figshare.28270742",
        "url": "https://doi.org/10.6084/m9.figshare.28270742",
    },
    "romi-arabidopsis": {
        "name": "ROMI Arabidopsis scan",
        "license": "CC-BY 4.0",
        "attribution": "ROMI (Robotics for Microfarms) — real Col-0 Arabidopsis thaliana "
        "space-carved scan, 'ROMI - Plant phenotyping test data' (Legrand & Besnard), "
        "Zenodo 10379172",
        "url": "https://zenodo.org/records/10379172",
    },
}
SCAN_SOURCES = frozenset(SCAN_DATASETS)

# Volumetric / tomographic datasets (CT / MRI / X-ray). A real measured-3D sensor axis distinct
# from the LiDAR/photogrammetry `scan` class. Source strings are `<modality>:<dataset>`.
VOLUMETRIC_DATASETS: dict[str, dict] = {
    "ipk-barley-mri": {
        "name": "IPK barley root MRI",
        "license": "CC-BY 4.0",
        "attribution": "3D MRI of three-week-old barley roots — IPK Gatersleben e!DAL-PGP "
        "(Pflugfelder et al.; DOI 10.5447/IPK/2017/10)",
        "url": "https://doi.org/10.5447/IPK/2017/10",
        "modality": "MRI",
    },
    "rose-x": {
        "name": "ROSE-X (Rosa rugosa X-ray CT)",
        "license": "CC0 1.0",
        "attribution": "ROSE-X — Rosa rugosa whole-plant X-ray CT binary volume "
        "(Dutagaci et al., Plant Methods 2020, 10.1186/s13007-020-00573-w); CC0",
        "url": "https://doi.org/10.1186/s13007-020-00573-w",
        "modality": "CT",
    },
}


# Raw-scan/volumetric reference sources excluded from the perceptual vote pool.
# These render as ugly unprocessed point clouds and confound metric↔vote analysis.
# Tunable: add/remove prefixes here to adjust which sources are treated as references.
_REFERENCE_SCAN_PREFIXES: tuple[str, ...] = (
    "rose-x",
    "ct:rose-x",
    "romi-arabidopsis",
    "mri:ipk-barley-mri",
    "crops3d",
    "plant3d",
    "icrisat-legume",
)


def is_reference_scan(source: str | None) -> bool:
    """True for raw-scan/volumetric reference outputs that must be excluded from the
    perceptual vote pool (they remain in the Mode-B recon leaderboard as GT anchors).
    Matches on exact slug OR slug as a prefix of a longer source string (case-insensitive)."""
    if not source:
        return False
    s = source.lower()
    return any(s == p or s.startswith(p) for p in _REFERENCE_SCAN_PREFIXES)


# Scan sources VERIFIED +Z-up (vertical axis is z) by inspecting their clouds / GT bundles.
# Only these may be auto-reoriented z→y; up-axis is a per-dataset fact, so an unlisted source is
# NOT rotated even if it looks un-recentred. Add a source here only after confirming up-axis = z.
# NOTE: icrisat-legume IS +Z-up — a flat broad-leaf canopy (thin in z, wide in x-y), confirmed by
# a top-down (x-y) scatter showing leaves radiating from a centre. z being its SHORTEST extent is
# the canopy height, not evidence of X-up.
_Z_UP_SCAN_SOURCES: tuple[str, ...] = (
    "rose-x",
    "ct:rose-x",
    "romi-arabidopsis",
    "mri:ipk-barley-mri",
    "crops3d",
    "plant3d",
    "icrisat-legume",
)


class UnreadableOutputMeta(ValueError):
    """An output's meta_json does not parse, or parses to something other than an object, so
    the flags stored in it cannot be read."""

    def __init__(self, output_id, problem: str):
        self.output_id = output_id
        super().__init__(f"output {output_id}: meta_json {problem}")


def is_untextured_output(output) -> bool:
    """True if an output was flagged geometry-only (renders as a flat grey blob).

    Set by scripts/flag_untextured.py into model_output.meta_json (see app/texture_audit.py).
    Reads the stored flag — never inspects the GLB at runtime — so it is cheap in matchmaking.
    """
    raw = getattr(output, "meta_json", None)
    if not raw:
        return False
    # Read as "not flagged", an unparseable row kept a flagged grey blob in the vote pool.
    try:
        meta = json.loads(raw)
    except ValueError as e:
        raise UnreadableOutputMeta(getattr(output, "id", None), f"is not valid JSON ({e})") from e
    # Valid JSON that is not an object ("null", "[]", "5") parses, and `.get` then raised an
    # AttributeError that named nothing and that untextured_flag did not catch.
    if not isinstance(meta, dict):
        raise UnreadableOutputMeta(
            getattr(output, "id", None), f"is a {type(meta).__name__}, not an object"
        )
    return bool(meta.get("untextured"))


def untextured_flag(output) -> bool | None:
    """`is_untextured_output` for a pass over many outputs (a leaderboard, the vote pool, a
    judge's work list): None when this output's meta_json cannot be read (it does not parse,
    or is not an object).

    The failure belongs to that one output, so it is logged at ERROR naming it and the caller
    leaves the output out; raising here took down every page that scans the outputs (every
    Mode-A leaderboard) over a single bad row. Callers fail closed: an unreadable output is
    never served to a voter or queued for a judge, and does not count for or against its
    generator's Mode-A exclusion. A single-output read still raises: call is_untextured_output.
    """
    try:
        return is_untextured_output(output)
    except UnreadableOutputMeta as e:
        logger.error("%s; left out of this pass until the row is repaired", e)
        return None


def is_z_up_scan(source: str | None) -> bool:
    """True for scan sources confirmed +Z-up (safe to reorient z→y). See _Z_UP_SCAN_SOURCES."""
    if not source:
        return False
    s = source.lower()
    return any(s == p or s.startswith(p) for p in _Z_UP_SCAN_SOURCES)


def source_class(source: str | None) -> str:
    """Group key for the spotlight: 'ai' (our recon — local or via an image-to-3D API),
    'procedural' (rule-based generators: Infinigen, Helios, AgriGen, L-Py, ...), 'scan'
    (real scan dataset), 'found' (artist repos like Objaverse/Sketchfab)."""
    if (
        source == "bio3d-arena"
        or (source or "").startswith("api:")
        or (source or "").startswith("recon:")  # multi-view reconstruction is AI recon
        or (source or "").startswith("frontier:")  # neural frontier generators (PartCrafter, ...)
    ):
        return "ai"
    if source == "infinigen" or (source or "").startswith("procedural:"):
        return "procedural"
    if (source or "").startswith(("ct:", "mri:")):
        return "volumetric"  # CT/MRI/X-ray tomography — a real-measured-3D sensor axis
    if source in SCAN_SOURCES:
        return "scan"
    return "found"
