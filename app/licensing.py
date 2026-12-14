"""License semantics: the redistribution allowlist, plus normalization of loose license labels to
SPDX ids so the fail-loud gates pass legitimately-redistributable assets that were merely labelled
in a loose/space form (e.g. 'CC-BY 4.0' -> 'CC-BY-4.0'). Normalization never widens the allowlist:
NC/ND/unknown strings normalize to a non-allowlisted form and still fail the gate."""

from __future__ import annotations

import re

# The single answer to "may we redistribute this?" — for a generated output AND for the reference
# photo a recon derives from. One set because it is one legal question: export_public runs the
# reference-photo gate only under posture 'redistribute' (display doesn't redistribute the photo).
#
# It was previously written twice as hand-maintained literals — public_export.REDISTRIBUTABLE_
# LICENSES and reference_provenance._CC_OK — which drifted in BOTH directions: the export copy
# admitted CC-BY-2.0 / PUBLIC-DOMAIN / ODbL-1.0 that the reference copy rejected, while the
# reference copy admitted CC-BY-SA-3.0 that the export copy rejected. Nothing failed, because the
# one test covering it restated the literal instead of importing it. Import this; never re-declare
# it. Membership rule: the license must PERMIT redistribution. Attribution and share-alike are
# conditions we satisfy (we ship attribution); NC and ND are bars, so they can never appear here.
REDISTRIBUTABLE_LICENSES = frozenset(
    {
        "CC0-1.0",
        "PUBLIC-DOMAIN",
        "CC-BY-2.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC-BY-SA-3.0",
        "CC-BY-SA-4.0",
        "ODbL-1.0",
    }
)

_ALLOWLISTED_SPELLING = {lic.upper(): lic for lic in REDISTRIBUTABLE_LICENSES}

# Objaverse/Sketchfab short codes -> CC family (version 4.0 is the Sketchfab default).
_OBJAVERSE_CODES = {
    "by": "CC-BY-4.0",
    "cc0": "CC0-1.0",
    "by-sa": "CC-BY-SA-4.0",
    "by-nc": "CC-BY-NC-4.0",
    "by-nd": "CC-BY-ND-4.0",
    "by-nc-sa": "CC-BY-NC-SA-4.0",
    "by-nc-nd": "CC-BY-NC-ND-4.0",
}


def normalize_license(raw: str | None) -> str | None:
    """Map a loose license label to an SPDX-style id. None/empty -> None. Deterministic and
    idempotent (a stored result normalizes to itself): strip a trailing parenthetical (e.g.
    '... (Sketchfab, author)', across lines too), uppercase, collapse internal
    whitespace/underscores to '-', then map an Objaverse short code ('by', 'by-sa', ...) and CC0.

    The short code is matched on that cleaned form, not the raw text. Matched first, 'by
    (Sketchfab, author)' and 'by_sa' missed it and came out as 'BY' and 'BY-SA', which a second
    pass maps to CC ids, so a backfilled row's gate answer changed on a re-run."""
    if raw is None:
        return None
    # Drop a trailing parenthetical note: "CC-BY 4.0 (Sketchfab, foo)" -> "CC-BY 4.0"
    s = re.sub(r"\s*\(.*\)\s*$", "", raw.strip(), flags=re.DOTALL).strip()
    if not s:
        return None
    # collapse spaces/underscores between tokens to hyphens
    up = re.sub(r"[\s_]+", "-", s.upper())
    # The lookup reads the uppercased form, so it sees what a second pass sees: 'ſ' (long s)
    # uppercases to 'S', and 'by-ſa' is the 'by-sa' code on every pass, not only the second.
    if up.lower() in _OBJAVERSE_CODES:
        return _OBJAVERSE_CODES[up.lower()]
    # 'CC0' or 'CC0-1.0' -> 'CC0-1.0'
    if up in ("CC0", "CC0-1.0"):
        return "CC0-1.0"
    # An id the allowlist spells in mixed case gets that spelling back: every gate asks
    # `normalize_license(x) in REDISTRIBUTABLE_LICENSES`, and the uppercased 'ODBL-1.0' was never
    # in it, so the allowlisted 'ODbL-1.0' could not pass. This restores an allowlisted id's own
    # spelling and nothing else, so it admits no label the allowlist does not already name.
    return _ALLOWLISTED_SPELLING.get(up, up)
