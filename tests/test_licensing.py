import pytest

from app.licensing import REDISTRIBUTABLE_LICENSES, normalize_license


def test_space_forms_map_to_spdx():
    assert normalize_license("CC-BY 4.0") == "CC-BY-4.0"
    assert normalize_license("CC BY 4.0") == "CC-BY-4.0"
    assert normalize_license("CC0 1.0") == "CC0-1.0"
    assert normalize_license("CC0") == "CC0-1.0"
    assert normalize_license("CC-BY-SA 4.0") == "CC-BY-SA-4.0"
    assert normalize_license("CC-BY 3.0") == "CC-BY-3.0"


def test_objaverse_codes():
    assert normalize_license("by") == "CC-BY-4.0"
    assert normalize_license("cc0") == "CC0-1.0"
    assert normalize_license("by-sa") == "CC-BY-SA-4.0"


def test_already_spdx_unchanged():
    assert normalize_license("CC-BY-4.0") == "CC-BY-4.0"
    assert normalize_license("CC0-1.0") == "CC0-1.0"


def test_nc_nd_normalize_but_stay_nonredistributable():
    from app.public_export import REDISTRIBUTABLE_LICENSES

    assert normalize_license("CC-BY-NC-ND 4.0") == "CC-BY-NC-ND-4.0"
    assert normalize_license("by-nc") == "CC-BY-NC-4.0"
    assert normalize_license("CC-BY-NC-ND-4.0") not in REDISTRIBUTABLE_LICENSES
    assert normalize_license("CC-BY-NC-4.0") not in REDISTRIBUTABLE_LICENSES


def test_one_redistribution_allowlist_for_outputs_and_reference_photos():
    """Outputs and recon input photos are gated by the SAME question -- may we redistribute this?
    export_public only runs the reference gate when posture == 'redistribute'. The two gates were
    hand-maintained literals that drifted in BOTH directions (the export set had CC-BY-2.0 /
    PUBLIC-DOMAIN / ODbL-1.0 the reference set lacked; the reference set had CC-BY-SA-3.0 the
    export set lacked), and nothing failed. They must be the same object, not equal copies."""
    from app import public_export, reference_provenance
    from app.licensing import REDISTRIBUTABLE_LICENSES

    assert public_export.REDISTRIBUTABLE_LICENSES is REDISTRIBUTABLE_LICENSES
    assert reference_provenance.REDISTRIBUTABLE_LICENSES is REDISTRIBUTABLE_LICENSES


def test_allowlist_admits_only_free_redistributable_licenses():
    """Every member permits redistribution (attribution/share-alike are conditions, not bars).
    NC and ND do bar it, so they must never appear."""
    from app.licensing import REDISTRIBUTABLE_LICENSES

    assert REDISTRIBUTABLE_LICENSES == {
        "CC0-1.0",
        "PUBLIC-DOMAIN",
        "CC-BY-2.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC-BY-SA-3.0",
        "CC-BY-SA-4.0",
        "ODbL-1.0",
    }
    assert not [x for x in REDISTRIBUTABLE_LICENSES if "-NC" in x or "-ND" in x]


def test_none_and_freeform():
    assert normalize_license(None) is None
    assert normalize_license("") is None
    # a wordy provider string is not laundered into an allowlisted id
    assert normalize_license("Hunyuan3D v2 (fal) generated-asset terms") not in {
        "CC-BY-4.0",
        "CC0-1.0",
    }


# ------------------------------------------------------------------ idempotence
# A normalized label is stored back (scripts/backfill_licenses.py, documented idempotent) and
# normalized again by every export gate, so normalize(normalize(x)) must be normalize(x). The
# short-code lookup ran BEFORE the parenthetical was stripped and the separators collapsed, and
# matched a lowercasing of the raw text rather than of the output: "by (Sketchfab)" came out as
# "BY", which the next pass maps to CC-BY-4.0, so the gate's answer depended on how many times
# the backfill had run. Found by the Hypothesis pass in tests/test_property_fuzz.py.


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("by (Sketchfab, a-user)", "CC-BY-4.0"),
        ("by-sa (author)", "CC-BY-SA-4.0"),
        ("by_sa", "CC-BY-SA-4.0"),
        ("BY SA", "CC-BY-SA-4.0"),
        ("by-nc (Sketchfab)", "CC-BY-NC-4.0"),
        ("by-ſa", "CC-BY-SA-4.0"),  # LATIN SMALL LONG S uppercases to S
        ("CC BY 4.0 (note\nacross lines)", "CC-BY-4.0"),
        ("(no license given)", None),
    ],
)
def test_a_label_normalizes_in_one_pass_to_what_a_second_pass_leaves(raw, expected):
    assert normalize_license(raw) == expected
    assert normalize_license(normalize_license(raw)) == expected


@pytest.mark.parametrize(
    "raw", ["CC-BY 4.0", "CC0", "by", "by-nc-nd", "PUBLIC DOMAIN", "All Rights Reserved"]
)
def test_labels_that_already_normalized_in_one_pass_are_unchanged(raw):
    """Positive control: the forms the old order already got right still give the same id."""
    once = normalize_license(raw)
    assert normalize_license(once) == once
    assert (
        once
        == {
            "CC-BY 4.0": "CC-BY-4.0",
            "CC0": "CC0-1.0",
            "by": "CC-BY-4.0",
            "by-nc-nd": "CC-BY-NC-ND-4.0",
            "PUBLIC DOMAIN": "PUBLIC-DOMAIN",
            "All Rights Reserved": "ALL-RIGHTS-RESERVED",
        }[raw]
    )


# Every gate asks `normalize_license(x) in REDISTRIBUTABLE_LICENSES`, so an allowlisted id that
# does not normalize to itself can never pass. Uppercasing turned "ODbL-1.0" into "ODBL-1.0":
# the entry was allowlisted and unreachable.
@pytest.mark.parametrize("spdx", sorted(REDISTRIBUTABLE_LICENSES))
def test_every_allowlisted_id_normalizes_to_itself(spdx):
    assert normalize_license(spdx) == spdx
    assert normalize_license(spdx.lower()) == spdx
    assert normalize_license(spdx.upper().replace("-", " ")) == spdx


@pytest.mark.parametrize("raw", ["odbl-1.0 (OpenStreetMap)", "ODbL 1.0", "ODBL_1.0"])
def test_loose_odbl_labels_reach_the_allowlisted_id(raw):
    assert normalize_license(raw) == "ODbL-1.0"


@pytest.mark.parametrize("raw", ["CC-BY-NC 4.0", "by-nd", "CC BY-NC-SA 4.0", "ODbL-NC-1.0"])
def test_canonical_casing_still_admits_no_nc_or_nd_label(raw):
    """Positive control: the case-fold only restores an allowlisted id's own spelling."""
    assert normalize_license(raw) not in REDISTRIBUTABLE_LICENSES
