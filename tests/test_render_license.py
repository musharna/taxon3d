"""Exact-value tests for `app.dataset.render_license` (#195).

The release script writes this text verbatim as the bundle's LICENSE, so a test
compares the whole document, character for character, against text written out
by hand here. The older tests in `test_dataset_helpers.py` look for substrings,
which every reworded, recased or dropped line passed.
"""

from app import dataset
from app.public_export import _OWN_OUTPUT_PREFIXES, _OWN_OUTPUT_SOURCES

PREAMBLE = (
    "Taxon3D — Benchmark Dataset License\n"
    "\n"
    "Each 3D asset retains its original license and attribution, listed below. Assets\n"
    "authored by Taxon3D's own generation pipeline (source=bio3d-arena, commissioned,\n"
    "agentic:<model>, procedural:<generator>) are released CC-BY-4.0. Redistribution\n"
    "of any asset is bound by its stated license.\n"
    "\n"
    "Per-asset provenance (license | attribution | source):\n"
)


def _row(license="", attribution="", source=""):
    return {"license": license, "attribution": attribution, "source": source}


def test_an_empty_rollup_is_the_preamble_alone_ending_in_one_newline():
    assert dataset.render_license([]) == PREAMBLE


def test_a_stated_license_is_printed_as_given_with_its_attribution_and_source():
    roll = [_row("CC-BY-NC-4.0", "Smith Lab", "objaverse")]
    assert dataset.render_license(roll) == PREAMBLE + "- CC-BY-NC-4.0 | Smith Lab | objaverse\n"


def test_a_stated_license_wins_over_the_own_output_fallback():
    # Our own asset that does carry a label keeps the label, not the blanket text.
    roll = [_row("CC0-1.0", "Taxon3D", "commissioned")]
    assert dataset.render_license(roll) == PREAMBLE + "- CC0-1.0 | Taxon3D | commissioned\n"


def test_each_kind_of_own_output_with_no_license_is_released_cc_by():
    roll = [
        _row(source="bio3d-arena"),
        _row(source="commissioned"),
        _row(source="agentic:x-ai/grok-4.5"),
        _row(source="procedural:lsystem-fern"),
    ]
    assert dataset.render_license(roll) == PREAMBLE + (
        "- (bio3d-arena CC-BY-4.0) | - | bio3d-arena\n"
        "- (bio3d-arena CC-BY-4.0) | - | commissioned\n"
        "- (bio3d-arena CC-BY-4.0) | - | agentic:x-ai/grok-4.5\n"
        "- (bio3d-arena CC-BY-4.0) | - | procedural:lsystem-fern\n"
    )


def test_an_unlabelled_third_party_asset_is_not_cleared_while_our_own_is():
    # The refusal (UNKNOWN) and the valid path (our own output, CC-BY-4.0) in one
    # document: a fallback that read every blank license the same way fails one of them.
    # A blank source (license_rollup's "" for a NULL one) is not ours either.
    roll = [
        _row(source="objaverse"),
        _row(source="api:meshy"),
        _row(source=""),
        _row(source="agentic:claude"),
    ]
    assert dataset.render_license(roll) == PREAMBLE + (
        "- (UNKNOWN — not cleared for redistribution) | - | objaverse\n"
        "- (UNKNOWN — not cleared for redistribution) | - | api:meshy\n"
        "- (UNKNOWN — not cleared for redistribution) | - | \n"
        "- (bio3d-arena CC-BY-4.0) | - | agentic:claude\n"
    )


def test_a_missing_attribution_prints_a_dash_and_a_present_one_prints_itself():
    roll = [_row("CC-BY-4.0", "", "sketchfab"), _row("CC-BY-4.0", "-x-", "sketchfab")]
    assert dataset.render_license(roll) == PREAMBLE + (
        "- CC-BY-4.0 | - | sketchfab\n- CC-BY-4.0 | -x- | sketchfab\n"
    )


def test_rows_are_listed_one_per_line_in_the_order_given():
    roll = [
        _row("MIT", "B", "crops3d"),
        _row("Apache-2.0", "A", "objaverse"),
        _row(source="bio3d-arena"),
    ]
    lic = dataset.render_license(roll)
    assert lic.splitlines()[len(PREAMBLE.splitlines()) :] == [
        "- MIT | B | crops3d",
        "- Apache-2.0 | A | objaverse",
        "- (bio3d-arena CC-BY-4.0) | - | bio3d-arena",
    ]
    assert lic.endswith("bio3d-arena\n") and not lic.endswith("\n\n")


def test_the_declaration_names_every_source_the_ownership_predicate_accepts():
    # The declaration is literal text; is_own_output reads two constants. If a harness
    # is added to the constants and not to the text, its rows are released under a rule
    # the document does not state.
    declaration = PREAMBLE.split("Per-asset provenance")[0]
    for source in sorted(_OWN_OUTPUT_SOURCES):
        assert source in declaration, source
    for prefix in _OWN_OUTPUT_PREFIXES:
        assert prefix in declaration, prefix
    assert dataset.render_license([]).startswith(declaration)
