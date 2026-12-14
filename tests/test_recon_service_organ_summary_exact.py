"""Exact values for `recon_service._organ_summary`, the organ-fidelity cell of the method board.

Scored rows (an honest 0.0 included, a scored row with no value left out) are averaged and
rounded to three places, with the attribute detail of the first scored row and no note; with no
scored row, the first no-reference row gives the note (or a stock one) and the detail; with
neither, the method is N/A. Detail that is not JSON is named
in the note and logged. Rows are plain OrganMetric
objects; nothing is stored.
"""

from __future__ import annotations

import pytest


from app import recon_service
from app.models import OrganMetric


def om(status, fidelity=None, *, attributes="{}", note="", output_id=None):
    return OrganMetric(
        status=status,
        botanical_fidelity=fidelity,
        attributes=attributes,
        note=note,
        output_id=output_id,
    )


NA = {"organ_fidelity": None, "organ_note": "", "organ_attributes": {}}


def test_scored_rows_are_averaged_with_the_first_scored_rows_detail():
    rows = [
        om("error", 0.9, attributes='{"err": 1}'),
        om("no_reference", note="not modeled", attributes='{"nr": 1}'),
        om("scored", 0.1234, attributes='{"first": 1}'),  # first scored row: its detail is shown
        om("scored", None, attributes='{"second": 2}'),  # no value: left out of the mean
        om("scored", 0.5),
        om("scored", 0.0),  # a real structural gap: averaged in
    ]
    assert recon_service._organ_summary(rows) == {
        "organ_fidelity": 0.208,
        "organ_note": "",
        "organ_attributes": {"first": 1},
    }


def test_no_reference_rows_give_the_first_rows_note_or_a_stock_one():
    rows = [
        om("error", None),
        om("no_reference", note="species not modeled", attributes='{"c": 3}'),
        om("no_reference", note="second", attributes='{"d": 4}'),
    ]
    assert recon_service._organ_summary(rows) == {
        "organ_fidelity": None,
        "organ_note": "species not modeled",
        "organ_attributes": {"c": 3},
    }
    assert recon_service._organ_summary([om("no_reference"), om("no_reference", note="x")]) == {
        "organ_fidelity": None,
        "organ_note": "no botanical reference",
        "organ_attributes": {},
    }


def test_no_scored_or_no_reference_row_is_not_applicable():
    assert recon_service._organ_summary([]) == NA
    assert recon_service._organ_summary([om("error", 0.4, attributes='{"e": 1}')]) == NA
    # Positive control: the same value under a scored status is a cell.
    assert recon_service._organ_summary([om("scored", 0.4, attributes='{"e": 1}')]) == {
        "organ_fidelity": 0.4,
        "organ_note": "",
        "organ_attributes": {"e": 1},
    }


@pytest.mark.parametrize(
    ("bad", "says"),
    [
        ("{not json", "is not valid JSON"),
        # Valid JSON that is not an object reached the board's detail as-is.
        ("[1, 2]", "is a list, not an object"),
        ("5", "is a int, not an object"),
    ],
)
def test_detail_that_is_not_json_is_named_in_the_cell_and_logged(caplog, bad, says):
    """It used to read as no attributes, so the board's explain-detail went blank silently.
    Raising instead 500'd the whole recon board over one row. The cell now names the output
    in its note and the failure is logged at ERROR; the fidelity is unaffected."""
    with caplog.at_level("ERROR", logger="app.recon_service"):
        cell = recon_service._organ_summary([om("scored", 0.4, attributes=bad, output_id=7)])
    assert cell["organ_fidelity"] == 0.4 and cell["organ_attributes"] == {}
    assert cell["organ_note"].startswith(f"output 7: OrganMetric.attributes {says}")
    assert any(
        r.levelname == "ERROR" and "output 7: OrganMetric.attributes" in r.getMessage()
        for r in caplog.records
    )


def test_absent_detail_reads_as_empty():
    assert recon_service._organ_summary([om("no_reference", attributes=None, note="n")]) == {
        "organ_fidelity": None,
        "organ_note": "n",
        "organ_attributes": {},
    }
