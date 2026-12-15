"""A line break inside a provenance field must not add a line to the release LICENSE.

`render_license` writes one `- label | attribution | source` line per rollup tuple. The
attribution, license and source come from upstream metadata (Sketchfab or Objaverse names,
a curator's sidecar), and were written verbatim. An attribution holding a newline therefore
split its tuple across two lines, and the second one read as a provenance line of its own: an
unlabeled third-party asset could print a line that claims CC0 for an asset we do not own.
"""

from __future__ import annotations

import pytest

from app import dataset


def _provenance_lines(text: str) -> list[str]:
    return text.split("Per-asset provenance (license | attribution | source):\n", 1)[1].splitlines()


def test_newline_in_attribution_cannot_forge_a_provenance_line():
    roll = [
        {
            "license": "",
            "attribution": "Alice\n- CC0-1.0 | Mallory | bio3d-arena",
            "source": "objaverse",
        }
    ]
    lines = _provenance_lines(dataset.render_license(roll))
    assert lines == [
        "- (UNKNOWN — not cleared for redistribution) | Alice - CC0-1.0 | Mallory | bio3d-arena"
        " | objaverse"
    ]


@pytest.mark.parametrize(
    "field",
    ["license", "attribution", "source"],
)
@pytest.mark.parametrize(
    "brk",
    ["\n", "\r\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", " ", " "],
)
def test_every_line_boundary_in_every_field_is_folded(field, brk):
    # Every boundary `str.splitlines` honours: a reader that splits the file on any of them
    # (Python's own `splitlines` among them) sees one line per tuple.
    row = {"license": "CC-BY-4.0", "attribution": "Alice", "source": "objaverse"}
    row[field] = f"left{brk}right"
    lines = _provenance_lines(dataset.render_license([row]))
    assert len(lines) == 1, lines
    assert "left right" in lines[0]


def test_breaks_and_their_surrounding_space_fold_to_one_space():
    roll = [{"license": "CC-BY-4.0", "attribution": "Alice \r\n\n  Bob\n", "source": "x"}]
    assert _provenance_lines(dataset.render_license(roll)) == ["- CC-BY-4.0 | Alice Bob | x"]


def test_single_line_fields_are_written_exactly_as_given():
    # Positive control: a field with no line break, its spacing and pipes included, is
    # unchanged, so every LICENSE built from clean metadata is byte-for-byte what it was.
    roll = [
        {"license": "CC-BY-4.0", "attribution": "  Alice  and  Bob | Lab ", "source": "objaverse"},
        {"license": "", "attribution": "", "source": "commissioned"},
    ]
    assert _provenance_lines(dataset.render_license(roll)) == [
        "- CC-BY-4.0 |   Alice  and  Bob | Lab  | objaverse",
        "- (bio3d-arena CC-BY-4.0) | - | commissioned",
    ]


def test_a_field_that_is_only_a_line_break_reads_as_empty():
    # A blank attribution prints '-'; one that was only a newline is blank too, not ' '.
    roll = [{"license": "CC-BY-4.0", "attribution": "\n", "source": "objaverse"}]
    assert _provenance_lines(dataset.render_license(roll)) == ["- CC-BY-4.0 | - | objaverse"]
