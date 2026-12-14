"""Exact-value test for app.fidelity.fidelity_scorecard (mutation sweep, #195).

The scorecard is compared whole with a literal worked out by hand. The inputs are held in
memory: the completeness rows and display names are monkeypatched on `app.service`, and the
three tables the function reads are lists behind a stand-in `db.query(Model).all()`. Every
score is a power-of-two fraction so each mean is exact in floating point.

The input order is chosen so each rule is visible: the first row's generator has no
paradigm (skipped, and nothing after it may be lost), two pairs of paradigms tie on
pct_complete and were seen in the opposite order to the one the mean score ranks them in,
and the taxon that sorts first is seen last.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

from app import fidelity, service
from app.models import Generator, Metric, TraitScore


class _DB:
    def __init__(self, tables):
        self._tables = tables

    def query(self, model):
        rows = self._tables[model]
        return NS(all=lambda: list(rows))


def _answers_for(db, value):
    """A service stub that answers only when handed the board's own session."""

    def stub(got):
        assert got is db
        return value

    return stub


def _comp(output_id, taxon, generator_id, category, score):
    return {
        "output_id": output_id,
        "taxon": taxon,
        "generator_id": generator_id,
        "category": category,
        "score": score,
    }


ZEA = "Zea mays"
ARA = "Arabidopsis thaliana"

_COMP = [
    _comp(100, ZEA, 3, "complete", 1.0),  # generator 3 has paradigm "": skipped
    _comp(101, None, 1, "complete", 1.0),  # no taxon: skipped
    _comp(102, ZEA, None, "complete", 1.0),  # no generator: skipped
    _comp(103, ZEA, 99, "complete", 1.0),  # generator not in the table: skipped
    # novel_paradigm (not in paradigms.DISPLAY_NAMES), seen before procedural_llm
    _comp(6, ZEA, 6, "complete", 0.125),
    _comp(7, ZEA, 6, "partial-organism", 0.125),
    # procedural_llm, its generator has no display name
    _comp(4, ZEA, 5, "complete", 0.5),
    _comp(5, ZEA, 5, "fragment", 0.25),
    # video, every score NULL
    _comp(8, ZEA, 7, "complete", None),
    _comp(9, ZEA, 7, "fragment", None),
    # image_recon across two generators, one NULL score; the best (output 1) is not first
    _comp(3, ZEA, 2, "fragment", 0.25),
    _comp(2, ZEA, 2, "complete", None),
    _comp(1, ZEA, 1, "complete", 0.75),
    # capture_scan is the reference, not a ranked row
    _comp(10, ZEA, 4, "complete", 1.0),
    _comp(11, ARA, 4, "fragment", 0.5),
]

_TABLES = {
    Generator: [
        NS(id=1, paradigm="image_recon"),
        NS(id=2, paradigm="image_recon"),
        NS(id=3, paradigm=""),
        NS(id=4, paradigm="capture_scan"),
        NS(id=5, paradigm="procedural_llm"),
        NS(id=6, paradigm="novel_paradigm"),
        NS(id=7, paradigm="video"),
    ],
    Metric: [
        NS(output_id=1, fscore=0.5),
        NS(output_id=3, fscore=None),  # a NULL value is not coverage
        NS(output_id=4, fscore=0.25),
        NS(output_id=500, fscore=0.875),  # not a completeness row: never read
    ],
    TraitScore: [
        NS(output_id=2, botanical_accuracy=0.75),
        NS(output_id=3, botanical_accuracy=0.25),
        NS(output_id=8, botanical_accuracy=None),
    ],
}

_NAMES = {1: "Recon One", 2: "Recon Two", 4: "Scan Rig", 6: "Novel", 7: "Vid"}

_AXES_META = [
    {
        "key": "completeness",
        "label": "Completeness",
        "badge": "validated (binary κ=0.64)",
        "primary": True,
    },
    {
        "key": "geometry",
        "label": "Geometry (F-score)",
        "badge": "geometric proxy — weak (SP4)",
        "primary": False,
    },
    {
        "key": "trait",
        "label": "Trait fidelity",
        "badge": "experimental (κ-negative)",
        "primary": False,
    },
]


def _row(paradigm, label, n, pct, mean, geom, n_geom, tr, n_tr, best_name, best_score):
    return {
        "paradigm": paradigm,
        "paradigm_label": label,
        "n": n,
        "completeness": {"pct_complete": pct, "mean_score": mean, "n": n},
        "geometry": {"mean_fscore": geom, "n": n_geom},
        "trait": {"mean_accuracy": tr, "n": n_tr},
        "best_model": {"name": best_name, "score": best_score},
    }


def test_fidelity_scorecard_whole_board(monkeypatch):
    db = _DB(_TABLES)
    monkeypatch.setattr(service, "completeness_rows", _answers_for(db, list(_COMP)))
    monkeypatch.setattr(service, "generator_display_names", _answers_for(db, dict(_NAMES)))

    assert fidelity.fidelity_scorecard(db) == {
        "axes_meta": _AXES_META,
        "taxa": [
            {
                "taxon": ARA,
                "rows": [],
                "reference": [
                    _row(
                        "capture_scan",
                        "Scan / capture",
                        1,
                        0.0,
                        0.5,
                        None,
                        0,
                        None,
                        0,
                        "Scan Rig",
                        0.5,
                    ),
                ],
            },
            {
                "taxon": ZEA,
                "rows": [
                    # 2 of 3 complete; the best is output 1 (0.75), never the NULL score
                    _row(
                        "image_recon",
                        "Image→3D reconstruction",
                        3,
                        2 / 3,
                        0.5,
                        0.5,
                        1,
                        0.5,
                        2,
                        "Recon One",
                        0.75,
                    ),
                    # pct 0.5 ties: ranked by mean score, 0.375 > 0.125 > NULL (as 0.0)
                    _row(
                        "procedural_llm",
                        "LLM procedural (code-gen)",
                        2,
                        0.5,
                        0.375,
                        0.25,
                        1,
                        None,
                        0,
                        "5",
                        0.5,
                    ),
                    _row(
                        "novel_paradigm",
                        "novel_paradigm",
                        2,
                        0.5,
                        0.125,
                        None,
                        0,
                        None,
                        0,
                        "Novel",
                        0.125,
                    ),
                    _row("video", "Video→3D / 4D", 2, 0.5, None, None, 0, None, 0, "Vid", None),
                ],
                "reference": [
                    _row(
                        "capture_scan",
                        "Scan / capture",
                        1,
                        1.0,
                        1.0,
                        None,
                        0,
                        None,
                        0,
                        "Scan Rig",
                        1.0,
                    ),
                ],
            },
        ],
    }


def test_fidelity_scorecard_with_no_completeness_rows_is_an_empty_board(monkeypatch):
    db = _DB(_TABLES)
    monkeypatch.setattr(service, "completeness_rows", _answers_for(db, []))
    monkeypatch.setattr(service, "generator_display_names", _answers_for(db, dict(_NAMES)))
    assert fidelity.fidelity_scorecard(db) == {"axes_meta": _AXES_META, "taxa": []}
    # Positive control: the same tables with rows give a board.
    monkeypatch.setattr(
        service, "completeness_rows", _answers_for(db, [_comp(1, ZEA, 1, "complete", 0.75)])
    )
    assert fidelity.fidelity_scorecard(db)["taxa"] == [
        {
            "taxon": ZEA,
            "rows": [
                _row(
                    "image_recon",
                    "Image→3D reconstruction",
                    1,
                    1.0,
                    0.75,
                    0.5,
                    1,
                    None,
                    0,
                    "Recon One",
                    0.75,
                ),
            ],
            "reference": [],
        }
    ]
