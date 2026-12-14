"""Exact behaviour of `dgen.score_glb`, which renders one D-Gen round and scores it (#195).

The old test read four fields of the result through stub clients that ignored what they were
sent. Here the capture seam, the trait judge and the completeness scorer are recorders (no
Blender, browser or VLM runs), the inventory is a small one written for the test, and every
recorded call and the whole returned dict are compared with literals.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import pytest
from PIL import Image

from app import completeness, organ_inventory, traits
from app.dgen import score_glb
from app.organ_inventory import Organ, TaxonInventory

TILES = [(10, 0, 0), (0, 20, 0), (0, 0, 30), (40, 40, 0), (50, 0, 50), (0, 60, 60)]

INV = TaxonInventory(
    taxon="Testus plantus",
    organs=(
        Organ("axis", "a stem", True),
        Organ("leaf", "leaves", True),
        Organ("root", "roots", True),
        Organ("flower", "flowers", False),
    ),
)

TRAIT_ROWS = [
    {"trait_key": "t1", "verdict": "present_correct"},
    {"trait_key": "t2", "verdict": "absent"},
    {"trait_key": "t3", "verdict": "not_assessable"},
    {"trait_key": "t4", "verdict": "present_correct"},
]

ORGANS = [
    {"key": "axis", "status": "present"},
    {"key": "leaf", "status": "absent"},  # required but not present: missing
    {"key": "flower"},  # optional, no status
    {"key": "root", "status": "present"},
]


def _capture_recorder(calls):
    def capture(glb_abs, azimuths, elev):
        calls.append(("capture", glb_abs, list(azimuths), elev))
        out = []
        for i, _ in enumerate(azimuths):
            buf = io.BytesIO()
            Image.new("RGB", (3, 2), TILES[i % len(TILES)]).save(buf, format="PNG")
            out.append(buf.getvalue())
        return out

    return capture


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    def check_traits(client, *, species, prompt, sheet_b64, traits):  # noqa: A002
        calls.append(("traits", client, species, prompt, sheet_b64, traits))
        return [dict(r) for r in TRAIT_ROWS]

    def score_completeness(client, sheet_png, *, inventory):
        calls.append(("completeness", client, sheet_png, inventory))
        return {"organs_present": [dict(o) for o in ORGANS], "note": "n"}

    def inventory_for(taxon):
        calls.append(("inventory", taxon))
        return INV

    monkeypatch.setattr(traits, "check_traits", check_traits)
    monkeypatch.setattr(completeness, "score_completeness", score_completeness)
    monkeypatch.setattr(organ_inventory, "inventory_for", inventory_for)
    return calls


def test_default_condition_renders_scores_and_returns_every_field(recorded):
    rubric = [{"key": "t1", "expected": "x"}]
    out = score_glb(
        Path("/r/round.glb"),
        taxon="Testus plantus",
        prompt="a test plant",
        traits=rubric,
        capture_multi=_capture_recorder(recorded),
        trait_client="TRAIT-CLIENT",
        completeness_client="COMP-CLIENT",
    )
    sheet = out["sheet_png"]
    im = Image.open(io.BytesIO(sheet))
    assert im.format == "PNG" and im.size == (6, 4)
    assert [im.getpixel((x, y)) for y in (0, 2) for x in (0, 3)] == TILES[:4]

    assert recorded == [
        ("capture", "/r/round.glb", [0, 90, 180, 270], 70),
        (
            "traits",
            "TRAIT-CLIENT",
            "Testus plantus",
            "a test plant",
            base64.b64encode(sheet).decode(),
            rubric,
        ),
        ("inventory", "Testus plantus"),
        ("completeness", "COMP-CLIENT", sheet, INV),
    ]
    assert out == {
        "fidelity": 2 / 3,
        "n_correct": 2,
        "n_assessable": 3,
        "trait_results": TRAIT_ROWS,
        "completeness_category": "partial-organism",
        "completeness_score": 2 / 3,
        "completeness_missing_organs": ["leaf"],
        "completeness_organs_present": ORGANS,
        "sheet_png": sheet,
    }


def test_named_condition_and_a_complete_plant(recorded, monkeypatch):
    monkeypatch.setattr(
        completeness,
        "score_completeness",
        lambda client, png, *, inventory: {
            "organs_present": [
                {"key": "axis", "status": "present"},
                {"key": "leaf", "status": "present"},
                {"key": "root", "status": "present"},
            ],
            "note": "",
        },
    )
    out = score_glb(
        "/r/one.glb",
        taxon="Testus plantus",
        prompt="p",
        traits=[],
        capture_multi=_capture_recorder(recorded),
        trait_client=None,
        completeness_client=None,
        condition="single",
    )
    assert recorded[0] == ("capture", "/r/one.glb", [30], 75)
    assert Image.open(io.BytesIO(out["sheet_png"])).size == (3, 2)
    assert (
        out["completeness_category"],
        out["completeness_score"],
        out["completeness_missing_organs"],
    ) == ("complete", 1.0, [])
