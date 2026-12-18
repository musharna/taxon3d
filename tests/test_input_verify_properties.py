"""Hypothesis properties of app/input_verify.py's documented invariants.

- verify_input_subject sends the classifier a panel that holds the claim exactly once and no
  taxon twice, in the caller's order (the claim first when the caller left it out), and never
  changes the caller's list.
- Its verdict is ok exactly when the claim is the classifier's top-1 and wins by at least
  `min_margin`; listing a taxon more than once does not change the verdict.
- scan_and_flag never lets one row decide the scan: whatever mix of good, unreadable,
  undecodable, photo-less, claim-less and hidden outputs it meets, it triages exactly the
  readable mismatches in id order and, with apply, flags exactly those.

No model is loaded: species_id._logits is replaced by a fake that does the real Pillow decode
and scores labels from a script. Derandomized, bounded, no example database.
"""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image
from sqlalchemy import select

from app import input_verify, species_id
from app.models import OutputFlag
from app.organ_inventory import ORGAN_INVENTORY
from tests import _service_db as sdb

PROPS = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

_BUNDLE = object()
# A small alphabet so generated panels repeat taxa; one entry is not inventoried, one is unicode.
TAXA = ["Zea mays", "Solanum lycopersicum", "Rosa", "Pinus sylvestris", "Ophrys apifera ×"]


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (1, 2, 3)).save(buf, format="PNG")
    return buf.getvalue()


GOOD_PNG = _png()


def _fake_logits(scores):
    def _logits(bundle, png, labels):
        Image.open(io.BytesIO(png)).convert("RGB")
        return np.array([scores.get(lab[len("a photo of ") : -1], 0.0) for lab in labels])

    return _logits


# --- the panel sent to the classifier --------------------------------------------------------


@PROPS
@given(
    panel=st.one_of(st.none(), st.lists(st.sampled_from(TAXA), max_size=8)),
    claim=st.sampled_from(TAXA),
    margin=st.floats(min_value=-1, max_value=1, allow_nan=False),
)
def test_the_panel_holds_the_claim_once_and_no_taxon_twice(panel, claim, margin):
    sent = []

    def fake(bundle, png, *, claimed_taxon, panel, min_margin):
        sent.append((claimed_taxon, list(panel), min_margin))
        return {"ok": True, "top": claimed_taxon, "prob": 1.0, "margin": 1.0}

    before = None if panel is None else list(panel)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("app.reference_qa.species_matches", fake)
        input_verify.verify_input_subject(
            _BUNDLE, GOOD_PNG, claimed_taxon=claim, panel=panel, min_margin=margin
        )
    (got_claim, got, got_margin) = sent[0]
    assert got_claim == claim and got_margin == margin
    assert got.count(claim) == 1
    assert len(got) == len(set(got))
    base = list(dict.fromkeys(panel or ORGAN_INVENTORY.keys()))
    assert got == (base if claim in base else [claim, *base])
    assert (None if panel is None else list(panel)) == before


# --- the verdict -----------------------------------------------------------------------------


@PROPS
@given(
    # Whole-number logits: a tie in the scores is then a tie after the softmax too (a float
    # such as -5e-213 ties with 0 once exponentiated, but not as a raw score).
    scores=st.dictionaries(st.sampled_from(TAXA), st.integers(-20, 20).map(float)),
    panel=st.lists(st.sampled_from(TAXA), min_size=1, max_size=8),
    claim=st.sampled_from(TAXA),
    margin=st.floats(min_value=0, max_value=1, allow_nan=False),
)
def test_ok_iff_the_claim_is_top_by_the_margin_and_duplicates_change_nothing(
    scores, panel, claim, margin
):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(species_id, "_logits", _fake_logits(scores))
        r = input_verify.verify_input_subject(
            _BUNDLE, GOOD_PNG, claimed_taxon=claim, panel=panel, min_margin=margin
        )
        once = input_verify.verify_input_subject(
            _BUNDLE,
            GOOD_PNG,
            claimed_taxon=claim,
            panel=list(dict.fromkeys(panel)),
            min_margin=margin,
        )
    assert r == once
    assert r["ok"] == (r["top"] == claim and r["margin"] >= margin)
    assert 0.0 <= r["prob"] <= 1.0 + 1e-9
    assert r["margin"] >= 0.0
    # the top-1 scores highest among the taxa the classifier saw
    seen = set(panel) | {claim}
    assert scores.get(r["top"], 0.0) == max(scores.get(t, 0.0) for t in seen)


# --- the scan --------------------------------------------------------------------------------

# Each row kind: (meta_json, png, claim, hidden). The classifier reads every decodable photo as
# Solanum lycopersicum, so a "Zea mays" claim is a mismatch and a tomato claim a match.
KINDS = {
    "mismatch": (True, "png", "Zea mays", False),
    "match": (True, "png", "Solanum lycopersicum", False),
    "bad_json": ("{oops", "png", "Zea mays", False),
    "json_list": ('["x"]', "png", "Zea mays", False),
    "no_image": (json.dumps({"variant": "a"}), "png", "Zea mays", False),
    "no_png": (True, None, "Zea mays", False),
    "undecodable": (True, b"\x00not an image", "Zea mays", False),
    "no_claim": (True, "png", None, False),
    "hidden": (True, "png", "Zea mays", True),
}


@PROPS
@given(kinds=st.lists(st.sampled_from(sorted(KINDS)), max_size=10), apply=st.booleans())
def test_the_scan_triages_exactly_the_readable_mismatches(kinds, apply):
    import datetime as dt

    db = sdb.new_db()
    try:
        c = sdb.cat(db, "plants")
        t = sdb.task(db, c, "recon")
        g = sdb.gen(db, "g1")
        outs, claims, pngs = [], {}, {}
        for i, kind in enumerate(kinds):
            meta, png, claim, hidden = KINDS[kind]
            rel = f"in/{i}.png"
            o = sdb.out(
                db,
                t,
                g,
                meta_json=json.dumps({"input_image": rel}) if meta is True else meta,
                hidden_at=dt.datetime(2026, 1, 1) if hidden else None,
            )
            outs.append(o)
            claims[o.id] = claim
            if png is not None:
                pngs[rel] = GOOD_PNG if png == "png" else png
        db.commit()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                species_id, "_logits", _fake_logits({"Solanum lycopersicum": 4.0, "Zea mays": 1.0})
            )
            triage = input_verify.scan_and_flag(
                db,
                bundle=_BUNDLE,
                resolve_png=pngs.get,
                taxon_of=lambda o: claims[o.id],
                apply=apply,
            )
        db.rollback()
        expected = [o.id for o, k in zip(outs, kinds) if k == "mismatch"]
        assert [r["output_id"] for r in triage] == expected
        assert all(r["claimed"] == "Zea mays" for r in triage)
        assert all(r["reads_as"] == "Solanum lycopersicum" for r in triage)
        flagged = db.execute(select(OutputFlag.output_id).order_by(OutputFlag.id)).scalars().all()
        assert flagged == (expected if apply else [])
        assert all(
            o.hidden_at is None
            for o, k in zip(outs, kinds)
            if k != "hidden"  # advisory: never auto-hides
        )
    finally:
        sdb.close_db(db)
