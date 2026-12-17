"""input_verify: one bad output or one bad panel entry must not decide the whole scan.

`scan_and_flag` runs over every visible recon output (the GPU backfill in
scripts/verify_input_subjects.py), and `record_flag` leaves the commit to it. Before this fix,
one output whose meta_json did not parse, or parsed to something other than an object, or
whose input photo the classifier could not decode, raised out of the loop. The dry-run's triage
list was lost, and on `--apply` every flag recorded before that row was rolled back with the
session. Now the bad row is logged at ERROR naming it and left out; every other row is
classified, triaged and flagged as before.

`verify_input_subject` sent a caller's panel with duplicate taxa straight to the classifier,
which ranks every panel entry. A claimed taxon listed twice became its own runner-up, so the
margin was 0 and any `min_margin` refused a correct, confident match.

No model is loaded: `species_id._logits` (torch + open_clip) is replaced by a fake that decodes
the photo with the real Pillow call it makes, then scores each label from a script. The real
`reference_qa.species_matches` and `species_id.classify_species` run on top of it.
"""

from __future__ import annotations

import io
import json
import logging

import numpy as np
import pytest
from PIL import Image
from sqlalchemy import select

from app import input_verify, species_id
from app.models import OutputFlag
from app.organ_inventory import ORGAN_INVENTORY
from tests import _service_db as sdb

_BUNDLE = object()


def _png(color=(10, 200, 30), size=(4, 4)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


GOOD_PNG = _png()
NOT_AN_IMAGE = b"<html><body>404 Not Found</body></html>"
TRUNCATED_PNG = GOOD_PNG[: len(GOOD_PNG) // 2]


def fake_logits(scores: dict[str, float]):
    """A stand-in for species_id._logits: the same Pillow decode, then a scripted score per
    taxon (labels are 'a photo of {taxon}.'); an unscripted taxon scores 0."""

    def _logits(bundle, png, labels):
        Image.open(io.BytesIO(png)).convert("RGB")
        return np.array([scores.get(lab[len("a photo of ") : -1], 0.0) for lab in labels])

    return _logits


@pytest.fixture
def db():
    s = sdb.new_db()
    yield s
    sdb.close_db(s)


def _flag_ids(db):
    return [
        f.output_id
        for f in db.execute(
            select(OutputFlag).where(OutputFlag.session_id == input_verify.INPUT_SUBJECT_SESSION)
        ).scalars()
    ]


def _scan(db, monkeypatch, rows, *, apply, scores=None):
    """rows: [(meta_json, png bytes or None)] in id order. Every output claims Zea mays and the
    classifier reads every decodable photo as Solanum lycopersicum (in the default panel), so
    every classified row is a mismatch."""
    monkeypatch.setattr(
        species_id,
        "_logits",
        fake_logits(scores or {"Solanum lycopersicum": 5.0, "Zea mays": 1.0}),
    )
    c = sdb.cat(db, "plants")
    t = sdb.task(db, c, "recon")
    g = sdb.gen(db, "g1")
    outs = [sdb.out(db, t, g, meta_json=meta) for meta, _ in rows]
    db.commit()
    pngs = {f"in/{o.id}.png": png for o, (_, png) in zip(outs, rows)}
    triage = input_verify.scan_and_flag(
        db,
        bundle=_BUNDLE,
        resolve_png=pngs.get,
        taxon_of=lambda o: "Zea mays",
        apply=apply,
    )
    db.rollback()  # whatever the scan did not commit is gone, as when the script's session closes
    return [o.id for o in outs], triage


def _meta(i):
    return json.dumps({"input_image": f"in/{i}.png"})


# --- one bad output among good ones ----------------------------------------------------------


@pytest.mark.parametrize(
    "bad_meta",
    [
        pytest.param("{not json", id="invalid-json"),
        pytest.param('["in/x.png"]', id="json-list"),
        pytest.param('"in/x.png"', id="json-string"),
        pytest.param("7", id="json-number"),
        pytest.param("true", id="json-true"),
    ],
)
def test_an_unreadable_meta_row_is_left_out_and_the_rest_is_flagged(
    db, monkeypatch, caplog, bad_meta
):
    # ids are 1, 2, 3 in this private database; the bad row sits between two good ones
    rows = [(_meta(1), GOOD_PNG), (bad_meta, GOOD_PNG), (_meta(3), GOOD_PNG)]
    with caplog.at_level(logging.ERROR, logger="app.input_verify"):
        ids, triage = _scan(db, monkeypatch, rows, apply=True)
    assert [t["output_id"] for t in triage] == [ids[0], ids[2]]
    assert _flag_ids(db) == [ids[0], ids[2]]
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and f"output {ids[1]}" in errors[0].getMessage()


@pytest.mark.parametrize(
    "bad_png",
    [
        pytest.param(NOT_AN_IMAGE, id="html-error-page"),
        pytest.param(TRUNCATED_PNG, id="truncated-png"),
        pytest.param(b"", id="empty"),
        pytest.param("bomb", id="decompression-bomb"),
    ],
)
def test_an_undecodable_photo_is_left_out_and_the_rest_is_flagged(db, monkeypatch, caplog, bad_png):
    if bad_png == "bomb":
        # A photo over twice Pillow's pixel cap raises DecompressionBombError (not an OSError).
        # The cap is lowered for the test so a 64x64 photo trips it and the 4x4 ones do not.
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
        bad_png = _png(size=(64, 64))
    rows = [(_meta(1), GOOD_PNG), (_meta(2), bad_png), (_meta(3), GOOD_PNG)]
    with caplog.at_level(logging.ERROR, logger="app.input_verify"):
        ids, triage = _scan(db, monkeypatch, rows, apply=True)
    assert [t["output_id"] for t in triage] == [ids[0], ids[2]]
    assert _flag_ids(db) == [ids[0], ids[2]]
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert f"output {ids[1]}" in errors[0].getMessage()
    assert "in/2.png" in errors[0].getMessage()


def test_a_dry_run_still_returns_the_triage_around_a_bad_row(db, monkeypatch):
    rows = [(_meta(1), GOOD_PNG), ("{not json", GOOD_PNG), (_meta(3), NOT_AN_IMAGE)]
    rows.append((_meta(4), GOOD_PNG))
    ids, triage = _scan(db, monkeypatch, rows, apply=False)
    # softmax over the default panel: tomato 5, maize 1, every other inventoried taxon 0
    others = len(ORGAN_INVENTORY) - 2
    prob = round(float(np.exp(5) / (np.exp(5) + np.exp(1) + others)), 3)
    assert 0 < prob < 1
    assert triage == [
        {
            "output_id": i,
            "input_image": f"in/{i}.png",
            "claimed": "Zea mays",
            "reads_as": "Solanum lycopersicum",
            "prob": prob,
        }
        for i in (ids[0], ids[3])
    ]
    assert _flag_ids(db) == []


def test_positive_control_every_good_row_is_classified_and_flagged(db, monkeypatch, caplog):
    rows = [(_meta(i), GOOD_PNG) for i in (1, 2, 3)]
    with caplog.at_level(logging.ERROR, logger="app.input_verify"):
        ids, triage = _scan(db, monkeypatch, rows, apply=True)
    assert [t["output_id"] for t in triage] == ids
    assert _flag_ids(db) == ids
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


def test_a_failure_that_is_not_the_photo_still_stops_the_scan(db, monkeypatch):
    """Only a photo that cannot be decoded is the row's fault. A broken model (here a CUDA
    out-of-memory, a RuntimeError) would fail every row the same way; logging it once per row
    would turn the sweep into "0 mismatches", so it still raises."""

    def boom(bundle, png, labels):
        raise RuntimeError("CUDA out of memory")

    c = sdb.cat(db, "plants")
    t = sdb.task(db, c, "recon")
    g = sdb.gen(db, "g1")
    sdb.out(db, t, g, meta_json=_meta(1))
    db.commit()
    monkeypatch.setattr(species_id, "_logits", boom)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        input_verify.scan_and_flag(
            db,
            bundle=_BUNDLE,
            resolve_png=lambda rel: GOOD_PNG,
            taxon_of=lambda o: "Zea mays",
            apply=True,
        )


def test_falsy_meta_still_means_no_input_photo(db, monkeypatch, caplog):
    """Positive control for the meta check: empty, null, [] and {} rows carry no input photo,
    as before, and are skipped without an error."""
    rows = [("", None), ("null", None), ("[]", None), ("{}", None), (_meta(5), GOOD_PNG)]
    with caplog.at_level(logging.ERROR, logger="app.input_verify"):
        ids, triage = _scan(db, monkeypatch, rows, apply=False)
    assert [t["output_id"] for t in triage] == [ids[4]]
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


# --- duplicate panel entries -----------------------------------------------------------------


def test_a_claim_listed_twice_in_the_panel_is_not_its_own_runner_up(monkeypatch):
    monkeypatch.setattr(
        species_id, "_logits", fake_logits({"Zea mays": 6.0, "Sorghum bicolor": 1.0})
    )
    r = input_verify.verify_input_subject(
        _BUNDLE,
        GOOD_PNG,
        claimed_taxon="Zea mays",
        panel=["Zea mays", "Sorghum bicolor", "Zea mays"],
        min_margin=0.5,
    )
    assert r["top"] == "Zea mays"
    assert r["margin"] > 0.5
    assert r["ok"] is True


def test_a_duplicated_panel_reads_the_same_as_the_panel_without_duplicates(monkeypatch):
    monkeypatch.setattr(
        species_id,
        "_logits",
        fake_logits({"Zea mays": 3.0, "Sorghum bicolor": 2.0, "Rosa": 0.5}),
    )
    once = input_verify.verify_input_subject(
        _BUNDLE, GOOD_PNG, claimed_taxon="Rosa", panel=["Zea mays", "Sorghum bicolor"]
    )
    dup = input_verify.verify_input_subject(
        _BUNDLE,
        GOOD_PNG,
        claimed_taxon="Rosa",
        panel=["Zea mays", "Sorghum bicolor", "Sorghum bicolor", "Zea mays"],
    )
    assert dup == once
    assert once["top"] == "Zea mays" and once["ok"] is False


def test_positive_control_a_unique_panel_passes_a_confident_match(monkeypatch):
    monkeypatch.setattr(
        species_id, "_logits", fake_logits({"Zea mays": 6.0, "Sorghum bicolor": 1.0})
    )
    r = input_verify.verify_input_subject(
        _BUNDLE,
        GOOD_PNG,
        claimed_taxon="Zea mays",
        panel=["Zea mays", "Sorghum bicolor"],
        min_margin=0.5,
    )
    assert r["ok"] is True and r["top"] == "Zea mays"
