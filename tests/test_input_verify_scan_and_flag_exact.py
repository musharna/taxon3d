"""input_verify.scan_and_flag, pinned to its whole triage list and the flags it writes (#195).

Its only test read the suite's shared database and asked whether any triage row named its
output, so 25 of its mutants survived the nightly: which outputs are skipped (and whether a skip
ends the scan), the triage row's keys and rounding, the flag's session, reason and threshold,
the default margin and whether a dry run commits could all change unseen. The rows here live
in a private in-memory database, the classifier is a recorder answering from a script, and the
tests compare the whole triage list, every classifier call and every flag row with literals."""

from __future__ import annotations

import datetime as dt
import json

import pytest
from sqlalchemy import select

from app import flags, input_verify
from app.models import ModelOutput, OutputFlag
from tests import _service_db as sdb

_BUNDLE = object()

# What the classifier reads each claimed taxon's photo as: (ok, top, prob).
_VERDICTS = {
    "Zea mays": (False, "Sorghum bicolor", 0.123456),
    "Rosa": (True, "Rosa", 0.9),
    "Pinus sylvestris": (False, "Picea abies", 0.66666),
}


@pytest.fixture
def db():
    s = sdb.new_db()
    yield s
    sdb.close_db(s)


@pytest.fixture
def classify(monkeypatch):
    log = []

    def fake(bundle, png, *, claimed_taxon, min_margin):
        log.append((bundle, png, claimed_taxon, min_margin))
        ok, top, prob = _VERDICTS[claimed_taxon]
        return {"ok": ok, "top": top, "prob": prob, "margin": 0.5}

    monkeypatch.setattr(input_verify, "verify_input_subject", fake)
    return log


@pytest.fixture
def flag_calls(monkeypatch):
    log = []
    real = flags.record_flag

    def spy(db, output_id, session_id, reason, threshold):
        log.append((output_id, session_id, reason, threshold))
        return real(db, output_id, session_id, reason, threshold)

    monkeypatch.setattr(flags, "record_flag", spy)
    return log


def _world(db):
    """Outputs in id order: every kind of skip comes BEFORE a mismatch, so a skip that ended
    the scan would lose the mismatches after it."""
    c = sdb.cat(db, "plants")
    t = sdb.task(db, c, "recon")
    g = sdb.gen(db, "g1")

    def out(meta, **kw):
        return sdb.out(db, t, g, meta_json=meta, **kw)

    ids = {
        "empty_meta": out(""),
        "null_meta": out("null"),
        "no_image": out(json.dumps({"variant": "a"})),
        "blank_image": out(json.dumps({"input_image": ""})),
        "no_taxon": out(json.dumps({"input_image": "in/no_taxon.png"})),
        "no_png": out(json.dumps({"input_image": "in/missing.png"})),
        "hidden": out(
            json.dumps({"input_image": "in/hidden.png"}), hidden_at=dt.datetime(2026, 1, 2)
        ),
        "zea": out(json.dumps({"input_image": "in/zea.png"})),
        "rosa": out(json.dumps({"input_image": "in/rosa.png"})),
        "pinus": out(json.dumps({"input_image": "in/pinus.png"})),
    }
    ids = {k: o.id for k, o in ids.items()}
    db.commit()
    taxa = {
        ids["no_png"]: "Zea mays",
        ids["hidden"]: "Zea mays",
        ids["zea"]: "Zea mays",
        ids["rosa"]: "Rosa",
        ids["pinus"]: "Pinus sylvestris",
    }
    pngs = {
        "in/no_taxon.png": b"png-no-taxon",
        "in/hidden.png": b"png-hidden",
        "in/zea.png": b"png-zea",
        "in/rosa.png": b"png-rosa",
        "in/pinus.png": b"png-pinus",
    }
    return ids, (lambda o: taxa.get(o.id)), pngs.get


def _flag_rows(db):
    return [
        (f.output_id, f.session_id, f.reason)
        for f in db.execute(select(OutputFlag).order_by(OutputFlag.id)).scalars()
    ]


def _expected_triage(ids):
    return [
        {
            "output_id": ids["zea"],
            "input_image": "in/zea.png",
            "claimed": "Zea mays",
            "reads_as": "Sorghum bicolor",
            "prob": 0.123,
        },
        {
            "output_id": ids["pinus"],
            "input_image": "in/pinus.png",
            "claimed": "Pinus sylvestris",
            "reads_as": "Picea abies",
            "prob": 0.667,
        },
    ]


def test_apply_flags_each_mismatch_with_a_non_hiding_advisory_and_commits(db, classify, flag_calls):
    ids, taxon_of, resolve_png = _world(db)
    triage = input_verify.scan_and_flag(
        db, bundle=_BUNDLE, resolve_png=resolve_png, taxon_of=taxon_of, apply=True
    )
    assert triage == _expected_triage(ids)
    # only visible outputs with an image, a taxon and a readable photo reach the classifier
    assert classify == [
        (_BUNDLE, b"png-zea", "Zea mays", 0.0),
        (_BUNDLE, b"png-rosa", "Rosa", 0.0),
        (_BUNDLE, b"png-pinus", "Pinus sylvestris", 0.0),
    ]
    assert all(c[0] is _BUNDLE for c in classify)
    # the flag carries a short machine code; what the photo reads as is in the triage list
    assert flag_calls == [
        (ids["zea"], "input-subject-v1", "input_subject_mismatch", 10**9),
        (ids["pinus"], "input-subject-v1", "input_subject_mismatch", 10**9),
    ]
    # committed: a rollback after the scan keeps the flags
    db.rollback()
    assert _flag_rows(db) == [
        (ids["zea"], "input-subject-v1", "input_subject_mismatch"),
        (ids["pinus"], "input-subject-v1", "input_subject_mismatch"),
    ]
    # advisory: nothing was hidden
    hidden = (
        db.execute(select(ModelOutput.id).where(ModelOutput.hidden_at.is_not(None))).scalars().all()
    )
    assert hidden == [ids["hidden"]]


def test_a_dry_run_returns_the_same_triage_and_writes_nothing(db, classify, flag_calls):
    ids, taxon_of, resolve_png = _world(db)
    triage = input_verify.scan_and_flag(
        db, bundle=_BUNDLE, resolve_png=resolve_png, taxon_of=taxon_of, apply=False
    )
    assert triage == _expected_triage(ids)
    assert len(classify) == 3
    assert flag_calls == []
    assert _flag_rows(db) == []


def test_a_dry_run_does_not_commit_the_callers_pending_work(db, classify):
    ids, taxon_of, resolve_png = _world(db)
    db.add(OutputFlag(output_id=ids["rosa"], session_id="pending", reason="r"))
    db.flush()
    input_verify.scan_and_flag(
        db, bundle=_BUNDLE, resolve_png=resolve_png, taxon_of=taxon_of, apply=False
    )
    db.rollback()
    assert _flag_rows(db) == []
    # positive control: an applying scan commits that pending row with its own flags
    db.add(OutputFlag(output_id=ids["rosa"], session_id="pending", reason="r"))
    db.flush()
    input_verify.scan_and_flag(
        db, bundle=_BUNDLE, resolve_png=resolve_png, taxon_of=taxon_of, apply=True
    )
    db.rollback()
    assert [r[:2] for r in _flag_rows(db)] == [
        (ids["rosa"], "pending"),
        (ids["zea"], "input-subject-v1"),
        (ids["pinus"], "input-subject-v1"),
    ]


def test_the_margin_reaches_the_classifier(db, classify):
    ids, taxon_of, resolve_png = _world(db)
    input_verify.scan_and_flag(
        db,
        bundle=_BUNDLE,
        resolve_png=resolve_png,
        taxon_of=taxon_of,
        apply=False,
        min_margin=0.35,
    )
    assert [c[2:] for c in classify] == [
        ("Zea mays", 0.35),
        ("Rosa", 0.35),
        ("Pinus sylvestris", 0.35),
    ]


def test_a_second_apply_does_not_duplicate_flags(db, classify):
    ids, taxon_of, resolve_png = _world(db)
    for _ in range(2):
        input_verify.scan_and_flag(
            db, bundle=_BUNDLE, resolve_png=resolve_png, taxon_of=taxon_of, apply=True
        )
    assert [r[0] for r in _flag_rows(db)] == [ids["zea"], ids["pinus"]]


def test_every_flag_reason_fits_the_reason_column(db, monkeypatch, flag_calls):
    """output_flag.reason is VARCHAR(32). SQLite ignores the width, but Postgres refuses a
    longer value, and the scan used to write 'input subject reads as ..., not claimed ...'
    there, so `--apply` raised StringDataRightTruncation on the first mismatch and flagged
    nothing. Long taxon names on both sides make the old reason far wider than the column."""
    width = OutputFlag.__table__.c.reason.type.length
    assert width == 32
    monkeypatch.setattr(
        input_verify,
        "verify_input_subject",
        lambda bundle, png, *, claimed_taxon, min_margin: {
            "ok": claimed_taxon == "Rosa",
            "top": "Amorphophallus titanum subsp. gigantissimum",
            "prob": 0.5,
            "margin": 0.1,
        },
    )
    c = sdb.cat(db, "plants")
    t = sdb.task(db, c, "recon")
    g = sdb.gen(db, "g1")
    bad = sdb.out(db, t, g, meta_json=json.dumps({"input_image": "in/a.png"}))
    good = sdb.out(db, t, g, meta_json=json.dumps({"input_image": "in/b.png"}))
    db.commit()
    taxa = {bad.id: "Welwitschia mirabilis subsp. namibiana", good.id: "Rosa"}
    triage = input_verify.scan_and_flag(
        db,
        bundle=_BUNDLE,
        resolve_png=lambda rel: b"png",
        taxon_of=lambda o: taxa[o.id],
        apply=True,
    )
    reasons = [r for _, _, r in _flag_rows(db)]
    assert reasons and all(len(r) <= width for r in reasons), reasons
    # positive control: the mismatch is still flagged and triaged in full; the match is not
    assert [r[0] for r in _flag_rows(db)] == [bad.id]
    assert triage == [
        {
            "output_id": bad.id,
            "input_image": "in/a.png",
            "claimed": "Welwitschia mirabilis subsp. namibiana",
            "reads_as": "Amorphophallus titanum subsp. gigantissimum",
            "prob": 0.5,
        }
    ]
