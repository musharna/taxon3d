"""Exact values for `recon_service.score_and_store`, the scorer-card to Metric-row mapping.

Each test compares every column of the stored row with a literal: the full live card, a card
with each optional block missing or null, the three within-variation states and the fallback to
the card's own verdict, a scorer that raises, returns nothing or returns a card the mapping
cannot read, a missing asset, and a re-score of an errored row. Storage is a fake that serves
fixed bytes; the scorer is a recorder, so no network or asset directory is touched.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app import recon_service
from app.models import Metric
from tests._recon_db import FakeStorage, metric, recon
from tests._service_db import cat, close_db, gen, new_db, out, task

COLUMNS = (
    "output_id",
    "chamfer",
    "nearest_shape_distance",
    "nearest_gt_idx",
    "fscore",
    "tau",
    "coverage",
    "species_verdict",
    "gt_band_lo",
    "gt_band_hi",
    "point_count",
    "icp_seed",
    "scorer_version",
    "gt_version_hash",
    "status",
    "detail",
)

EMPTY = {c: None for c in COLUMNS}
# What an error row holds in the columns the mapping never reached: the model's defaults.
ERROR_DEFAULTS = {**EMPTY, "scorer_version": "", "gt_version_hash": ""}


def full_card() -> dict:
    return {
        "task_id": "arabidopsis",
        "bundle_version": "sha256:cafe",
        "metrics": {
            "chamfer": 0.013,
            "fscore_at_tau": 0.79,
            "coverage": 0.71,
            "matched_gt_index": 4,
            "species_verdict": "FAIL",  # overridden: within_variation is present
            "params": {"tau": 0.05, "seed": 7, "metric": "unit_bbox_chamfer", "n_points": 30000},
        },
        "band": {"band_median": 0.10, "band_p75": 0.14, "n_baseline": 5},
        "within_variation": True,
    }


def row(m: Metric) -> dict:
    return {c: getattr(m, c) for c in COLUMNS}


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


@pytest.fixture
def storage(monkeypatch):
    st = FakeStorage(blobs={"o/a.glb": b"GLB-A", "o/b.glb": b"GLB-B"})
    monkeypatch.setattr(recon_service, "get_storage", lambda: st)
    return st


def _outputs(db):
    c = cat(db, "plants")
    ta, tb = task(db, c, "A"), task(db, c, "B")
    g = gen(db, "g1")
    recon(db, tb, "zea_mays")  # another task's binding, stored first
    recon(db, ta, "arabidopsis")
    oa = out(db, ta, g, asset_path="o/a.glb")
    ob = out(db, tb, g, asset_path="o/b.glb")
    db.commit()
    return oa, ob


def recorder(card_for):
    calls = []

    def scorer(glb, slug):
        calls.append((glb, slug))
        return card_for(glb, slug)

    return scorer, calls


def test_full_card_maps_every_column_and_the_scorer_gets_this_outputs_bytes_and_slug(db, storage):
    oa, ob = _outputs(db)
    scorer, calls = recorder(lambda glb, slug: full_card())

    m = recon_service.score_and_store(db, oa, scorer=scorer)

    assert calls == [(b"GLB-A", "arabidopsis")]
    assert storage.calls == [("read", "o/a.glb")]
    assert row(m) == {
        "output_id": oa.id,
        "chamfer": 0.013,
        "nearest_shape_distance": 0.013,
        "nearest_gt_idx": 4,
        "fscore": 0.79,
        "tau": 0.05,
        "coverage": 0.71,
        "species_verdict": "PASS",
        "gt_band_lo": 0.10,
        "gt_band_hi": 0.14,
        "point_count": 30000,
        "icp_seed": 7,
        "scorer_version": "unit_bbox_chamfer",
        "gt_version_hash": "sha256:cafe",
        "status": "ok",
        "detail": "",
    }
    assert not db.new and not db.dirty  # written through: flushed before returning
    assert db.execute(select(Metric)).scalars().all() == [m]

    scorer_b, calls_b = recorder(lambda glb, slug: full_card())
    recon_service.score_and_store(db, ob, scorer=scorer_b)
    assert calls_b == [(b"GLB-B", "zea_mays")]


@pytest.mark.parametrize(
    "within, card_verdict, expected",
    [
        (True, "FAIL", "PASS"),
        (False, "PASS", "FAIL"),
        (None, "PASS", "PASS"),  # no within-variation channel: the card's own verdict
        (None, None, None),
    ],
)
def test_verdict_follows_within_variation_then_the_cards_own(
    db, storage, within, card_verdict, expected
):
    oa, _ = _outputs(db)
    card = full_card()
    card["within_variation"] = within
    card["metrics"]["species_verdict"] = card_verdict
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: card)
    assert (m.status, m.species_verdict) == ("ok", expected)


@pytest.mark.parametrize("within", [0, 1, "false", "FAIL", "PASS", [], ["no"]])
def test_a_within_variation_that_is_not_a_boolean_is_the_cards_error(db, storage, within):
    """Only a JSON boolean is the scorer's yes or no: read by truthiness, "false", "FAIL" and
    ["no"] were stored as a PASS, and 0 or [] as a FAIL the scorer never gave. (False, the falsy
    verdict that is present, is pinned as a FAIL above.)"""
    oa, _ = _outputs(db)
    card = full_card()
    card["within_variation"] = within
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: card)
    assert (m.status, m.detail, m.species_verdict) == (
        "error",
        f"scorer card within_variation is not a boolean: {within!r}",
        None,
    )


def test_a_card_with_every_optional_block_missing_stores_nones_and_empty_strings(db, storage):
    oa, _ = _outputs(db)
    # `metrics` itself is required (see the no-metrics-block test); everything in it is optional.
    card = {"task_id": "x", "metrics": {}}
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: card)
    assert row(m) == {
        **EMPTY,
        "output_id": oa.id,
        "scorer_version": "",
        "gt_version_hash": "",
        "status": "ok",
        "detail": "",
    }


def test_null_blocks_read_as_empty_not_as_errors(db, storage):
    oa, _ = _outputs(db)
    card = {
        "bundle_version": None,
        "metrics": {"chamfer": 0.2, "params": None, "species_verdict": "FAIL"},
        "band": None,
        "within_variation": None,
    }
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: card)
    assert row(m) == {
        **EMPTY,
        "output_id": oa.id,
        "chamfer": 0.2,
        "nearest_shape_distance": 0.2,
        "species_verdict": "FAIL",
        "scorer_version": "",
        "gt_version_hash": "",
        "status": "ok",
        "detail": "",
    }


def test_a_non_string_metric_name_is_stored_as_its_string(db, storage):
    oa, _ = _outputs(db)
    card = full_card()
    card["metrics"]["params"]["metric"] = 3
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: card)
    assert (m.status, m.scorer_version) == ("ok", "3")


def test_scorer_raising_stores_its_message_and_an_ok_rescore_clears_it(db, storage):
    oa, _ = _outputs(db)

    def boom(glb, slug):
        raise RuntimeError("scorer down")

    m = recon_service.score_and_store(db, oa, scorer=boom)
    assert row(m) == {
        **ERROR_DEFAULTS,
        "output_id": oa.id,
        "status": "error",
        "detail": "scorer down",
    }
    assert not db.new and not db.dirty
    assert db.execute(select(Metric.status, Metric.detail)).all() == [("error", "scorer down")]

    # Positive control on the same row: a good card overwrites status and detail.
    again = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: full_card())
    assert again is m
    assert (m.status, m.detail, m.chamfer) == ("ok", "", 0.013)


def test_scorer_returning_nothing_is_an_error_and_a_real_card_is_not(db, storage):
    oa, ob = _outputs(db)
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: None)
    assert row(m) == {
        **ERROR_DEFAULTS,
        "output_id": oa.id,
        "status": "error",
        "detail": "scorer returned no card",
    }
    assert not db.new and not db.dirty
    ok = recon_service.score_and_store(db, ob, scorer=lambda glb, slug: full_card())
    assert (ok.status, ok.detail) == ("ok", "")


@pytest.mark.parametrize(
    ("card", "keys"),
    [
        ({}, "[]"),
        ({"metrics": None, "bundle_version": "sha256:b"}, "['bundle_version', 'metrics']"),
    ],
)
def test_a_card_with_no_metrics_block_is_an_error_not_an_empty_ok(db, storage, card, keys):
    """`metrics` is the one block the contract requires. A card without it used to be stored as
    `ok` with every measure null: rescore_all counted it as scored, and recon_confounds could
    hand back its null pins as the task's reproducibility record."""
    oa, ob = _outputs(db)
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: card)
    assert (m.status, m.detail) == ("error", f"scorer card has no metrics block (keys: {keys})")
    # Positive control: a card whose metrics block is there but sparse is still mapped.
    sparse = {"metrics": {"chamfer": 0.2}}
    ok = recon_service.score_and_store(db, ob, scorer=lambda glb, slug: sparse)
    assert (ok.status, ok.chamfer) == ("ok", 0.2)


def test_a_missing_asset_is_an_error_and_the_scorer_is_not_called(db, storage):
    oa, ob = _outputs(db)
    ob.asset_path = "o/gone.glb"
    db.commit()
    scorer, calls = recorder(lambda glb, slug: full_card())
    m = recon_service.score_and_store(db, ob, scorer=scorer)
    assert calls == []
    assert (m.status, m.detail) == ("error", "no asset at o/gone.glb")
    # Positive control: the output whose asset exists is scored.
    assert recon_service.score_and_store(db, oa, scorer=scorer).status == "ok"
    assert calls == [(b"GLB-A", "arabidopsis")]


def test_a_card_the_mapping_cannot_read_is_an_error_with_the_reason(db, storage):
    oa, ob = _outputs(db)
    bad = {"metrics": {"params": ["not", "a", "dict"]}}
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: bad)
    assert m.status == "error"
    assert m.detail == "'list' object has no attribute 'get'"
    assert not db.new and not db.dirty
    assert db.execute(select(Metric.status)).scalars().all() == ["error"]
    ok = recon_service.score_and_store(db, ob, scorer=lambda glb, slug: full_card())
    assert ok.status == "ok"


def test_rescoring_updates_the_one_row_in_place(db, storage):
    oa, _ = _outputs(db)
    first = metric(db, oa, status="error", detail="old failure", chamfer=9.0)
    db.commit()
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: full_card())
    assert m is first
    assert (m.status, m.detail, m.chamfer) == ("ok", "", 0.013)
    assert db.execute(select(Metric.id)).scalars().all() == [first.id]
