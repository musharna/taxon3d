"""Regressions from the 2026-12-15 correctness review of `app.recon_service`.

Each test was seen failing on the code before its fix and sits beside a positive control:

- `agreement`'s Spearman fed `_spearman` ranks taken over every scored method, while the
  correlation runs over only the methods that also have votes, so a vote-less method in the
  middle of the chamfer order left a gap and the "Spearman" was a Pearson of gapped ranks;
  a tie (two equal BT scores, or every BT score equal) was broken by row order, so the sign of
  the coefficient depended on storage order.
- `score_and_store` wrote whatever the scorer card held: an infinite chamfer was stored as `ok`
  and then 500'd `/api/benchmark` (Starlette refuses non-finite JSON), a NaN one read back as
  "ok, no chamfer" on SQLite, and a value no column can hold (an object, a list, a verdict wider
  than its column) raised from the final flush, so `rescore_all` died on that one output.
- `_organ_summary` read the organ detail as whatever JSON it held; a list or a string is valid
  JSON, and `/benchmark` calls `.items()` on it, so one such row 500'd the whole page.

The private in-memory database comes from `tests._service_db`; storage and the scorer are fakes,
so no network, asset directory or scoring service is touched.
"""

from __future__ import annotations

import json
import math

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from starlette.testclient import TestClient

from app import config, recon_service
from app.database import get_db
from app.main import app
from app.models import Base, Metric, OrganMetric
from tests._recon_db import FakeStorage, metric, organ, rating, recon
from tests._service_db import cat, close_db, crit, gen, new_db, out, task


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


@pytest.fixture
def storage(monkeypatch):
    st = FakeStorage(blobs={f"o/{i}.glb": f"GLB-{i}".encode() for i in range(10)})
    monkeypatch.setattr(recon_service, "get_storage", lambda: st)
    return st


# --- agreement: Spearman over the methods it correlates -----------------------------------


def _agreement_db(db, chamfers: dict[str, float], bts: dict[str, float]):
    overall = crit(db, "overall")
    plants = cat(db, "plants")
    t = task(db, plants, "T")
    for slug, ch in chamfers.items():
        g = gen(db, slug, slug.upper())
        metric(db, out(db, t, g), status="ok", chamfer=ch)
        if slug in bts:
            rating(db, g, overall, category=plants, bt=bts[slug])
    db.commit()
    return t


def test_a_vote_less_method_between_voted_ones_does_not_bend_the_spearman(db):
    """GB has no votes and sits second by chamfer, so the voted methods' metric ranks were
    (1, 3, 4). Their chamfer order and vote order agree exactly, which is a Spearman of 1.0;
    the Pearson of the gapped ranks was 0.982."""
    t = _agreement_db(
        db,
        {"ga": 0.1, "gb": 0.2, "gc": 0.3, "gd": 0.4},
        {"ga": 1300.0, "gc": 1200.0, "gd": 1100.0},
    )
    result = recon_service.agreement(db, t.id)
    assert (result["status"], result["n"], result["spearman"]) == ("ok", 3, 1.0)


def test_with_no_gap_the_spearman_is_unchanged(db):
    """Positive control: the vote-less method is last, so the voted ranks were already 1..n."""
    t = _agreement_db(
        db,
        {"ga": 0.1, "gb": 0.2, "gc": 0.3, "gd": 0.4},
        {"ga": 1300.0, "gb": 1100.0, "gc": 1200.0},
    )
    # Ranks (1,1) (2,3) (3,2): Spearman 0.5.
    assert recon_service.agreement(db, t.id)["spearman"] == 0.5


@pytest.mark.parametrize("order", [("ga", "gb", "gc"), ("gc", "gb", "ga")])
def test_every_vote_tied_is_no_signal_whatever_the_storage_order(db, order):
    """Three methods with the same BT score have no vote ranking, so there is nothing to
    correlate. The tie used to be broken by row order: one storage order read +1.0, the
    reverse read -1.0."""
    chamfers = {"ga": 0.1, "gb": 0.2, "gc": 0.3}
    t = _agreement_db(db, {s: chamfers[s] for s in order}, {s: 1000.0 for s in order})
    result = recon_service.agreement(db, t.id)
    assert (result["status"], result["n"], result["spearman"]) == ("ok", 3, None)


@pytest.mark.parametrize("order", [("ga", "gb", "gc"), ("gc", "gb", "ga")])
def test_a_partial_tie_takes_the_average_rank(db, order):
    """GB and GC tie on BT: average ranks (1, 2.5, 2.5) against chamfer (1, 2, 3) is
    0.866 in either storage order (it was 1.0 one way and 0.5 the other)."""
    chamfers = {"ga": 0.1, "gb": 0.2, "gc": 0.3}
    bts = {"ga": 1300.0, "gb": 1000.0, "gc": 1000.0}
    t = _agreement_db(db, {s: chamfers[s] for s in order}, bts)
    assert recon_service.agreement(db, t.id)["spearman"] == 0.866


def test_rank_avg_gives_tied_values_their_mean_rank():
    assert recon_service._rank_avg([0.3, 0.1, 0.3, 0.2]) == [3.5, 1.0, 3.5, 2.0]
    assert recon_service._rank_avg([5.0, 5.0, 5.0]) == [2.0, 2.0, 2.0]
    assert recon_service._rank_avg([]) == []
    # Positive control: distinct values get 1..n.
    assert recon_service._rank_avg([0.4, 0.1, 0.2]) == [3.0, 1.0, 2.0]


# --- score_and_store: a card value no column can hold is the card's error -----------------


def _outputs(db, n: int = 2):
    c = cat(db, "plants")
    t = task(db, c, "A")
    recon(db, t, "arabidopsis")
    g = gen(db, "g1")
    outs = [out(db, t, g, asset_path=f"o/{i}.glb") for i in range(n)]
    db.commit()
    return outs


def good_card(**metrics) -> dict:
    return {
        "bundle_version": "sha256:cafe",
        "metrics": {
            "chamfer": 0.013,
            "fscore_at_tau": 0.79,
            "coverage": 0.71,
            "matched_gt_index": 4,
            "params": {"tau": 0.05, "seed": 7, "metric": "unit_bbox_chamfer", "n_points": 30000},
            **metrics,
        },
        "band": {"band_median": 0.10, "band_p75": 0.14},
        "within_variation": True,
    }


@pytest.mark.parametrize(
    ("card", "detail"),
    [
        (
            good_card(chamfer=math.inf),
            "scorer card metrics.chamfer is not a finite number: inf",
        ),
        (
            good_card(chamfer=-math.inf),
            "scorer card metrics.chamfer is not a finite number: -inf",
        ),
        (
            good_card(chamfer=math.nan),
            "scorer card metrics.chamfer is not a finite number: nan",
        ),
        (
            good_card(fscore_at_tau=math.nan),
            "scorer card metrics.fscore_at_tau is not a finite number: nan",
        ),
        (
            {**good_card(), "band": {"band_median": 0.1, "band_p75": math.inf}},
            "scorer card band.band_p75 is not a finite number: inf",
        ),
        (
            good_card(chamfer={"value": 0.1}),
            "scorer card metrics.chamfer is not a finite number: {'value': 0.1}",
        ),
        (
            good_card(chamfer="0.1"),
            "scorer card metrics.chamfer is not a finite number: '0.1'",
        ),
        (
            good_card(chamfer=True),
            "scorer card metrics.chamfer is not a finite number: True",
        ),
        (
            good_card(matched_gt_index=[4]),
            "scorer card metrics.matched_gt_index is not an integer: [4]",
        ),
        (
            good_card(matched_gt_index=4.5),
            "scorer card metrics.matched_gt_index is not an integer: 4.5",
        ),
        (
            {**good_card(), "bundle_version": {"sha": "x"}},
            "scorer card bundle_version is not a string: {'sha': 'x'}",
        ),
        (
            {**good_card(), "within_variation": None, "metrics": {"species_verdict": ["PASS"]}},
            "scorer card metrics.species_verdict is not a string: ['PASS']",
        ),
        (
            {**good_card(), "within_variation": None, "metrics": {"species_verdict": "WITHIN_P75"}},
            "scorer card metrics.species_verdict is longer than its column (10 > 8)",
        ),
        (
            {**good_card(), "bundle_version": "sha256:" + "f" * 200},
            "scorer card bundle_version is longer than its column (207 > 128)",
        ),
    ],
)
def test_a_card_value_no_column_can_hold_is_an_error_naming_the_field(db, storage, card, detail):
    oa, ob = _outputs(db)
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: card)
    assert (m.status, m.detail) == ("error", detail)
    # Nothing from the bad card reached the row: the mapping is all or nothing.
    assert (m.chamfer, m.fscore, m.tau, m.gt_band_hi, m.gt_version_hash) == (
        None,
        None,
        None,
        None,
        "",
    )
    assert not db.new and not db.dirty
    db.commit()
    # Positive control: the same mapping stores a good card on the next output.
    ok = recon_service.score_and_store(db, ob, scorer=lambda glb, slug: good_card())
    assert (ok.status, ok.detail, ok.chamfer, ok.nearest_gt_idx) == ("ok", "", 0.013, 4)


@pytest.mark.parametrize(
    ("card", "detail"),
    [
        (
            good_card(matched_gt_index=5_000_000_000),
            "scorer card metrics.matched_gt_index is outside the integer column's range: "
            "5000000000",
        ),
        (
            good_card(matched_gt_index=-(2**31) - 1),
            "scorer card metrics.matched_gt_index is outside the integer column's range: "
            "-2147483649",
        ),
        (
            {**good_card(), "metrics": {"params": {"n_points": 1e12}}},
            "scorer card metrics.params.n_points is outside the integer column's range: "
            "1000000000000",
        ),
        (
            {**good_card(), "metrics": {"params": {"metric": {"name": "chamfer"}}}},
            "scorer card metrics.params.metric is not a string: {'name': 'chamfer'}",
        ),
        (
            {**good_card(), "metrics": {"params": {"metric": ["chamfer"]}}},
            "scorer card metrics.params.metric is not a string: ['chamfer']",
        ),
    ],
)
def test_a_count_postgres_cannot_hold_or_an_object_metric_name_is_an_error(
    db, storage, card, detail
):
    """Metric's count columns are `Integer`, 4 bytes on Postgres, which refuses anything past
    +-2**31-1 at the flush, outside the capture, so one such card stopped rescore_all as an
    object did; SQLite takes any int, so only the column's declared range can show it. A metric
    name that is an object was stringified into the version pin instead of refused."""
    oa, ob = _outputs(db)
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: card)
    assert (m.status, m.detail) == ("error", detail)
    assert (m.nearest_gt_idx, m.point_count, m.scorer_version) == (None, None, "")
    # Positive controls: the column's extremes are stored, and so is a number used as a name.
    edge = good_card(matched_gt_index=2**31 - 1)
    edge["metrics"]["params"].update(seed=-(2**31), metric=3)
    ok = recon_service.score_and_store(db, ob, scorer=lambda glb, slug: edge)
    assert (ok.status, ok.nearest_gt_idx, ok.icp_seed, ok.scorer_version) == (
        "ok",
        2**31 - 1,
        -(2**31),
        "3",
    )


def test_an_integral_float_count_is_stored_as_its_integer(db, storage):
    """JSON has one number type; 30000.0 for n_points is a count, not an error."""
    (oa,) = _outputs(db, 1)
    card = good_card(matched_gt_index=4.0)
    card["metrics"]["params"]["n_points"] = 30000.0
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: card)
    assert (m.status, m.nearest_gt_idx, m.point_count) == ("ok", 4, 30000)
    assert type(m.point_count) is int


def test_a_bad_card_on_a_scored_row_clears_it_without_half_overwriting(db, storage):
    """A re-score whose card is bad marks the row errored without half-overwriting it, and
    without keeping the last good values either: the spotlight served those beside its "no
    objective score" flag."""
    (oa,) = _outputs(db, 1)
    good = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: good_card())
    assert (good.status, good.chamfer, good.fscore) == ("ok", 0.013, 0.79)  # positive control
    db.commit()
    bad = good_card(chamfer=0.5, fscore_at_tau=math.inf)
    m = recon_service.score_and_store(db, oa, scorer=lambda glb, slug: bad)
    assert (m.status, m.chamfer, m.fscore) == ("error", None, None)


def test_rescore_all_scopes_an_unstorable_card_to_its_output(db, storage):
    """An object where a number belongs used to raise from the final flush, so the batch died on
    that output and every later one went unscored. It is now that output's error row."""
    o0, o1, o2 = _outputs(db, 3)
    cards = {
        b"GLB-0": good_card(),
        b"GLB-1": good_card(chamfer={"value": 0.1}),
        b"GLB-2": good_card(chamfer=0.02),
    }
    result = recon_service.rescore_all(db, scorer=lambda glb, slug: cards[glb])
    assert result == {"outputs": 3, "scored": 2, "errors": 1, "skipped": 0}
    rows = db.execute(select(Metric.output_id, Metric.status, Metric.chamfer)).all()
    assert sorted(rows) == [(o0.id, "ok", 0.013), (o1.id, "error", None), (o2.id, "ok", 0.02)]


def _client_db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _record):  # noqa: ANN001
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    return Session(engine)


@pytest.fixture
def served(monkeypatch):
    """A TestClient whose `get_db` is a private database, with the internal pages on."""
    s = _client_db()
    monkeypatch.setattr(config, "INTERNAL_PAGES_ENABLED", True)
    app.dependency_overrides[get_db] = lambda: s
    try:
        yield s, TestClient(app)
    finally:
        app.dependency_overrides.pop(get_db, None)
        close_db(s)


def test_an_infinite_chamfer_card_no_longer_500s_the_benchmark_api(served, storage):
    db, client = served
    oa, ob = _outputs(db)
    recon_service.score_and_store(db, oa, scorer=lambda glb, slug: good_card(chamfer=math.inf))
    recon_service.score_and_store(db, ob, scorer=lambda glb, slug: good_card())
    db.commit()
    r = client.get(f"/api/benchmark?task_id={oa.task_id}")
    assert r.status_code == 200
    # Positive control: the good output is on the board, the bad one is not.
    assert [row["chamfer"] for row in r.json()["per_output"]] == [0.013]


# --- _organ_summary: organ detail that is JSON but not an object ---------------------------


@pytest.mark.parametrize("attributes", ["[1, 2]", '"text"', "3", "null", "[]"])
def test_organ_detail_that_is_not_an_object_is_named_in_the_cell(caplog, attributes):
    row = OrganMetric(status="scored", botanical_fidelity=0.4, attributes=attributes, output_id=7)
    with caplog.at_level("ERROR", logger="app.recon_service"):
        cell = recon_service._organ_summary([row])
    assert cell["organ_fidelity"] == 0.4 and cell["organ_attributes"] == {}
    kind = type(json.loads(attributes)).__name__
    assert cell["organ_note"] == f"output 7: OrganMetric.attributes is a {kind}, not an object"
    assert any("output 7: OrganMetric.attributes" in r.getMessage() for r in caplog.records)


def test_organ_detail_that_is_an_object_is_still_the_cells_detail():
    """Positive control, including the empty object structure_service writes for no detail."""
    for attributes, expected in [('{"a": {"status": "ok"}}', {"a": {"status": "ok"}}), ("{}", {})]:
        row = OrganMetric(status="scored", botanical_fidelity=0.4, attributes=attributes)
        cell = recon_service._organ_summary([row])
        assert (cell["organ_note"], cell["organ_attributes"]) == ("", expected)


def test_a_list_organ_detail_no_longer_500s_the_benchmark_page(served):
    """structure_service stores `json.dumps(card.get("attributes") or {})`, so a scorer that
    answers with a list of attributes stores a list; the page's tooltip called `.items()`."""
    db, client = served
    c = cat(db, "plants")
    t = task(db, c, "A")
    recon(db, t, "arabidopsis")
    ga, gb = gen(db, "ga", "GA"), gen(db, "gb", "GB")
    oa, ob = out(db, t, ga), out(db, t, gb)
    metric(db, oa, status="ok", chamfer=0.1)
    metric(db, ob, status="ok", chamfer=0.2)
    organ(db, oa, status="scored", botanical_fidelity=0.5, attributes='[{"leaf": 1}]')
    organ(db, ob, status="scored", botanical_fidelity=0.7, attributes='{"leaf": {"status": "ok"}}')
    db.commit()
    r = client.get(f"/benchmark?task_id={t.id}&kingdom=all")
    assert r.status_code == 200
    assert f"output {oa.id}: OrganMetric.attributes is a list, not an object" in r.text
    # Positive control: the good row's detail is in its tooltip.
    assert "leaf: ok" in r.text
