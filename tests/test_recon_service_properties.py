"""Property tests for `app.recon_service`'s invariants (Hypothesis, derandomized).

- `_rank_avg` is a ranking: order-preserving, ties equal, ranks summing to n(n+1)/2.
- `agreement`'s Spearman is the textbook 1 - 6 sum d^2 / (n(n^2-1)) when nothing ties, is in
  [-1, 1], flips sign when the votes are reversed, and does not depend on storage order or on
  methods that have no votes.
- `score_and_store` never raises on any card the scorer could send, its flush always succeeds,
  and an `ok` row holds only finite numbers that JSON (and so /api/benchmark) can carry.
- `_organ_summary` always hands the board a dict of attributes, whatever the stored text.
- `recon_method_leaderboard` is sorted by mean chamfer, and each row's best <= mean.

Each database is private and in memory; storage and the scorer are fakes.
"""

from __future__ import annotations

import json
import math

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import recon_service
from app.models import OrganMetric
from tests._recon_db import FakeStorage, metric, rating, recon
from tests._service_db import cat, close_db, crit, gen, new_db, out, task


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(300)
SLOW = _settings(40)

finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


# --- _rank_avg ------------------------------------------------------------------------------


@FAST
@given(st.lists(st.integers(-5, 5), max_size=30))
def test_rank_avg_is_a_ranking(values):
    ranks = recon_service._rank_avg(values)
    n = len(values)
    assert len(ranks) == n
    assert sum(ranks) == n * (n + 1) / 2
    for i in range(n):
        assert 1 <= ranks[i] <= n
        for j in range(n):
            if values[i] < values[j]:
                assert ranks[i] < ranks[j]
            elif values[i] == values[j]:
                assert ranks[i] == ranks[j]


@FAST
@given(st.lists(finite, min_size=1, max_size=20, unique=True))
def test_rank_avg_of_distinct_values_is_a_permutation_of_one_to_n(values):
    ranks = recon_service._rank_avg(values)
    assert sorted(ranks) == [float(k) for k in range(1, len(values) + 1)]


# --- agreement ------------------------------------------------------------------------------


def _board(chamfers: list[float], bts: list[float | None], order: list[int]):
    """One task, method k with best chamfer chamfers[k] and BT bts[k] (None: no votes),
    stored in `order`. Returns (db, task_id)."""
    db = new_db()
    overall = crit(db, "overall")
    plants = cat(db, "plants")
    t = task(db, plants, "T")
    for k in order:
        g = gen(db, f"g{k}", f"G{k}")
        metric(db, out(db, t, g), status="ok", chamfer=chamfers[k])
        if bts[k] is not None:
            rating(db, g, overall, category=plants, bt=bts[k])
    db.commit()
    return db, t.id


@st.composite
def boards(draw, *, distinct: bool = False):
    n = draw(st.integers(2, 6))
    pool = st.integers(1, 40) if distinct else st.integers(1, 4)
    chamfers = [c / 100 for c in draw(st.lists(pool, min_size=n, max_size=n, unique=distinct))]
    bts = draw(
        st.lists(
            st.one_of(st.none(), pool.map(lambda b: 900.0 + 10 * b)),
            min_size=n,
            max_size=n,
            unique=distinct,
        )
    )
    order = draw(st.permutations(range(n)))
    return chamfers, bts, list(order)


def _spearman_of(chamfers, bts, order):
    db, tid = _board(chamfers, bts, order)
    try:
        return recon_service.agreement(db, tid)
    finally:
        close_db(db)


@SLOW
@given(boards(distinct=True))
def test_with_no_ties_the_spearman_is_the_textbook_formula(board):
    chamfers, bts, order = board
    voted = [k for k in range(len(chamfers)) if bts[k] is not None]
    result = _spearman_of(chamfers, bts, order)
    assert result["n"] == len(voted)
    if len(voted) < 2:
        assert result["spearman"] is None
        return
    n = len(voted)
    rx = {k: sorted(voted, key=lambda j: chamfers[j]).index(k) + 1 for k in voted}
    ry = {k: sorted(voted, key=lambda j: -bts[j]).index(k) + 1 for k in voted}
    d2 = sum((rx[k] - ry[k]) ** 2 for k in voted)
    expected = 1 - 6 * d2 / (n * (n * n - 1))
    assert result["spearman"] == round(expected, 3)


@SLOW
@given(boards(), st.randoms(use_true_random=False))
def test_the_spearman_is_bounded_and_does_not_depend_on_storage_order(board, rnd):
    chamfers, bts, order = board
    first = _spearman_of(chamfers, bts, order)
    shuffled = list(order)
    rnd.shuffle(shuffled)
    again = _spearman_of(chamfers, bts, shuffled)
    assert (again["spearman"], again["n"], again["status"]) == (
        first["spearman"],
        first["n"],
        first["status"],
    )
    sp = first["spearman"]
    assert sp is None or -1.0 <= sp <= 1.0


@SLOW
@given(boards())
def test_reversing_the_votes_flips_the_sign(board):
    chamfers, bts, order = board
    reversed_bts = [None if b is None else 2000.0 - b for b in bts]
    sp = _spearman_of(chamfers, bts, order)["spearman"]
    rsp = _spearman_of(chamfers, reversed_bts, order)["spearman"]
    if sp is None:
        assert rsp is None
    else:
        assert rsp == -sp or (sp == 0 and rsp == 0)


@SLOW
@given(boards(), st.lists(st.integers(1, 40), min_size=1, max_size=3))
def test_methods_without_votes_do_not_move_the_spearman(board, extra):
    chamfers, bts, order = board
    base = _spearman_of(chamfers, bts, order)["spearman"]
    more_ch = chamfers + [c / 100 for c in extra]
    more_bt = bts + [None] * len(extra)
    more_order = order + list(range(len(chamfers), len(more_ch)))
    assert _spearman_of(more_ch, more_bt, more_order)["spearman"] == base


# --- score_and_store ------------------------------------------------------------------------

json_scalar = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-(2**40), 2**40),
    st.floats(),  # NaN and both infinities included: Python's json.loads accepts all three
    st.text(max_size=300),
)
json_value = st.recursive(
    json_scalar,
    lambda inner: st.one_of(
        st.lists(inner, max_size=3), st.dictionaries(st.text(max_size=5), inner, max_size=3)
    ),
    max_leaves=6,
)


def _maybe(keys, values=json_value):
    return st.fixed_dictionaries({}, optional={k: values for k in keys})


cards = st.one_of(
    json_value,
    st.fixed_dictionaries(
        {
            "metrics": st.one_of(
                json_value,
                st.fixed_dictionaries(
                    {},
                    optional={
                        "chamfer": json_value,
                        "fscore_at_tau": json_value,
                        "coverage": json_value,
                        "matched_gt_index": json_value,
                        "species_verdict": json_value,
                        "params": st.one_of(
                            json_value, _maybe(["tau", "seed", "metric", "n_points"])
                        ),
                    },
                ),
            )
        },
        optional={
            "bundle_version": json_value,
            "band": st.one_of(json_value, _maybe(["band_median", "band_p75"])),
            "within_variation": json_value,
        },
    ),
)

FLOAT_COLUMNS = (
    "chamfer",
    "nearest_shape_distance",
    "fscore",
    "tau",
    "coverage",
    "gt_band_lo",
    "gt_band_hi",
)
INT_COLUMNS = ("nearest_gt_idx", "point_count", "icp_seed")


@pytest.fixture(scope="module")
def rescored():
    """One database for every example: each is a re-score of the same output, as rescore_all
    re-scores a row in place. Module-scoped because Hypothesis runs many examples per call."""
    mp = pytest.MonkeyPatch()
    mp.setattr(recon_service, "get_storage", lambda: FakeStorage(blobs={"o/a.glb": b"GLB"}))
    db = new_db()
    t = task(db, cat(db, "plants"), "A")
    recon(db, t, "arabidopsis")
    o = out(db, t, gen(db, "g1"), asset_path="o/a.glb")
    db.commit()
    yield db, o
    mp.undo()
    close_db(db)


@_settings(400)
@given(card=cards)
def test_any_card_is_stored_and_an_ok_row_is_finite_and_serialisable(rescored, card):
    db, o = rescored
    m = recon_service.score_and_store(db, o, scorer=lambda glb, slug: card)
    db.commit()  # the flush and the commit never raise on what the card held
    assert m.status in ("ok", "error")
    if m.status == "ok":
        for c in FLOAT_COLUMNS:
            v = getattr(m, c)
            assert v is None or (type(v) in (int, float) and math.isfinite(v))
        for c in INT_COLUMNS:
            v = getattr(m, c)
            assert v is None or (type(v) is int and -(2**31) <= v < 2**31)  # Postgres INTEGER
        assert m.detail == ""
        row = recon_service.recon_leaderboard(db, o.task_id)
        json.dumps(row, allow_nan=False)  # what /api/benchmark's JSONResponse does
    else:
        assert m.detail


# --- _organ_summary -------------------------------------------------------------------------


@FAST
@given(
    st.one_of(st.none(), st.text(max_size=40), json_value.map(json.dumps)),
    st.sampled_from(["scored", "no_reference", "error"]),
    st.one_of(st.none(), st.floats(0, 1)),
)
def test_organ_cell_always_hands_the_board_a_dict(attributes, status, fidelity):
    row = OrganMetric(status=status, botanical_fidelity=fidelity, attributes=attributes, note="")
    row.output_id = 1
    cell = recon_service._organ_summary([row])
    assert set(cell) == {"organ_fidelity", "organ_note", "organ_attributes"}
    assert isinstance(cell["organ_attributes"], dict)
    if cell["organ_attributes"]:
        assert cell["organ_attributes"] == json.loads(attributes)


# --- recon_method_leaderboard ---------------------------------------------------------------


@SLOW
@given(
    st.lists(
        st.lists(st.integers(1, 1000), min_size=1, max_size=4),
        min_size=1,
        max_size=5,
    ),
    st.one_of(st.none(), st.integers(1, 1000)),
)
def test_method_board_is_sorted_and_each_best_is_at_most_its_mean(per_method, band):
    db = new_db()
    try:
        t = task(db, cat(db, "plants"), "T")
        for k, chs in enumerate(per_method):
            g = gen(db, f"g{k}", f"G{k}")
            for c in chs:
                hi = None if band is None else band / 1000
                metric(db, out(db, t, g), status="ok", chamfer=c / 1000, gt_band_hi=hi)
        db.commit()
        rows = recon_service.recon_method_leaderboard(db, t.id)
    finally:
        close_db(db)
    assert len(rows) == len(per_method)
    means = [r["chamfer_mean"] for r in rows]
    assert means == sorted(means)
    for r in rows:
        assert r["chamfer_best"] <= r["chamfer_mean"]
        assert (r["chamfer_std"] is None) == (r["n"] == 1)
        if band is None:
            assert r["species_verdict"] is None
        else:
            assert r["species_verdict"] in ("PASS", "FAIL")
