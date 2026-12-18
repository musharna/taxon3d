"""Numerics audit: float precision, rounding, truncation, division and accumulation order.

Every test pins exact values and carries a positive control: the valid path is asserted first,
with literals, so a test can only fail on the defect it names. Each confirmed defect is kept as a
``strict`` xfail that reproduces it; it turns into an XPASS failure the day the code is fixed, at
which point the marker comes off and the test becomes the regression guard.

Every xfail names what it expects with ``raises=`` (``AssertionError`` for a wrong value), and
the positive controls inside an xfail test go through ``_control``, which raises
``_ControlBroken`` instead. A broken control is therefore never absorbed into the expected
xfail: it fails the run as a fresh error. Defects master has fixed since this file was written
have lost their markers and are plain regression tests.

Nothing here touches the network, Blender, a GPU, a paid API or a subprocess: databases are
private in-memory SQLite (``tests._service_db``), Redis is a stand-in module, and the volume
loader is replaced by an in-memory array.
"""

from __future__ import annotations

import io
import json
import math
import sys
import types

import numpy as np
import pytest

from app import ranking
from app.calibration import cohens_kappa
from tests import _service_db as S
from tests._recon_db import metric, rating


class _ControlBroken(Exception):
    """A positive control inside an xfail test failed: not the defect the test is waiting on."""


def _control(ok: bool, what: str) -> None:
    if not ok:
        raise _ControlBroken(what)


@pytest.fixture
def db():
    session = S.new_db()
    try:
        yield session
    finally:
        S.close_db(session)


# ------------------------------------------------------------------------------------- ranking


def test_expected_score_and_elo_update_exact():
    # Positive control: equal ratings are a coin flip and a win moves exactly K/2.
    assert ranking.expected_score(1000.0, 1000.0) == 0.5
    assert ranking.elo_update(1000.0, 1000.0, 1.0) == (1016.0, 984.0)
    assert ranking.elo_update(1000.0, 1000.0, 0.5) == (1000.0, 1000.0)
    # 400 points is odds of 10:1, so P = 10/11, and both branches of the stable logistic agree.
    assert ranking.expected_score(1400.0, 1000.0) == 10 / 11
    assert ranking.expected_score(1000.0, 1400.0) == pytest.approx(1 / 11, abs=1e-16)
    assert ranking.expected_score(1400.0, 1000.0) + ranking.expected_score(
        1000.0, 1400.0
    ) == pytest.approx(1.0, abs=1e-16)
    # A gap that overflowed the textbook 10 ** (diff / 400) saturates instead of raising.
    assert ranking.expected_score(1e6, 0.0) == 1.0
    assert ranking.expected_score(0.0, 1e6) == 0.0


def test_strength_to_elo_is_geometric_mean_centred():
    # Positive control: equal strengths sit on the base.
    assert ranking._strength_to_elo({1: 3.0, 2: 3.0}) == {1: 1000.0, 2: 1000.0}
    # Strength ratio 10 is 400 points apart, symmetric about the base.
    elo = ranking._strength_to_elo({1: 10.0, 2: 1.0})
    assert elo[1] - elo[2] == pytest.approx(400.0, abs=1e-9)
    assert elo[1] + elo[2] == pytest.approx(2000.0, abs=1e-9)
    assert ranking._strength_to_elo({}) == {}


def test_rank_by_ci_strict_separation():
    # Positive control: disjoint intervals rank 1, 2, 3.
    assert ranking.rank_by_ci([(30.0, 40.0), (15.0, 25.0), (0.0, 10.0)]) == [1, 2, 3]
    # Touching bounds are NOT separated (strict >): both share rank 1.
    assert ranking.rank_by_ci([(10.0, 20.0), (0.0, 10.0)]) == [1, 1]
    assert ranking.rank_by_ci([]) == []


def test_bootstrap_interval_brackets_the_point_estimate():
    # A one-game record resamples to the same game every time, so the interval collapses onto
    # the point estimate exactly.
    r = ranking.bradley_terry([1, 2], [(1, 2)], bootstrap=40)
    assert r.lower == r.scores == r.upper
    # Positive control on a mixed record: every interval brackets its point and is non-empty,
    # and the stronger player's interval sits above the weaker one's point.
    m = [(1, 2)] * 6 + [(2, 1)] * 2 + [(2, 3)] * 5 + [(3, 2)] * 3 + [(1, 3)] * 4
    r = ranking.bradley_terry([1, 2, 3], m, bootstrap=40)
    for p in (1, 2, 3):
        assert r.lower[p] < r.scores[p] < r.upper[p]
    assert r.scores[1] > r.scores[2] > r.scores[3]
    assert r.n_games == {1: 12.0, 2: 16.0, 3: 12.0}


def test_bradley_terry_decisive_game_counts_one_each():
    # Positive control: one decisive game is one game for each side.
    r = ranking.bradley_terry([1, 2], [(1, 2)], bootstrap=0)
    assert r.n_games == {1: 1.0, 2: 1.0}
    # reg=0.1 pseudo-counts: s1/s2 = (1 + 0.1) / 0.1 = 11, i.e. 400*log10(11) points apart.
    assert r.scores[1] - r.scores[2] == pytest.approx(400.0 * math.log10(11.0), abs=1e-6)


def _one_vote_board(db, winner: str):
    from app import service
    from app.models import Rating

    c = S.cat(db, "plants")
    t = S.task(db, c)
    ga, gb = S.gen(db, "ga"), S.gen(db, "gb")
    oa, ob = S.out(db, t, ga), S.out(db, t, gb)
    cr = S.crit(db)
    S.voter(db, "s1")
    S.vote(db, oa, ob, cr, winner)
    db.commit()
    service.recompute_scope(db, cr, None)
    return {r.generator_id: r.n_games for r in db.query(Rating).all()}, (ga.id, gb.id)


def test_board_counts_a_decisive_vote_as_one_game(db):
    games, (ga, gb) = _one_vote_board(db, "a")
    assert games == {ga: 1, gb: 1}


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="a single tie vote is stored as n_games=2 per generator (split tie counted twice)",
)
def test_board_counts_a_tie_vote_as_one_game(db):
    # ranking.BTResult documents "ties count as 1" and head_to_head_record counts a tie as ONE
    # game, but _matches_for_scope splits a tie into (a,b)+(b,a) and bradley_terry counts both.
    games, (ga, gb) = _one_vote_board(db, "tie")
    assert games == {ga: 1, gb: 1}


def test_cohens_kappa_exact():
    # Positive control: perfect agreement on two categories is 1, chance agreement is 0.
    assert cohens_kappa(["x", "y"], ["x", "y"]) == 1.0
    assert cohens_kappa(["x", "x", "y", "y"], ["x", "y", "x", "y"]) == 0.0
    # obs = 3/4, expected = .5*.25 + .5*.75 = .5 -> kappa = .5 exactly.
    assert cohens_kappa(["x", "x", "y", "y"], ["x", "y", "y", "y"]) == 0.5
    # Single shared category: expected agreement is 1, so the 0/0 is defined as 1.0.
    assert cohens_kappa(["x", "x"], ["x", "x"]) == 1.0
    assert cohens_kappa([], []) is None
    assert cohens_kappa(["x"], ["x", "y"]) is None


# ----------------------------------------------------------------------------- service / Elo


def _elo_after(db, same_generator: bool, winner: str) -> tuple[float, int]:
    from app import service
    from app.models import Rating

    c = S.cat(db, "plants")
    t = S.task(db, c)
    g = S.gen(db, "g1")
    other = g if same_generator else S.gen(db, "g2")
    o1, o2 = S.out(db, t, g), S.out(db, t, other)
    v = S.vote(db, o1, o2, S.crit(db), winner)
    service.apply_vote(db, v)
    r = db.query(Rating).filter_by(generator_id=g.id).one()
    return r.elo, r.n_games


def test_apply_vote_moves_elo_by_half_k_between_two_generators(db):
    assert _elo_after(db, same_generator=False, winner="a") == (1016.0, 1)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="apply_vote on a same-generator pair moves that generator's Elo by -K/2 on an 'a' win",
)
def test_apply_vote_same_generator_pair_leaves_elo_alone(db):
    # Calibration pairs are built from every output pair on a task (calibration.py
    # _all_pairs_by_task), so two outputs of ONE generator can be served and voted on. The Elo
    # update then reads and writes the same Rating row: the second assignment wins.
    elo, n_games = _elo_after(db, same_generator=True, winner="a")
    assert (elo, n_games) == (1000.0, 0)


# -------------------------------------------------------------------------- main: momentum


def test_momentum_dead_band_documented_cases():
    from app.main import _momentum

    # Positive control: the cases the module's own exact tests already pin.
    assert _momentum([0.0, 0.03]) == "flat"
    assert _momentum([0.0, 0.031]) == "up"
    assert _momentum([0.5, 0.6]) == "up"
    assert _momentum([0.6, 0.5]) == "down"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="_momentum compares a float difference with 0.03, so an exact 3-point move is "
    "'up' or 'flat' depending on where it starts",
)
def test_momentum_exact_three_point_move_is_flat_everywhere():
    from app.main import _momentum

    _control(_momentum([0.0, 0.03]) == "flat", "documented dead-band case")
    # Trend values are win rates rounded to 3 decimals, so exact 0.030 moves are common.
    # 0.533 - 0.503 == 0.030000000000000027 > 0.03.
    assert [_momentum([a, round(a + 0.03, 3)]) for a in (0.0, 0.1, 0.5, 0.503)] == ["flat"] * 4


def test_finalize_rows_whisker_geometry_exact():
    from app.service import finalize_rows

    rows = [
        {"bt_score": 1000.0, "bt_lower": 950.0, "bt_upper": 1050.0},
        {"bt_score": 1100.0, "bt_lower": 1050.0, "bt_upper": 1150.0},
    ]
    out = finalize_rows(rows)
    # Sorted best first; touching CIs (1050 vs 1050) share rank 1.
    assert [r["bt_score"] for r in out] == [1100.0, 1000.0]
    assert [r["rank"] for r in out] == [1, 1]
    assert [(r["ci_left"], r["ci_width"], r["ci_point"]) for r in out] == [
        (50.0, 50.0, 75.0),
        (0.0, 50.0, 25.0),
    ]
    assert (out[0]["ci_lo"], out[0]["ci_hi"]) == (950.0, 1150.0)
    # Zero span (a single degenerate row) divides by the 1.0 fallback, not by zero.
    one = finalize_rows([{"bt_score": 1000.0, "bt_lower": 1000.0, "bt_upper": 1000.0}])
    assert (one[0]["ci_left"], one[0]["ci_width"], one[0]["ci_point"]) == (0.0, 0.0, 0.0)


# ------------------------------------------------------------------------- recon_service


def _recon_task(db):
    c = S.cat(db, "plants")
    return S.task(db, c), S.crit(db, "overall")


def test_method_leaderboard_orders_distinct_means(db):
    from app import recon_service

    t, _ = _recon_task(db)
    for slug, ch in (("a", 0.02), ("b", 0.01)):
        metric(db, S.out(db, t, S.gen(db, slug)), status="ok", chamfer=ch, gt_band_hi=0.015)
    rows = recon_service.recon_method_leaderboard(db, t.id)
    assert [(r["generator"], r["chamfer_mean"], r["species_verdict"]) for r in rows] == [
        ("B", 0.01, "PASS"),
        ("A", 0.02, "FAIL"),
    ]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="recon_method_leaderboard sorts on the 4-dp rounded mean, so a worse method can "
    "outrank a better one that rounds to the same value",
)
def test_method_leaderboard_sorts_on_the_unrounded_mean(db):
    from app import recon_service

    t, _ = _recon_task(db)
    # A (0.012344) is worse than B (0.01234); both display as 0.0123 and the band is 0.01234.
    for slug, ch in (("a", 0.012344), ("b", 0.01234)):
        metric(db, S.out(db, t, S.gen(db, slug)), status="ok", chamfer=ch, gt_band_hi=0.01234)
    rows = recon_service.recon_method_leaderboard(db, t.id)
    # Control: the verdict reads the raw mean and is right.
    _control(
        {r["generator"]: r["species_verdict"] for r in rows} == {"A": "FAIL", "B": "PASS"},
        "verdicts on the raw mean",
    )
    assert [r["generator"] for r in rows] == ["B", "A"]


def _agreement(db, data):
    from app import recon_service

    t, ov = _recon_task(db)
    for slug, ch, bt in data:
        g = S.gen(db, slug)
        metric(db, S.out(db, t, g, asset_format="glb"), status="ok", chamfer=ch)
        if bt is not None:
            rating(db, g, ov, bt=bt)
    return recon_service.agreement(db, t.id)


def test_agreement_perfect_order_is_one(db):
    r = _agreement(db, [("a", 0.1, 1300.0), ("b", 0.2, 1200.0), ("c", 0.3, 1100.0)])
    assert (r["status"], r["spearman"], r["n"]) == ("ok", 1.0, 3)
    assert [x["disagree"] for x in r["rows"]] == [False, False, False]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="agreement() sets 'disagree' by comparing a metric rank over ALL scored methods with "
    "a vote rank over the voted subset; an unvoted method shifts every later metric rank",
)
def test_agreement_disagree_badge_ignores_unvoted_methods(db):
    # c has no votes. Over the three voted methods, chamfer order == vote order exactly, yet d
    # is metric rank 4 and vote rank 3, so it is badged as a disagreement.
    r = _agreement(
        db, [("a", 0.1, 1300.0), ("b", 0.2, 1200.0), ("c", 0.3, None), ("d", 0.4, 1100.0)]
    )
    # Controls: master now ranks the correlated set among itself, so Spearman is exact.
    _control((r["status"], r["n"]) == ("ok", 3), "three voted methods")
    _control(r["spearman"] == 1.0, "Spearman over the voted subset")
    assert [x["disagree"] for x in r["rows"]] == [False, False, False, False]


_TIED = {"a": (0.1, 1000.0), "b": (0.2, 1000.0), "c": (0.3, 900.0)}


def _tied_agreement(order) -> dict:
    session = S.new_db()
    try:
        return _agreement(session, [(s, *_TIED[s]) for s in order])
    finally:
        S.close_db(session)


def test_agreement_is_independent_of_row_order_on_ties():
    # Was 1.0 or 0.5 by insertion order. Tied BT scores now take their average rank:
    # metric ranks [1, 2, 3] against vote ranks [1.5, 1.5, 3] correlate at sqrt(3)/2 = 0.866.
    results = [_tied_agreement(o)["spearman"] for o in (("a", "b", "c"), ("b", "a", "c"))]
    assert results == [0.866, 0.866]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="agreement() breaks tied BT scores by row order for the 'disagree' badge, so the "
    "same data badges a and b as disagreeing or not depending on insertion order",
)
def test_agreement_disagree_badge_is_independent_of_row_order_on_ties():
    first, second = (_tied_agreement(o) for o in (("a", "b", "c"), ("b", "a", "c")))
    _control(first["spearman"] == second["spearman"] == 0.866, "order-free Spearman")
    _control([x["disagree"] for x in first["rows"]] == [False] * 3, "first order")
    assert [x["disagree"] for x in second["rows"]] == [False] * 3


# --------------------------------------------------------------------------- completeness


def _reliability(db, text_scores, recon_scores):
    from app.completeness import recon_reliability_flags
    from app.models import Completeness, TraitRubric

    t, _ = _recon_task(db)
    db.add(TraitRubric(taxon="Danaus plexippus", task_id=t.id))
    db.flush()
    gt, gi = S.gen(db, "txt", paradigm="text_native"), S.gen(db, "img", paradigm="image_recon")
    for g, scores in ((gt, text_scores), (gi, recon_scores)):
        for s in scores:
            db.add(Completeness(output_id=S.out(db, t, g).id, category="x", score=s))
    db.flush()
    (row,) = recon_reliability_flags(db)
    return row


def test_reliability_flag_threshold_control(db):
    row = _reliability(db, [1.0, 1.0], [0.0, 0.0])
    assert (row["text_mean"], row["recon_mean"], row["gap"], row["flag"]) == (1.0, 0.0, 1.0, True)


def test_reliability_flag_is_inclusive_at_the_threshold(db):
    # Scores are k/5 coverage fractions from completeness.derive (5 required parts).
    row = _reliability(db, [0.6, 0.6], [0.0, 0.4])
    assert (row["text_mean"], row["recon_mean"]) == (0.6, 0.2)  # control
    assert row["flag"] is True


# ------------------------------------------------------------------------------ integrity


class _FakeRedis:
    def __init__(self):
        self.counts: dict[str, int] = {}
        self.expiries: dict[str, int] = {}

    def incr(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    def expire(self, key, seconds):
        self.expiries[key] = seconds


def _redis_limiter(monkeypatch, window: float):
    from app import config, integrity

    fake = _FakeRedis()
    mod = types.ModuleType("redis")
    mod.Redis = types.SimpleNamespace(from_url=lambda url: fake)
    monkeypatch.setitem(sys.modules, "redis", mod)
    monkeypatch.setattr(config, "VOTE_RATE_WINDOW", window)
    monkeypatch.setattr(config, "VOTE_RATE_LIMIT", 2)
    monkeypatch.setattr(integrity.time, "time", lambda: 1_000_000.25)
    return integrity.RedisRateLimiter("redis://stand-in"), fake


def test_redis_limiter_fixed_window_control(monkeypatch):
    lim, fake = _redis_limiter(monkeypatch, 60.0)
    assert [lim.allow("s"), lim.allow("s"), lim.allow("s")] == [True, True, False]
    # slot = int(1_000_000.25) // 60 = 16666; the key expires after one window.
    assert fake.counts == {"bio3d:rl:s:16666": 3}
    assert fake.expiries == {"bio3d:rl:s:16666": 60}


def test_redis_limiter_sub_second_window(monkeypatch):
    from app import integrity

    # Control: the in-memory limiter takes the same float setting.
    monkeypatch.setattr(integrity.config, "VOTE_RATE_WINDOW", 0.5)
    assert integrity.InMemoryRateLimiter().allow("s", limit=1) is True
    lim, _ = _redis_limiter(monkeypatch, 0.5)
    assert lim.allow("s") is True


# ----------------------------------------------------------------------------- hero_points


def test_largest_component_keeps_a_connected_cloud():
    from app.hero_points import largest_component

    b = np.random.default_rng(0).normal(size=(200, 3))
    assert len(largest_component(b)) == 200
    # Two far-apart blobs: the larger one survives.
    far = np.random.default_rng(1).normal(size=(60, 3)) + 1000.0
    assert len(largest_component(np.vstack([b, far]))) == 200


def test_largest_component_with_duplicated_points():
    from app.hero_points import largest_component

    b = np.random.default_rng(0).normal(size=(200, 3))
    assert len(largest_component(b)) == 200  # control
    assert len(largest_component(np.vstack([b, b]))) == 400


def _two_box_glb(offset: float) -> bytes:
    import trimesh

    scene = trimesh.Scene()
    for i, dx in enumerate((0.0, offset)):
        scene.add_geometry(
            trimesh.creation.box(extents=(1.0, 1.0, 1.0)),
            node_name=f"n{i}",
            geom_name=f"g{i}",
            transform=trimesh.transformations.translation_matrix((dx, 0.0, 0.0)),
        )
    return scene.export(file_type="glb")


def test_mesh_arrays_reads_an_untransformed_box():
    import trimesh

    from app.hero_points import mesh_arrays

    p, tris = mesh_arrays(trimesh.creation.box(extents=(1.0, 2.0, 4.0)).export(file_type="glb"))
    assert (p.shape, tris.shape) == ((8, 3), (12, 3))
    assert p.min(0).tolist() == [-0.5, -1.0, -2.0]
    assert p.max(0).tolist() == [0.5, 1.0, 2.0]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="hero_points.mesh_arrays ignores glTF node transforms, so parts placed apart in the "
    "scene are stacked at the origin",
)
def test_mesh_arrays_applies_node_translation():
    from app.hero_points import mesh_arrays

    p, _ = mesh_arrays(_two_box_glb(10.0))
    _control(len(p) == 16, "both boxes are read")
    assert (p[:, 0].min(), p[:, 0].max()) == (-0.5, 10.5)


# --------------------------------------------------------------------------- volume_convert


def _sphere_volume() -> np.ndarray:
    z, y, x = np.mgrid[:20, :20, :20]
    return (100.0 * (((x - 10) ** 2 + (y - 10) ** 2 + (z - 10) ** 2) < 36)).astype(np.float32)


def test_volume_to_glb_control(monkeypatch):
    from app import volume_convert

    monkeypatch.setattr(volume_convert, "_load_volume", lambda p: (_sphere_volume(), (1, 1, 1)))
    glb = volume_convert.volume_to_glb("x.nii.gz", threshold=50.0)
    assert glb[:4] == b"glTF"


def test_volume_to_glb_names_a_nan_voxel(monkeypatch):
    # Was: vol.min()/vol.max() are NaN with one NaN voxel, so an in-range threshold was refused as
    # "outside volume range". Master now refuses NaN volumes on purpose and says so.
    from app import volume_convert

    vol = _sphere_volume()
    vol[0, 0, 0] = np.nan
    assert float(np.nanmin(vol)) < 50.0 < float(np.nanmax(vol))  # control: threshold in range
    monkeypatch.setattr(volume_convert, "_load_volume", lambda p: (vol, (1, 1, 1)))
    with pytest.raises(volume_convert.VolumeConvertError) as err:
        volume_convert.volume_to_glb("x.nii.gz", threshold=50.0)
    assert str(err.value) == (
        "x.nii.gz: 1 of 8000 voxels are NaN, so no iso-level can be placed among them"
    )


# -------------------------------------------------------------------- scripts/paper: C-prime


def _estimate_population(frame: int, sampled: int) -> int:
    from scripts.paper.cprime_ingest import estimate

    rows = [
        {
            "anon_id": f"c{i}",
            "stratum": "sem_only_other",
            "inclusion_prob": f"{sampled / frame:.6f}",
            "set": "main",
        }
        for i in range(sampled)
    ]
    final = {r["anon_id"]: {"label": "ok", "source": "agree"} for r in rows}
    return estimate(rows, final, {}, {})["per_stratum"]["sem_only_other"]["population_est"]


def test_cprime_population_estimate_when_k_divides_n():
    # Positive control: an exhaustive stratum and a 1-in-2 stratum come back exactly.
    assert _estimate_population(18, 18) == 18
    assert _estimate_population(18, 9) == 18


def test_cprime_population_estimate_frame_sizes():
    assert _estimate_population(18, 9) == 18  # control
    # The live frame: sem_only_other is 13 of 18, sem_also_completeness is 30 of 91.
    assert _estimate_population(18, 13) == 18
    assert _estimate_population(91, 30) == 91


# ----------------------------------------------------------------- scripts/paper: A-prime


def _power_rows(monkeypatch, tmp_path, n: int) -> dict:
    from scripts.paper import aprime_power as ap

    monkeypatch.setattr(ap, "solve_voters", lambda *a, **k: (n, 0.9))
    monkeypatch.setattr(ap, "realized_gap", lambda *a, **k: 0.1)
    monkeypatch.setattr(ap, "power_curve", lambda *a, **k: [])
    out = tmp_path / "power.json"
    monkeypatch.setattr(sys, "argv", ["aprime_power", "--out", str(out), "--sims", "1"])
    assert ap.main() == 0
    return json.loads(out.read_text())["rows"][0]


def test_aprime_ballots_when_the_cap_never_binds(monkeypatch, tmp_path, capsys):
    # 640 voters: cap = round(0.05 * 640 * 20.5) = 656 > the largest wave-2 cluster (151), so
    # the capped mean equals the raw mean: 640 * 20.5 = 13120.
    row = _power_rows(monkeypatch, tmp_path, 640)
    assert (row["voters_for_80pct"], row["ballots_at_that_n"]) == (640, 13120)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="aprime_power reports ballots_at_that_n = n * MEAN_CLUSTER, ignoring the per-voter "
    "cap the simulation applies (820 reported vs 639 simulated at n=40)",
)
def test_aprime_ballots_respect_the_per_voter_cap(monkeypatch, tmp_path, capsys):
    from scripts.paper import aprime_power as ap

    # n=40: cap = round(0.05 * 40 * 20.5) = 41; capped sizes sum to 735 over 46 clusters.
    _control(int(round(ap.CAP_FRAC * 40 * ap.MEAN_CLUSTER)) == 41, "cap at n=40")
    _control(sum(min(s, 41) for s in ap.WAVE2_CLUSTER_SIZES) == 735, "capped cluster total")
    row = _power_rows(monkeypatch, tmp_path, 40)
    assert row["ballots_at_that_n"] == round(40 * 735 / 46)  # 639


# ------------------------------------------------------------------------- analyse_wave


def _wave(db, ballots: list[int]) -> dict:
    from app.models import VoterSession
    from scripts import analyse_wave

    for i, n in enumerate(ballots):
        db.add(VoterSession(session_id=f"w{i}", cohort="w", n_votes=n))
    db.flush()
    return analyse_wave.analyse(db, "w")


def test_analyse_wave_top_share_control(db):
    r = _wave(db, [30, 10, 10, 10, 10, 10, 10, 10])  # 30 / 100
    assert (r["votes"], r["top_voter_share"]) == (100, 0.3)
    from scripts.analyse_wave import format_report

    assert "ABOVE the 20% pre-registered threshold" in format_report(r)


def test_analyse_wave_top_share_just_over_threshold_is_flagged(db):
    from scripts.analyse_wave import format_report

    r = _wave(db, [189] + [19] * 39 + [13])
    assert r["votes"] == 943  # control: 189 + 741 + 13
    assert 189 / 943 > 0.2
    assert "ABOVE the 20% pre-registered threshold" in format_report(r)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="analyse_wave median_votes takes the upper middle element for an even count "
    "([1, 2, 3, 100] -> 3, not 2.5)",
)
def test_analyse_wave_median_even_count(db):
    r = _wave(db, [1, 2, 3, 100])
    _control(r["votes"] == 106, "ballot total")
    assert r["median_votes"] == 2.5


def test_analyse_wave_median_odd_count(db):
    assert _wave(db, [1, 2, 100])["median_votes"] == 2


# --------------------------------------------------------------- texture_downscale / misc


def test_texture_target_size_exact():
    from app.texture_downscale import target_size

    assert target_size((1024, 512), 1024) is None  # control: already within the cap
    assert target_size((4096, 2048), 1024) == (1024, 512)
    # Python rounds half to even: 3 * (2/3) is 2.0 and 1 * (2/3) rounds to 1.
    assert target_size((3, 1), 2) == (2, 1)
    # An extreme aspect never collapses an edge to 0 pixels.
    assert target_size((8192, 1), 1024) == (1024, 1)


def test_relative_time_unit_boundaries():
    import datetime as dt

    from app.service import _relative_time

    now = dt.datetime.now(dt.timezone.utc)
    assert _relative_time(None) == "—"  # control
    assert _relative_time(now - dt.timedelta(seconds=59)) == "just now"
    assert _relative_time(now - dt.timedelta(minutes=59, seconds=30)) == "59m ago"
    assert _relative_time(now - dt.timedelta(hours=23, minutes=59)) == "23h ago"
    assert _relative_time(now - dt.timedelta(days=3, hours=1)) == "3d ago"
    # A naive value is read as UTC, and a future one clamps to zero seconds.
    assert _relative_time((now + dt.timedelta(hours=1)).replace(tzinfo=None)) == "just now"


def test_wilson_interval_exact():
    from scripts.paper.cprime_agreement import wilson

    assert wilson(0, 0) == (0.0, 1.0)  # control: no data, whole interval
    lo, hi = wilson(3, 10)
    assert (round(lo, 12), round(hi, 12)) == (0.107789287486, 0.603226780020)
    assert wilson(0, 1)[0] == 0.0


def test_png_round_trip_sizes_for_downscale():
    from PIL import Image

    from app.image3d import _downscale_image

    buf = io.BytesIO()
    Image.new("RGB", (3000, 2000)).save(buf, "PNG")
    out = Image.open(io.BytesIO(_downscale_image(buf.getvalue())))
    # 2000 * 1024 / 3000 = 682.67 -> 683.
    assert out.size == (1024, 683)
    small = io.BytesIO()
    Image.new("RGB", (800, 400)).save(small, "PNG")
    assert Image.open(io.BytesIO(_downscale_image(small.getvalue()))).size == (800, 400)
