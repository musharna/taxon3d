"""Regression tests from the 2026-12-15 correctness review of `app/service.py`.

Each defect is reproduced on a private in-memory database beside a positive control that the
valid path still works, and the aggregate passes (a board, a ballot, every scoring caller) are
tested with the bad row beside good ones, so one bad row is seen to cost only itself.
"""

from __future__ import annotations

import logging

import pytest

from app import config, kingdoms, reference_provenance, service
from app.models import CommissionAttempt, ModelScope
from tests._service_db import (
    FakeBT,
    cat,
    close_db,
    crit,
    gen,
    new_db,
    out,
    record_bt,
    task,
)
from tests._service_trait_rows import rubric, verdict


@pytest.fixture
def db():
    s = new_db()
    yield s
    close_db(s)


# --------------------------------------------------------------------------------------------
# procedural_scorecard: a mesh_stats_json that parses but is not an object
# --------------------------------------------------------------------------------------------


def _attempt(db, g, t, stats, status="ok"):
    a = CommissionAttempt(
        task_id=t.id,
        model_id=g.slug,
        generator_id=g.id,
        status=status,
        status_oneshot=status,
        rounds=1,
        mesh_stats_json=stats,
        protocol="repair",
    )
    db.add(a)
    db.flush()
    return a


@pytest.mark.parametrize("stats", ["[]", "[1, 2]", '"vertices"', "5", "true"])
def test_a_non_object_mesh_stats_is_that_rows_named_error_not_the_boards(db, stats):
    """`json.loads(...).get` on a list, string or number raised AttributeError, which the
    `(ValueError, TypeError)` handler did not catch, so one such attempt 500'd /procedural and
    /api/procedural.json for every model. It is that generator's row's error, as an unparseable
    one already is, and the other generator's row is untouched."""
    c = cat(db, "plants")
    t1, t2 = task(db, c), task(db, c)
    bad = gen(db, "bad", "Bad", paradigm="procedural_llm")
    good = gen(db, "good", "Good", paradigm="procedural_llm")
    _attempt(db, bad, t1, '{"vertices": 10}')
    a = _attempt(db, bad, t2, stats)
    _attempt(db, good, t1, '{"vertices": 7}')
    _attempt(db, good, t2, '{"vertices": 9}')
    db.commit()

    rows = {r["model"]: r for r in service.procedural_scorecard(db, judge_model="j")}

    assert rows["Good"]["median_verts"] == 8
    assert "median_verts_error" not in rows["Good"]
    assert rows["Bad"]["median_verts"] is None
    assert rows["Bad"]["median_verts_error"].startswith(
        f"commission attempt {a.id}: unreadable mesh_stats_json {stats!r}"
    )
    # Everything else on the bad row is still reported.
    assert (rows["Bad"]["attempts"], rows["Bad"]["valid"]) == (2, 2)


def test_an_object_mesh_stats_still_gives_the_median(db):
    t = task(db, cat(db, "plants"))
    g = gen(db, "p", "P", paradigm="procedural_llm")
    _attempt(db, g, t, '{"vertices": 4}')
    db.commit()
    (row,) = service.procedural_scorecard(db, judge_model="j")
    assert row["median_verts"] == 4 and "median_verts_error" not in row


# --------------------------------------------------------------------------------------------
# load_scopes: a parts_json that parses but is not a list of part names
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "parts", ["5", '"whole_plant"', '{"foliage": 1}', "true", '["foliage", 3]', '[["fruit"]]']
)
def test_a_parts_json_that_is_not_a_list_of_names_is_logged_and_left_unscoped(db, caplog, parts):
    """`parts_json` is documented as a JSON list of part names. A number crashed
    `scope.is_assessable` (`set(5)`) in every caller — /procedural, trait recompute and
    calibration — over one row; a string was read character by character, so `"whole_plant"`
    made nothing assessable; an object was read by its keys. Each is now handled like a row that
    does not parse: logged at ERROR naming the output, and that output reads as not scoped yet.
    The good row beside it is still loaded."""
    t = task(db, cat(db, "plants"))
    g = gen(db, "g")
    o_bad, o_good = out(db, t, g), out(db, t, g)
    db.add(ModelScope(output_id=o_bad.id, judge_model="j", is_plant=True, parts_json=parts))
    db.add(ModelScope(output_id=o_good.id, judge_model="j", is_plant=True, parts_json='["fruit"]'))
    db.commit()

    with caplog.at_level(logging.ERROR, logger="app.service"):
        scopes = service.load_scopes(db)

    assert scopes == {o_good.id: {"is_plant": True, "visible_parts": ["fruit"]}}
    (rec,) = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert f"output {o_bad.id}:" in rec.getMessage()
    assert parts in rec.getMessage()


def test_a_non_list_parts_json_no_longer_crashes_trait_scoring(db):
    """The caller-level symptom: recompute_trait_scores raised TypeError over one `5` row."""
    from app.models import TraitCalibration, TraitScore

    t = task(db, cat(db, "plants"))
    g = gen(db, "g")
    r = rubric(db, t)
    o_bad, o_good = out(db, t, g), out(db, t, g)
    db.add(ModelScope(output_id=o_bad.id, judge_model="j", is_plant=True, parts_json="5"))
    db.add(ModelScope(output_id=o_good.id, judge_model="j", is_plant=True, parts_json="[]"))
    db.add(TraitCalibration(trait_class="habit", kappa=0.9, n=30, accepted=True))
    for o in (o_bad, o_good):
        verdict(db, o, r, "habit", "habit", "present_correct", judge="j")
    db.commit()

    assert service.recompute_trait_scores(db, judge_model="j") == {"outputs": 2}
    got = {s.output_id: s.n_scored for s in db.query(TraitScore).all()}
    # Unscoped, so it fails open as an output with no scope row does: its habit verdict counts.
    assert got[o_bad.id] == 1
    # Scoped with no visible whole plant, so habit is not assessable on it.
    assert got[o_good.id] == 0


# --------------------------------------------------------------------------------------------
# reference_images_for_task: an exempt task's meta_json that is not an object
# --------------------------------------------------------------------------------------------


class _Storage:
    def exists(self, rel):
        return False

    def url_for(self, rel):
        return f"https://cdn/{rel}"


@pytest.fixture
def exempt(monkeypatch):
    service.reference_gallery_cache_clear()
    monkeypatch.setattr(config, "INPUT_REFERENCE_EXEMPT_SLUGS", {"hordeum_vulgare"})
    monkeypatch.setattr(
        reference_provenance, "cleared_reference_images", lambda: {"a.jpg", "b.jpg"}
    )
    monkeypatch.setattr(service, "get_storage", lambda: _Storage())
    yield
    service.reference_gallery_cache_clear()


@pytest.mark.parametrize(
    "meta",
    [
        "[1]",
        '"uploads/a.jpg"',
        "5",
        '{"input_image": ["uploads/a.jpg"]}',
        '{"input_image": {"path": "uploads/a.jpg"}}',
    ],
)
def test_an_exempt_tasks_non_object_meta_costs_one_photo_not_the_ballot(db, exempt, meta):
    """The loop's own comment says a malformed meta row must not crash the ballot, but it caught
    only ValueError/TypeError: a list, string or number `meta_json` raised AttributeError on
    `.get`, and a list or object `input_image` raised TypeError (unhashable) on the `seen` check
    — every ballot of the exempt taxon was a 500. The bad row is skipped; the good one shows."""
    t = task(db, cat(db, "plants"), "Hordeum vulgare — MRI root")
    g = gen(db, "g")
    out(db, t, g, meta_json=meta)
    out(db, t, g, meta_json='{"input_image": "uploads/b.jpg"}')
    db.commit()
    assert service.reference_images_for_task(db, t) == [
        {"url": "https://cdn/uploads/b.jpg", "credit": "reconstruction input photo"}
    ]


# --------------------------------------------------------------------------------------------
# kingdom boards: n_games is a count on the live path as on the cached one
# --------------------------------------------------------------------------------------------


def _kingdom_seed(db):
    c = crit(db)
    t = task(db, cat(db, "plants"))
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    out(db, t, g1), out(db, t, g2)
    db.commit()
    return c, t, g1, g2


def test_live_kingdom_board_n_games_is_an_int_like_the_cached_board(db, monkeypatch):
    """`ranking.bradley_terry` tallies games as floats, and `kingdom_leaderboard_rows` passed
    them through, so before the first /admin/recompute a kingdom board printed "3.0" in the
    Votes column and "27.0 more votes → firm" in its status, while the cached path (an Integer
    column) and the verified board printed 3. The docstrings promise the two paths are the same
    shape."""
    _c, t, g1, g2 = _kingdom_seed(db)
    record_bt(monkeypatch, FakeBT(n_games={g1.id: 3.0, g2.id: 3.0}))
    rows = service.kingdom_leaderboard_rows(db, "overall", {t.category_id})
    assert [r["n_games"] for r in rows] == [3, 3]
    assert all(type(r["n_games"]) is int for r in rows)
    assert service.firm_status(rows[0]["n_games"])["label"] == "27 more votes → firm"


def test_live_kingdom_judge_board_n_games_is_an_int(db, monkeypatch):
    _c, t, g1, g2 = _kingdom_seed(db)
    record_bt(monkeypatch, FakeBT(n_games={g1.id: 2.0, g2.id: 0.0}))
    rows = service.kingdom_judge_leaderboard_rows(db, "overall", "multi4", {t.category_id})
    assert [(r["generator"], r["n_games"]) for r in rows] == [("G1", 2)]
    assert type(rows[0]["n_games"]) is int


# --------------------------------------------------------------------------------------------
# generator_display_names: labels are unique even when slug suffixes collide
# --------------------------------------------------------------------------------------------


def test_display_names_stay_unique_when_two_slugs_share_a_suffix(db):
    """Same-named generators are told apart by the slug after its first hyphen, but two slugs
    can share that tail ("xfrog-rose", "sketchfab-rose"): both read "Rose · rose", which broke
    the documented UNIQUE label, and /models, which keys coverage and BT rows by this label,
    showed one generator's numbers on the other's card. A colliding tail falls back to the full
    slug, which the schema keeps unique."""
    a = gen(db, "xfrog-rose", "Rose")
    b = gen(db, "sketchfab-rose", "Rose")
    c = gen(db, "xfrog-AG15", "Rose")
    d = gen(db, "solo", "Solo")
    db.commit()
    names = service.generator_display_names(db)
    assert names == {
        a.id: "Rose · xfrog-rose",
        b.id: "Rose · sketchfab-rose",
        c.id: "Rose · AG15",
        d.id: "Solo",
    }
    assert len(set(names.values())) == len(names)


def test_display_names_use_every_full_slug_when_one_equals_another_tail(db):
    """Slugs `a-b` and `c-b` share the tail `b` and take their full slugs, but the tail of
    `x-a-b` is `a-b`: the whole group then reads by full slug, which is always unique."""
    a = gen(db, "a-b", "Rose")
    c = gen(db, "c-b", "Rose")
    x = gen(db, "x-a-b", "Rose")
    db.commit()
    assert service.generator_display_names(db) == {
        a.id: "Rose · a-b",
        c.id: "Rose · c-b",
        x.id: "Rose · x-a-b",
    }


def test_display_names_keep_the_short_suffix_when_it_is_unique(db):
    a = gen(db, "xfrog-AG15-s2", "XfrogPlants")
    b = gen(db, "xfrog-AG16-s1", "XfrogPlants")
    db.commit()
    assert service.generator_display_names(db) == {
        a.id: "XfrogPlants · AG15-s2",
        b.id: "XfrogPlants · AG16-s1",
    }


# --------------------------------------------------------------------------------------------
# kingdom_scope_stats: a failure returns None, and is logged
# --------------------------------------------------------------------------------------------


def test_a_kingdom_stats_failure_is_logged_not_silent(db, monkeypatch, caplog):
    """The docstring promises None on any error so a page never breaks, but the error was
    dropped without a word: a stats strip that vanished on every page left nothing in the logs
    to say why."""

    def boom(_db, _k):
        raise RuntimeError("kingdom map unreadable")

    monkeypatch.setattr(kingdoms, "category_ids_for_kingdom", boom)
    with caplog.at_level(logging.ERROR, logger="app.service"):
        assert service.kingdom_scope_stats(db, "plantae") is None
    (rec,) = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "plantae" in rec.getMessage()
    assert rec.exc_info and "kingdom map unreadable" in str(rec.exc_info[1])


def test_kingdom_stats_still_count_when_nothing_fails(db, caplog):
    t = task(db, cat(db, "plants"))
    del t
    db.commit()
    with caplog.at_level(logging.ERROR, logger="app.service"):
        got = service.kingdom_scope_stats(db, "all")
    assert got == {"tasks": 1, "votes": 0, "updated": "—"}
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


# --------------------------------------------------------------------------------------------
# tier_perceptual_ranking: the memo follows the tiers, not only the judge votes
# --------------------------------------------------------------------------------------------


def _tier_seed(db):
    from app.models import TaskDifficulty
    from tests._service_db import judge_vote

    c = crit(db)
    t = task(db, cat(db, "plants"))
    db.add(TaskDifficulty(task_id=t.id, tier="easy"))
    g1, g2 = gen(db, "g1"), gen(db, "g2")
    o1, o2 = out(db, t, g1), out(db, t, g2)
    judge_vote(db, o1, o2, c, "a")
    db.commit()
    return t


def _tier_matches(board):
    return {b["tier"]: b["n_matches"] for b in board}


def test_a_retiered_task_moves_its_votes_on_the_next_load(db, monkeypatch):
    """The memo was keyed on the judge votes alone (count, max id), so re-tiering a task with
    `difficulty.set_task_difficulty` or `materialize_task_difficulty` left /difficulty ranking
    that task's votes in its old tier until an unrelated judge vote landed or the process
    restarted. The tier map is now part of the key."""
    from app import difficulty

    monkeypatch.setattr(service, "_perceptual_cache", {})
    t = _tier_seed(db)
    assert _tier_matches(service.tier_perceptual_ranking(db)) == {
        "easy": 1,
        "moderate": 0,
        "hard": 0,
    }
    difficulty.set_task_difficulty(db, t.id, "hard")
    assert _tier_matches(service.tier_perceptual_ranking(db)) == {
        "easy": 0,
        "moderate": 0,
        "hard": 1,
    }


def test_an_unchanged_tier_map_is_still_served_from_the_memo(db, monkeypatch):
    monkeypatch.setattr(service, "_perceptual_cache", {})
    _tier_seed(db)
    first = service.tier_perceptual_ranking(db)
    assert service.tier_perceptual_ranking(db) is first


# --------------------------------------------------------------------------------------------
# Branch coverage: a winner that is none of a / b / tie counts for nothing
# --------------------------------------------------------------------------------------------


def test_a_vote_with_an_unknown_winner_adds_nothing_to_the_trend(db):
    import datetime as dt

    from tests._service_db import T0, vote

    c = crit(db)
    t = task(db, cat(db, "plants"))
    o1, o2 = out(db, t, gen(db, "g1")), out(db, t, gen(db, "g2"))
    for i in range(4):
        vote(db, o1, o2, c, "a", created=T0 + dt.timedelta(hours=i))
    db.commit()
    clean = service.generator_trend_series(db, c.id, n_buckets=4)
    vote(db, o1, o2, c, "skipped", created=T0 + dt.timedelta(hours=2))
    db.commit()
    assert service.generator_trend_series(db, c.id, n_buckets=4) == clean
    assert clean == {o1.generator_id: [1.0] * 4, o2.generator_id: [0.0] * 4}


def test_a_judge_vote_with_an_unknown_winner_is_no_tier_match(db, monkeypatch):
    from tests._service_db import judge_vote

    monkeypatch.setattr(service, "_perceptual_cache", {})
    t = _tier_seed(db)
    o1, o2 = db.query(service.ModelOutput).filter_by(task_id=t.id).order_by("id").all()
    judge_vote(db, o1, o2, crit(db, "other"), "a")  # another criterion: not in this board
    judge_vote(db, o1, o2, db.query(service.Criterion).filter_by(slug="overall").one(), "skip")
    db.commit()
    assert _tier_matches(service.tier_perceptual_ranking(db)) == {
        "easy": 1,
        "moderate": 0,
        "hard": 0,
    }
