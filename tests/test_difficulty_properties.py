"""Hypothesis property tests for `app/difficulty.py`'s main invariants.

Each property is one the module documents or its callers rely on:

* `_mean` is a mean: None for nothing, else finite for finite input and between the smallest
  and largest value, whatever the order.
* `_row_stats` rates are fractions, and a mean is None exactly when nothing fed it.
* `species_slug_for_task` either refuses (ValueError) or returns a non-empty slug with no space
  or em dash, that ignores everything after the first dash and is its own slug.
* `set_task_difficulty` is an upsert: any sequence of assignments, committed or not, leaves one
  row per task holding the last tier and rationale.
* `materialize_task_difficulty` accounts for every task: materialized + skipped == tasks, and a
  bad title never raises.
* Both scorecards conserve outputs: every non-gold output (in scope) is counted exactly once,
  whatever tier its task holds and whatever paradigm its generator holds, and the two cards
  agree tier by tier.

Every test is derandomized, bounded, writes no example database and builds a private in-memory
database per example (tests/_service_db.py), so a run is the same run every time.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import select

from app import paradigms
from app.difficulty import (
    TIERS,
    _mean,
    _row_stats,
    materialize_task_difficulty,
    paradigm_tier_scorecard,
    set_task_difficulty,
    species_slug_for_task,
    tier_scorecard,
)
from app.models import Category, Generator, ModelOutput, Task, TaskDifficulty, TaxonDifficulty
from tests._service_db import close_db, new_db


def _settings(n: int):
    return settings(
        max_examples=n,
        derandomize=True,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


FAST = _settings(300)
SLOW = _settings(60)

finite = st.floats(allow_nan=False, allow_infinity=False)


# --------------------------------------------------------------------------------- _mean


@FAST
@given(st.lists(finite, min_size=1, max_size=30), st.randoms(use_true_random=False))
def test_mean_is_finite_bounded_and_order_free(xs, rnd):
    m = _mean(xs)
    assert isinstance(m, float)
    assert math.isfinite(m)
    assert min(xs) <= m <= max(xs)
    shuffled = list(xs)
    rnd.shuffle(shuffled)
    assert _mean(shuffled) == m


@FAST
@given(finite, st.integers(min_value=1, max_value=50))
def test_mean_of_equal_values_is_that_value(x, n):
    assert _mean([x] * n) == x


def test_mean_of_nothing_is_none():
    assert _mean([]) is None


# ----------------------------------------------------------------------------- _row_stats

_frac = st.floats(min_value=0.0, max_value=1.0)
_acc = st.fixed_dictionaries(
    {
        "n_outputs": st.integers(min_value=0, max_value=100),
        "n_scored": st.integers(min_value=0, max_value=100),
        "chamfer": st.lists(st.floats(min_value=0.0, max_value=10.0), max_size=8),
        "fscore": st.lists(_frac, max_size=8),
        "structural": st.lists(_frac, max_size=8),
        "verdicts": st.lists(st.sampled_from(["PASS", "FAIL", "pass", ""]), max_size=8),
        "completeness": st.lists(_frac, max_size=8),
        "complete_cats": st.lists(
            st.sampled_from(["complete", "partial-organism", "fragment", "malformed", ""]),
            max_size=8,
        ),
    }
)


@FAST
@given(_acc)
def test_row_stats_rates_are_fractions_and_means_are_none_only_when_empty(a):
    s = _row_stats(a)
    assert (s["n_outputs"], s["n_scored"]) == (a["n_outputs"], a["n_scored"])
    assert s["completeness_n"] == len(a["complete_cats"])
    for key, src in [
        ("mean_chamfer", "chamfer"),
        ("mean_fscore", "fscore"),
        ("mean_structural", "structural"),
        ("mean_completeness", "completeness"),
    ]:
        assert (s[key] is None) == (not a[src])
        if a[src]:
            assert min(a[src]) <= s[key] <= max(a[src])
    for key, src, hit in [
        ("species_pass_rate", "verdicts", "PASS"),
        ("pct_complete", "complete_cats", "complete"),
    ]:
        if a[src]:
            assert s[key] == sum(1 for v in a[src] if v == hit) / len(a[src])
            assert 0.0 <= s[key] <= 1.0
        else:
            assert s[key] is None


# ------------------------------------------------------------------ species_slug_for_task

_head = st.text(
    alphabet=st.characters(blacklist_characters="—", blacklist_categories=("Cs",)), max_size=30
)


@FAST
@given(st.text(max_size=60))
def test_slug_is_refused_or_clean(title):
    task = SimpleNamespace(id=1, title=title)
    try:
        slug = species_slug_for_task(task)
    except ValueError as exc:
        assert str(exc) == f"task 1 title yields no species slug: {title!r}"
        assert title.split("—")[0].strip() == ""
        return
    assert slug
    assert " " not in slug
    assert "—" not in slug
    assert slug == slug.strip()
    # a slug is its own slug (what the rubric keys and ReconTask.species_slug hold)
    assert species_slug_for_task(SimpleNamespace(id=1, title=slug)) == slug


@FAST
@given(_head, st.text(max_size=30))
def test_slug_ignores_everything_after_the_first_dash(head, tail):
    bare = SimpleNamespace(id=1, title=head)
    dashed = SimpleNamespace(id=1, title=f"{head}—{tail}")
    try:
        expected = species_slug_for_task(bare)
    except ValueError:
        try:
            species_slug_for_task(dashed)
        except ValueError:
            return
        raise AssertionError("dashed title resolved where its head did not") from None
    assert species_slug_for_task(dashed) == expected


# -------------------------------------------------------------------- set_task_difficulty


def _db():
    db = new_db()
    db.autoflush = False  # as app.database.SessionLocal
    return db


def _tasks(db, titles):
    cat = Category(slug="c", name="C")
    db.add(cat)
    db.flush()
    tasks = [Task(category_id=cat.id, title=t, prompt="p") for t in titles]
    db.add_all(tasks)
    db.flush()
    db.commit()
    return tasks


@SLOW
@given(
    st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=2),
            st.sampled_from(TIERS),
            st.text(max_size=5),
            st.booleans(),
        ),
        max_size=12,
    )
)
def test_assignments_in_any_order_leave_one_row_per_task_with_the_last_value(steps):
    db = _db()
    try:
        tasks = _tasks(db, ["Rosa — a", "Rosa — b", "Rosa — c"])
        last: dict[int, tuple[str, str]] = {}
        for idx, tier, why, commit in steps:
            tid = tasks[idx].id
            set_task_difficulty(db, tid, tier, why, commit=commit)
            last[tid] = (tier, why)
        db.commit()
        db.expire_all()
        rows = db.execute(select(TaskDifficulty).order_by(TaskDifficulty.task_id)).scalars()
        assert [(r.task_id, r.tier, r.rationale) for r in rows] == [
            (tid, *last[tid]) for tid in sorted(last)
        ]
    finally:
        close_db(db)


# ----------------------------------------------------------- materialize_task_difficulty

_title = st.one_of(
    st.sampled_from(["Rosa — t", "Zea mays — t", "Cucumis — t", " — none", "", "rosa"]),
    st.text(max_size=12),
)


@SLOW
@given(st.lists(_title, max_size=8))
def test_materialize_accounts_for_every_task_and_never_raises(titles):
    db = _db()
    try:
        _tasks(db, titles)
        db.add_all(
            [
                TaxonDifficulty(species_slug="rosa", tier="hard"),
                TaxonDifficulty(species_slug="zea_mays", tier="easy"),
            ]
        )
        db.commit()
        res = materialize_task_difficulty(db)
        assert res["materialized"] + len(res["skipped"]) == len(titles)
        assert res["taxa"] == 2
        stored = db.execute(select(TaskDifficulty)).scalars().all()
        assert len(stored) == res["materialized"]
        assert {tid for tid, _ in res["skipped"]}.isdisjoint({r.task_id for r in stored})
    finally:
        close_db(db)


# ------------------------------------------------------------------- scorecard conservation

_paradigm = st.one_of(st.sampled_from(paradigms.PARADIGMS), st.sampled_from(["", "zz_new"]))
_tier = st.one_of(st.none(), st.sampled_from(TIERS), st.sampled_from(["Hard", "extreme"]))


@SLOW
@given(
    gens=st.lists(_paradigm, min_size=1, max_size=4),
    task_tiers=st.lists(st.tuples(_tier, st.booleans()), min_size=1, max_size=4),
    outs=st.lists(
        st.tuples(st.integers(0, 3), st.integers(0, 3), st.booleans()),
        max_size=12,
    ),
    scope_first_category=st.booleans(),
)
def test_scorecards_count_every_non_gold_output_once(gens, task_tiers, outs, scope_first_category):
    db = _db()
    try:
        cat_a, cat_b = Category(slug="a", name="A"), Category(slug="b", name="B")
        db.add_all([cat_a, cat_b])
        db.flush()
        g_rows = [Generator(slug=f"g{i}", name=f"G{i}", paradigm=p) for i, p in enumerate(gens)]
        t_rows = [
            Task(category_id=(cat_a if in_a else cat_b).id, title=f"T{i}", prompt="p")
            for i, (_, in_a) in enumerate(task_tiers)
        ]
        db.add_all(g_rows + t_rows)
        db.flush()
        for t, (tier, _) in zip(t_rows, task_tiers, strict=True):
            if tier is not None:
                db.add(TaskDifficulty(task_id=t.id, tier=tier))
        expected: dict[str, int] = {}
        for k, (ti, gi, gold) in enumerate(outs):
            t = t_rows[ti % len(t_rows)]
            g = g_rows[gi % len(g_rows)]
            db.add(ModelOutput(task_id=t.id, generator_id=g.id, asset_path=f"{k}", is_gold=gold))
            in_scope = not scope_first_category or t.category_id == cat_a.id
            if not gold and in_scope:
                tier = task_tiers[ti % len(t_rows)][0] or "untiered"
                expected[tier] = expected.get(tier, 0) + 1
        db.commit()

        scope = {cat_a.id} if scope_first_category else None
        by_gen = tier_scorecard(db, category_ids=scope)
        by_pgm = paradigm_tier_scorecard(db, category_ids=scope)
        for card, key in [(by_gen, "generator"), (by_pgm, "paradigm")]:
            tiers = [b["tier"] for b in card]
            assert tiers[:4] == [*TIERS, "untiered"]
            assert len(tiers) == len(set(tiers))
            got = {b["tier"]: sum(r["n_outputs"] for r in b["rows"]) for b in card}
            assert {t: n for t, n in got.items() if n} == expected
            for b in card:
                names = [r[key] for r in b["rows"]]
                assert len(names) == len(set(names))
                for r in b["rows"]:
                    assert r["n_outputs"] >= 1
                    assert 0 <= r["n_scored"] <= r["n_outputs"]
    finally:
        close_db(db)
