"""Property tests for `app/calibration.py`'s main invariants (Hypothesis, derandomized).

tests/test_property_fuzz.py already holds kappa's symmetry and upper bound and
`canonical_label`'s slot-order independence; this file adds the rest:

* `cohens_kappa` equals an exact `Fraction` oracle, is at least -1, and does not change when
  the paired rows are reordered or the categories renamed by a bijection.
* `canonical_label` refuses any winner outside {a, b, tie, bad} with a ValueError, and maps
  every one inside it to {first, second, tie, bad}.
* `build_calibration_set` draws, for every criterion that exists, exactly the first
  `min(n, |universe|)` pairs of the seeded shuffle of the active, non-gold pair universe in
  task-id order; the same seed draws the same rows; `replace=False` with the same arguments
  adds nothing; a larger `replace=False` draw tops the set up to the larger prefix.
* `judge_self_consistency`'s flip rate is a share in [0, 1], None only with no complete group.
* `human_vs_judge_kappa` counts at most one label per calibration pair.

It also pins `rank_correlation`'s two paths no other test reached: fewer than three shared
generators, and a real Spearman value. Every database is a private in-memory SQLite, and
nothing touches a GPU, Blender, a subprocess or the network.
"""

from __future__ import annotations

import itertools
import random
from fractions import Fraction

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.calibration import (
    WINNERS,
    build_calibration_set,
    canonical_label,
    cohens_kappa,
    human_vs_judge_kappa,
    judge_self_consistency,
    rank_correlation,
)
from app.models import (
    Base,
    CalibrationPair,
    Category,
    Comparison,
    Criterion,
    Generator,
    JudgeRating,
    JudgeVote,
    ModelOutput,
    Rating,
    Task,
    Vote,
)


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


def _fresh_db() -> tuple[Session, object]:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    return Session(engine), engine


# ---------------------------------------------------------------------------
# cohens_kappa
# ---------------------------------------------------------------------------

_LABEL = st.sampled_from(["first", "second", "tie", "x", "é"])
_PAIRS = st.lists(st.tuples(_LABEL, _LABEL), min_size=1, max_size=40)


def _kappa_oracle(a: list[str], b: list[str]) -> Fraction:
    n = len(a)
    obs = Fraction(sum(x == y for x, y in zip(a, b)), n)
    exp = sum(Fraction(a.count(c), n) * Fraction(b.count(c), n) for c in set(a) | set(b))
    if exp == 1:
        return Fraction(1)
    return (obs - exp) / (1 - exp)


@FAST
@given(_PAIRS)
def test_kappa_equals_the_exact_fraction_oracle_and_is_at_least_minus_one(pairs):
    a, b = [x for x, _ in pairs], [y for _, y in pairs]
    k = cohens_kappa(a, b)
    assert k == pytest.approx(float(_kappa_oracle(a, b)), abs=1e-9)
    assert -1.0 - 1e-9 <= k <= 1.0 + 1e-9


@FAST
@given(_PAIRS, st.randoms(use_true_random=False))
def test_kappa_ignores_the_order_of_the_paired_rows(pairs, rnd):
    shuffled = list(pairs)
    rnd.shuffle(shuffled)
    k1 = cohens_kappa([x for x, _ in pairs], [y for _, y in pairs])
    k2 = cohens_kappa([x for x, _ in shuffled], [y for _, y in shuffled])
    assert k1 == pytest.approx(k2, abs=1e-12)


@FAST
@given(_PAIRS, st.permutations(["first", "second", "tie", "x", "é"]))
def test_kappa_ignores_what_the_categories_are_called(pairs, renamed):
    rename = dict(zip(["first", "second", "tie", "x", "é"], renamed))
    a, b = [x for x, _ in pairs], [y for _, y in pairs]
    k1 = cohens_kappa(a, b)
    k2 = cohens_kappa([rename[x] for x in a], [rename[y] for y in b])
    assert k1 == pytest.approx(k2, abs=1e-12)


@FAST
@given(st.lists(_LABEL, max_size=10), st.lists(_LABEL, max_size=10))
def test_kappa_is_none_exactly_when_there_is_no_paired_data(a, b):
    k = cohens_kappa(a, b)
    if not a or len(a) != len(b):
        assert k is None
    else:
        assert isinstance(k, float)


# ---------------------------------------------------------------------------
# canonical_label
# ---------------------------------------------------------------------------


@FAST
@given(st.text(max_size=8).filter(lambda s: s not in WINNERS), st.integers(), st.integers())
def test_canonical_label_refuses_any_winner_it_does_not_know(winner, x, y):
    with pytest.raises(ValueError, match="unknown winner"):
        canonical_label(winner, x, y)


@FAST
@given(st.sampled_from(sorted(WINNERS)), st.integers(), st.integers())
def test_canonical_label_of_a_known_winner_is_one_of_the_four_labels(winner, x, y):
    label = canonical_label(winner, x, y)
    assert label in {"first", "second", "tie", "bad"}
    if winner in ("tie", "bad"):
        assert label == winner
    elif x != y:
        won = x if winner == "a" else y
        assert label == ("first" if won == min(x, y) else "second")


# ---------------------------------------------------------------------------
# build_calibration_set
# ---------------------------------------------------------------------------

#: Per task: (active, [is_gold for each output]).
_TASKS = st.lists(
    st.tuples(st.booleans(), st.lists(st.booleans(), max_size=5)),
    max_size=4,
)


def _build_world(db, tasks) -> tuple[dict[str, int], list[tuple[int, int, int]]]:
    """Create the tasks; return criterion ids and the expected universe in task-id order."""
    cat = Category(slug="c", name="C")
    gen = Generator(slug="g", name="G")
    db.add_all([cat, gen])
    db.flush()
    crits = {s: Criterion(slug=s, name=s) for s in ("overall", "visual_quality")}
    db.add_all(crits.values())
    universe = []
    for i, (active, golds) in enumerate(tasks):
        task = Task(category_id=cat.id, title=f"t{i}", prompt="p", active=active)
        db.add(task)
        db.flush()
        outs = [
            ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"{i}-{j}.glb", is_gold=g)
            for j, g in enumerate(golds)
        ]
        db.add_all(outs)
        db.flush()
        if active:
            real = sorted(o.id for o in outs if not o.is_gold)
            universe += [(task.id, a, b) for a, b in itertools.combinations(real, 2)]
    db.commit()
    return {s: c.id for s, c in crits.items()}, universe


def _rows(db) -> list[tuple[int, int, int, int]]:
    return sorted(
        (p.criterion_id, p.task_id, p.output_a_id, p.output_b_id)
        for p in db.query(CalibrationPair).all()
    )


def _prefix(universe, seed: int, n: int):
    shuffled = list(universe)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:n]


_SLUGS = st.lists(st.sampled_from(["overall", "visual_quality", "missing"]), max_size=4)


@SLOW
@given(_TASKS, st.integers(0, 12), st.integers(0, 2**32), _SLUGS)
def test_the_draw_is_the_seeded_prefix_of_the_universe_for_every_existing_criterion(
    tasks, n, seed, slugs
):
    db, engine = _fresh_db()
    try:
        crit, universe = _build_world(db, tasks)
        res = build_calibration_set(db, n_per_criterion=n, criteria_slugs=slugs, seed=seed)

        chosen = _prefix(universe, seed, n)
        want_per = {s: (len(chosen) if s in crit else 0) for s in dict.fromkeys(slugs)}
        assert res == {"created": sum(want_per.values()), "per_criterion": want_per}
        assert _rows(db) == sorted(
            (crit[s], *p) for s in dict.fromkeys(slugs) if s in crit for p in chosen
        )
        for _c, t, a, b in _rows(db):
            assert a < b and (t, a, b) in universe

        # The same seed draws the same rows; replace=False with the same draw adds none.
        first = _rows(db)
        build_calibration_set(db, n_per_criterion=n, criteria_slugs=slugs, seed=seed)
        assert _rows(db) == first
        again = build_calibration_set(
            db, n_per_criterion=n, criteria_slugs=slugs, seed=seed, replace=False
        )
        assert again["created"] == 0
        assert _rows(db) == first
    finally:
        db.close()
        engine.dispose()


@SLOW
@given(_TASKS, st.integers(0, 8), st.integers(0, 8), st.integers(0, 2**32))
def test_a_kept_set_is_topped_up_to_the_larger_prefix(tasks, n1, n2, seed):
    db, engine = _fresh_db()
    try:
        crit, universe = _build_world(db, tasks)
        build_calibration_set(db, n_per_criterion=n1, criteria_slugs=["overall"], seed=seed)
        res = build_calibration_set(
            db, n_per_criterion=n2, criteria_slugs=["overall"], seed=seed, replace=False
        )

        small, big = _prefix(universe, seed, n1), _prefix(universe, seed, max(n1, n2))
        assert res["created"] == len(big) - len(small)
        assert _rows(db) == sorted((crit["overall"], *p) for p in big)
    finally:
        db.close()
        engine.dispose()


@FAST
@given(st.integers(max_value=-1))
def test_any_negative_count_is_refused(n):
    db, engine = _fresh_db()
    try:
        with pytest.raises(ValueError, match="n_per_criterion"):
            build_calibration_set(db, n_per_criterion=n)
    finally:
        db.close()
        engine.dispose()


# ---------------------------------------------------------------------------
# The aggregates
# ---------------------------------------------------------------------------

VIEW = "multi4"
_WIN = st.sampled_from(["a", "b", "tie", "bad"])


def _outputs(db, k: int):
    cat = Category(slug="c", name="C")
    gen = Generator(slug="g", name="G")
    crit = Criterion(slug="overall", name="Overall")
    db.add_all([cat, gen, crit])
    db.flush()
    task = Task(category_id=cat.id, title="t", prompt="p")
    db.add(task)
    db.flush()
    outs = [
        ModelOutput(task_id=task.id, generator_id=gen.id, asset_path=f"o{i}.glb") for i in range(k)
    ]
    db.add_all(outs)
    db.flush()
    return task, crit, sorted(o.id for o in outs)


@SLOW
@given(
    st.lists(
        st.tuples(st.integers(0, 5), st.booleans(), _WIN),  # (group, presented swapped?, winner)
        max_size=20,
    )
)
def test_the_flip_rate_is_a_share_of_the_complete_groups(votes):
    db, engine = _fresh_db()
    try:
        task, crit, (lo, hi) = _outputs(db, 2)
        for g, swapped, w in votes:
            a, b = (hi, lo) if swapped else (lo, hi)
            db.add(
                JudgeVote(
                    task_id=task.id,
                    output_a_id=a,
                    output_b_id=b,
                    criterion_id=crit.id,
                    winner=w,
                    view_condition=VIEW,
                    judge_model="m",
                    swap_group=f"g{g}",
                )
            )
        db.commit()

        res = judge_self_consistency(db, crit.id, VIEW)

        sizes = {}
        for g, _s, _w in votes:
            sizes[g] = sizes.get(g, 0) + 1
        assert res["n_groups"] == sum(1 for c in sizes.values() if c == 2)
        if res["n_groups"] == 0:
            assert res["flip_rate"] is None
        else:
            assert 0.0 <= res["flip_rate"] <= 1.0
            assert (res["flip_rate"] * res["n_groups"]).is_integer()
    finally:
        db.close()
        engine.dispose()


@SLOW
@given(
    st.lists(
        st.tuples(
            st.integers(0, 3),
            st.integers(0, 3),
            st.one_of(st.none(), _WIN),  # human winner, or no human vote
            st.one_of(st.none(), _WIN),  # judge winner (canonical order), or no judge vote
        ),
        max_size=6,
    )
)
def test_the_human_vs_judge_count_is_at_most_one_label_per_pair(specs):
    db, engine = _fresh_db()
    try:
        task, crit, o = _outputs(db, 4)
        n_pairs = 0
        seen = set()
        for x, y, hw, jw in specs:
            if x == y or frozenset((x, y)) in seen:
                continue
            seen.add(frozenset((x, y)))
            a, b = o[x], o[y]
            db.add(
                CalibrationPair(task_id=task.id, output_a_id=a, output_b_id=b, criterion_id=crit.id)
            )
            n_pairs += 1
            if hw is not None:
                comp = Comparison(
                    task_id=task.id,
                    output_a_id=a,
                    output_b_id=b,
                    criterion_id=crit.id,
                    session_id="s",
                )
                db.add(comp)
                db.flush()
                db.add(Vote(comparison_id=comp.id, winner=hw, session_id="s"))
            if jw is not None:
                lo, hi = sorted((a, b))
                db.add(
                    JudgeVote(
                        task_id=task.id,
                        output_a_id=lo,
                        output_b_id=hi,
                        criterion_id=crit.id,
                        winner=jw,
                        view_condition=VIEW,
                        judge_model="m",
                        swap_group=f"{lo}-{hi}",
                    )
                )
        db.commit()

        res = human_vs_judge_kappa(db, crit.id, VIEW)

        want_n = sum(
            1
            for x, y, hw, jw in _dedup(specs)
            if hw not in (None, "bad") and jw not in (None, "bad")
        )
        assert res["n"] == want_n <= n_pairs
        assert (res["kappa"] is None) == (want_n == 0)
    finally:
        db.close()
        engine.dispose()


def _dedup(specs):
    seen = set()
    for x, y, hw, jw in specs:
        if x == y or frozenset((x, y)) in seen:
            continue
        seen.add(frozenset((x, y)))
        yield x, y, hw, jw


# ---------------------------------------------------------------------------
# rank_correlation
# ---------------------------------------------------------------------------


def _ratings(db, human: list[float], vlm: list[float]) -> int:
    crit = Criterion(slug="overall", name="Overall")
    db.add(crit)
    db.flush()
    for i in range(max(len(human), len(vlm))):
        g = Generator(slug=f"g{i}", name=f"G{i}")
        db.add(g)
        db.flush()
        if i < len(human):
            db.add(Rating(generator_id=g.id, criterion_id=crit.id, bt_score=human[i]))
        if i < len(vlm):
            db.add(
                JudgeRating(
                    generator_id=g.id,
                    criterion_id=crit.id,
                    view_condition=VIEW,
                    judge_model="m",
                    bt_score=vlm[i],
                )
            )
    db.commit()
    return crit.id


@pytest.mark.parametrize(
    ("human", "vlm", "want"),
    [
        ([1.0, 2.0, 3.0], [10.0, 20.0, 30.0], {"spearman": pytest.approx(1.0), "n": 3}),
        ([1.0, 2.0, 3.0], [30.0, 20.0, 10.0], {"spearman": pytest.approx(-1.0), "n": 3}),
        # ranks (1, 2, 3, 4) vs (2, 1, 4, 3): d^2 = 4, rho = 1 - 6*4 / (4*15) = 0.6
        ([1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0], {"spearman": pytest.approx(0.6), "n": 4}),
        # Only two generators carry both ratings: too few to rank.
        ([1.0, 2.0, 3.0], [5.0, 6.0], {"spearman": None, "n": 2}),
        ([1.0, 2.0, 3.0], [7.0, 7.0, 7.0], {"spearman": None, "n": 3}),
    ],
)
def test_rank_correlation_over_the_shared_generators(human, vlm, want):
    db, engine = _fresh_db()
    try:
        crit_id = _ratings(db, human, vlm)
        assert rank_correlation(db, crit_id, VIEW) == want
        assert rank_correlation(db, crit_id, "single") == {"spearman": None, "n": 0}
    finally:
        db.close()
        engine.dispose()
