"""Work-count guards for the hot read paths: count SQL statements and storage calls, never time.

Every board, ballot and research page here runs against managed Postgres in production, where
each statement is a network round trip. A loop that fetches one row per vote, per score or per
rating row is free against the in-process SQLite this suite uses and costs `rows x RTT` live.
The repo already fixed three of these (`tests/test_leaderboard_query_count.py`,
`tests/test_coverage_query_count.py`, `tests/test_matches_for_scope_perf.py`, and the bulk load
at `app/main.py` `_leaderboard_rows`). This file pins the paths those did not reach.

Shape of each test:

* seed a small scope, count the statements one call issues, seed a bigger scope, count again,
  and assert the two counts are EQUAL: a path whose cost is per-request, not per-row, issues
  the same statements whatever the corpus size. Counts are taken with the session's identity
  map emptied (`expunge_all`), as each production request starts with an empty one; otherwise
  a `db.get` would be answered from memory and hide exactly the per-row fetch being measured.
* a positive control in every test: the call's RESULT for the seeded rows is compared with
  literals, so a test cannot pass by measuring a call that silently did nothing, and the
  counter itself is shown to see statements.

A path that does fetch per row today is kept as `xfail(strict=True)`: the test is the
reproduction, and it turns red (XPASS) the day the path is batched, so the marker comes off with
the fix. Source modules are deliberately not edited here.
"""

from __future__ import annotations

import re
import uuid

import pytest
from sqlalchemy import event, select

from app import matchmaking, service
from app.models import (
    CalibrationPair,
    Category,
    Comparison,
    Completeness,
    Criterion,
    Generator,
    JudgeRating,
    JudgeVote,
    KingdomJudgeRating,
    KingdomRating,
    ModelOutput,
    Rating,
    Task,
    TaskDifficulty,
    TraitRubric,
    TraitScore,
    Vote,
)
from tests.factories import mark_evaluated

SMALL, BIG = 2, 10


# --------------------------------------------------------------------------- instruments


class _Statements:
    """Record every SQL statement the session's engine sends while the block is open."""

    def __init__(self, db):
        self.engine = db.get_bind()
        self.sql: list[str] = []

    def _hook(self, conn, cursor, statement, params, context, executemany):  # noqa: ANN001, ARG002
        self.sql.append(statement)

    def __enter__(self):
        event.listen(self.engine, "before_cursor_execute", self._hook)
        return self

    def __exit__(self, *exc):
        event.remove(self.engine, "before_cursor_execute", self._hook)
        return False

    @property
    def n(self) -> int:
        return len(self.sql)

    def from_table(self, table: str) -> int:
        """Statements whose main FROM is `table` (a joined table does not count)."""
        pat = re.compile(rf"\bFROM {re.escape(table)}\b")
        return sum(1 for s in self.sql if pat.search(s))


def _count(db, fn):
    """Run fn on an empty identity map; return (result, statements)."""
    db.flush()
    db.expunge_all()
    with _Statements(db) as st:
        result = fn()
    return result, st


def test_the_counter_sees_statements_and_filters_by_table(db_session):
    """Positive control for the instrument every other test leans on."""
    _, st = _count(
        db_session,
        lambda: (
            db_session.execute(select(Generator.id).limit(1)).all(),
            db_session.execute(select(Task.id).limit(1)).all(),
            db_session.execute(select(Task.id).limit(1)).all(),
        ),
    )
    assert st.n == 3
    assert st.from_table("task") == 2
    assert st.from_table("generator") == 1
    assert st.from_table("model_output") == 0


# --------------------------------------------------------------------------- seeding


def _tag() -> str:
    return uuid.uuid4().hex[:8]


def _criterion(db) -> Criterion:
    crit = db.execute(select(Criterion).where(Criterion.slug == "overall")).scalars().first()
    if crit is None:
        crit = Criterion(slug="overall", name="Overall")
        db.add(crit)
        db.flush()
    return crit


def _task(db, tag: str, *, tier: str | None = None, taxon: str | None = None) -> Task:
    cat = Category(slug=f"wc-{tag}", name=f"WC {tag}")
    db.add(cat)
    db.flush()
    t = Task(category_id=cat.id, title=f"wc task {tag}", prompt="p", active=True)
    db.add(t)
    db.flush()
    if tier is not None:
        db.add(TaskDifficulty(task_id=t.id, tier=tier))
    if taxon is not None:
        db.add(TraitRubric(task_id=t.id, taxon=taxon))
    db.flush()
    return t


def _gens_and_outputs(db, task: Task, tag: str, n: int, *, paradigm: str = "text_native"):
    """n DISTINCT generators, one output each, so no lookup can be shared between rows."""
    gens, outs = [], []
    for i in range(n):
        g = Generator(slug=f"wc-{tag}-{i}", name=f"WC{tag}g{i}", kind="model", paradigm=paradigm)
        db.add(g)
        db.flush()
        o = ModelOutput(task_id=task.id, generator_id=g.id, asset_path=f"wc/{tag}/{i}.glb")
        db.add(o)
        db.flush()
        gens.append(g)
        outs.append(o)
    return gens, outs


# =========================================================================== Mode-C trait boards


def _trait_scope(db, n: int, *, tier: str = "hard"):
    tag = _tag()
    task = _task(db, tag, tier=tier)
    gens, outs = _gens_and_outputs(db, task, tag, n)
    for i, o in enumerate(outs):
        db.add(TraitScore(output_id=o.id, botanical_accuracy=round(0.1 * (i + 1), 1)))
    db.flush()
    return [g.name for g in gens]


@pytest.mark.xfail(
    strict=True,
    reason="trait_leaderboard (on public /coverage) issues one model_output SELECT per TraitScore",
)
def test_trait_leaderboard_does_not_query_per_trait_score(db_session):
    db = db_session
    small_names = _trait_scope(db, SMALL)
    rows, small = _count(db, lambda: service.trait_leaderboard(db))

    # Positive control: the seeded generators are on the board with their exact means.
    mine = {r["generator"]: r for r in rows if r["generator"] in small_names}
    assert mine == {
        small_names[0]: {"generator": small_names[0], "botanical_accuracy": 0.1, "n_outputs": 1},
        small_names[1]: {"generator": small_names[1], "botanical_accuracy": 0.2, "n_outputs": 1},
    }
    assert small.n > 0

    _trait_scope(db, BIG)
    _, big = _count(db, lambda: service.trait_leaderboard(db))
    assert big.from_table("model_output") == small.from_table("model_output"), (
        f"model_output statements grew {small.from_table('model_output')} -> "
        f"{big.from_table('model_output')} for {BIG} more TraitScore rows"
    )


def _tier_n(rows: list[dict], tier: str) -> int:
    return next((r["n_outputs"] for r in rows if r["tier"] == tier), 0)


@pytest.mark.xfail(
    strict=True,
    reason="tier_trait_accuracy (/difficulty) issues one model_output SELECT per TraitScore",
)
def test_tier_trait_accuracy_does_not_query_per_trait_score(db_session):
    db = db_session
    before, _ = _count(db, lambda: service.tier_trait_accuracy(db))
    _trait_scope(db, SMALL, tier="moderate")
    rows, small = _count(db, lambda: service.tier_trait_accuracy(db))

    # Positive control: exactly the seeded outputs joined the "moderate" tier.
    assert _tier_n(rows, "moderate") - _tier_n(before, "moderate") == SMALL
    assert small.n > 0

    _trait_scope(db, BIG, tier="moderate")
    rows_big, big = _count(db, lambda: service.tier_trait_accuracy(db))
    assert _tier_n(rows_big, "moderate") - _tier_n(before, "moderate") == SMALL + BIG
    assert big.from_table("model_output") == small.from_table("model_output")


@pytest.mark.xfail(
    strict=True,
    reason="completeness_rows issues a model_output and a trait_rubric SELECT per Completeness row",
)
def test_completeness_rows_does_not_query_per_row(db_session):
    db = db_session

    def seed(n):
        tag = _tag()
        task = _task(db, tag, taxon=f"taxon-{tag}")
        _gens, outs = _gens_and_outputs(db, task, tag, n)
        for o in outs:
            db.add(Completeness(output_id=o.id, category="whole", score=0.5))
        db.flush()
        return tag, [(o.id, o.generator_id) for o in outs]

    tag, ids = seed(SMALL)
    rows, small = _count(db, lambda: service.completeness_rows(db))

    # Positive control: each seeded row carries its task's taxon and its own generator.
    by_out = {r["output_id"]: r for r in rows}
    for oid, gid in ids:
        assert by_out[oid] == {
            "output_id": oid,
            "taxon": f"taxon-{tag}",
            "generator_id": gid,
            "category": "whole",
            "score": 0.5,
        }

    seed(BIG)
    _, big = _count(db, lambda: service.completeness_rows(db))
    assert big.n == small.n, f"statements grew {small.n} -> {big.n} for {BIG} more rows"


# =========================================================================== VLM-judge boards


def _judge_scope(db, n: int):
    """n judge votes, each 'a' wins, each between two distinct new generators."""
    tag = _tag()
    crit = _criterion(db)
    task = _task(db, tag)
    gens, outs = _gens_and_outputs(db, task, tag, 2 * n)
    for i in range(n):
        db.add(
            JudgeVote(
                task_id=task.id,
                output_a_id=outs[2 * i].id,
                output_b_id=outs[2 * i + 1].id,
                criterion_id=crit.id,
                winner="a",
                view_condition="multi4",
                judge_model="fake-judge",
                swap_group=f"{tag}-{i}",
            )
        )
    db.flush()
    expected = [(gens[2 * i].id, gens[2 * i + 1].id) for i in range(n)]
    return crit.id, task.category_id, expected


@pytest.mark.xfail(
    strict=True,
    reason="_judge_matches_for_scope issues two model_output SELECTs per judge vote",
)
def test_judge_matches_for_scope_does_not_query_per_vote(db_session):
    db = db_session
    crit_id, cat_s, expected_s = _judge_scope(db, SMALL)
    _crit, cat_b, expected_b = _judge_scope(db, BIG)

    matches, small = _count(
        db, lambda: service._judge_matches_for_scope(db, crit_id, "multi4", category_ids={cat_s})
    )
    assert matches == expected_s  # positive control: the exact match list
    assert small.from_table("model_output") > 0

    matches_b, big = _count(
        db, lambda: service._judge_matches_for_scope(db, crit_id, "multi4", category_ids={cat_b})
    )
    assert matches_b == expected_b
    assert big.from_table("model_output") == small.from_table("model_output"), (
        f"model_output statements {small.from_table('model_output')} for {SMALL} votes, "
        f"{big.from_table('model_output')} for {BIG}"
    )


def _judge_ratings(db, n: int):
    tag = _tag()
    crit = _criterion(db)
    task = _task(db, tag)
    gens, _outs = _gens_and_outputs(db, task, tag, n)
    for i, g in enumerate(gens):
        db.add(
            JudgeRating(
                generator_id=g.id,
                category_id=None,
                criterion_id=crit.id,
                view_condition="multi4",
                elo=1000.0,
                bt_score=1100.0 + i,
                bt_lower=1050.0,
                bt_upper=1150.0,
                n_games=7,
            )
        )
    db.flush()
    return {g.name: 1100.0 + i for i, g in enumerate(gens)}


@pytest.mark.xfail(
    strict=True,
    reason="main._judge_leaderboard_rows issues one generator SELECT per JudgeRating row",
)
def test_judge_leaderboard_rows_does_not_query_generator_per_rating(db_session):
    from app import main

    db = db_session
    want = _judge_ratings(db, SMALL)
    rows, small = _count(db, lambda: main._judge_leaderboard_rows(db, "overall", "multi4"))
    got = {r["generator"]: r["bt_score"] for r in rows if r["generator"] in want}
    assert got == want  # positive control
    assert small.from_table("generator") > 0

    _judge_ratings(db, BIG)
    _, big = _count(db, lambda: main._judge_leaderboard_rows(db, "overall", "multi4"))
    assert big.from_table("generator") == small.from_table("generator"), (
        f"generator statements {small.from_table('generator')} -> {big.from_table('generator')} "
        f"for {BIG} more rating rows; the human board bulk-loads these (main._leaderboard_rows)"
    )


def _kingdom_judge_ratings(db, kingdom: str, n: int):
    tag = _tag()
    crit = _criterion(db)
    task = _task(db, tag)
    gens, _outs = _gens_and_outputs(db, task, tag, n)
    for i, g in enumerate(gens):
        db.add(
            KingdomJudgeRating(
                generator_id=g.id,
                kingdom=kingdom,
                criterion_id=crit.id,
                view_condition="multi4",
                bt_score=1200.0 + i,
                bt_lower=1150.0,
                bt_upper=1250.0,
                n_games=3,
            )
        )
    db.flush()
    return {g.name: 1200.0 + i for i, g in enumerate(gens)}


@pytest.mark.xfail(
    strict=True,
    reason="cached_kingdom_judge_leaderboard_rows issues one generator SELECT per cached row",
)
def test_cached_kingdom_judge_board_does_not_query_generator_per_row(db_session):
    db = db_session
    k_small, k_big = f"ks{_tag()}", f"kb{_tag()}"
    want = _kingdom_judge_ratings(db, k_small, SMALL)
    _kingdom_judge_ratings(db, k_big, BIG)

    rows, small = _count(
        db, lambda: service.cached_kingdom_judge_leaderboard_rows(db, "overall", "multi4", k_small)
    )
    assert {r["generator"]: r["bt_score"] for r in rows} == want  # positive control
    _, big = _count(
        db, lambda: service.cached_kingdom_judge_leaderboard_rows(db, "overall", "multi4", k_big)
    )
    assert big.n == small.n, f"statements {small.n} for {SMALL} rows, {big.n} for {BIG}"


# =========================================================================== human boards


def _kingdom_ratings(db, kingdom: str, n: int):
    tag = _tag()
    crit = _criterion(db)
    task = _task(db, tag)
    gens, _outs = _gens_and_outputs(db, task, tag, n)
    for i, g in enumerate(gens):
        db.add(
            KingdomRating(
                generator_id=g.id,
                kingdom=kingdom,
                criterion_id=crit.id,
                bt_score=1300.0 + i,
                bt_lower=1250.0,
                bt_upper=1350.0,
                n_games=4,
            )
        )
    db.flush()
    return {g.name: 1300.0 + i for i, g in enumerate(gens)}


@pytest.mark.xfail(
    strict=True,
    reason="cached_kingdom_leaderboard_rows (kingdom /leaderboard) does a generator SELECT per row",
)
def test_cached_kingdom_board_does_not_query_generator_per_row(db_session):
    db = db_session
    k_small, k_big = f"ks{_tag()}", f"kb{_tag()}"
    want = _kingdom_ratings(db, k_small, SMALL)
    _kingdom_ratings(db, k_big, BIG)

    rows, small = _count(
        db, lambda: service.cached_kingdom_leaderboard_rows(db, "overall", k_small)
    )
    assert {r["generator"]: r["bt_score"] for r in rows} == want  # positive control
    _, big = _count(db, lambda: service.cached_kingdom_leaderboard_rows(db, "overall", k_big))
    assert big.n == small.n, f"statements {small.n} for {SMALL} rows, {big.n} for {BIG}"


def _vote_scope(db, n: int):
    """n decisive human votes ('a' wins), each between two distinct new generators."""
    tag = _tag()
    crit = _criterion(db)
    task = _task(db, tag)
    gens, outs = _gens_and_outputs(db, task, tag, 2 * n)
    for i in range(n):
        c = Comparison(
            task_id=task.id,
            output_a_id=outs[2 * i].id,
            output_b_id=outs[2 * i + 1].id,
            criterion_id=crit.id,
            session_id=f"wc-{tag}-{i}",
        )
        db.add(c)
        db.flush()
        db.add(Vote(comparison_id=c.id, winner="a", session_id=f"wc-{tag}-{i}"))
    db.flush()
    return task.category_id, {g.id for g in gens}


@pytest.mark.xfail(
    strict=True,
    reason="kingdom_leaderboard_rows (live kingdom board) does a generator SELECT per player",
)
def test_kingdom_leaderboard_rows_does_not_query_generator_per_player(db_session):
    db = db_session
    cat_s, players_s = _vote_scope(db, SMALL)
    cat_b, players_b = _vote_scope(db, BIG)

    rows, small = _count(db, lambda: service.kingdom_leaderboard_rows(db, "overall", {cat_s}))
    assert {r["generator_id"] for r in rows} == players_s  # positive control
    assert small.from_table("generator") > 0

    rows_b, big = _count(db, lambda: service.kingdom_leaderboard_rows(db, "overall", {cat_b}))
    assert {r["generator_id"] for r in rows_b} == players_b
    assert big.from_table("generator") == small.from_table("generator"), (
        f"generator statements {small.from_table('generator')} for {2 * SMALL} players, "
        f"{big.from_table('generator')} for {2 * BIG}"
    )


def test_cached_human_board_bulk_loads_generators(db_session):
    """The sibling the judge/kingdom boards should match: main._leaderboard_rows loads every
    rating row's generator in ONE statement (the fix noted at its bulk load)."""
    from app import main

    db = db_session

    def seed(n):
        tag = _tag()
        crit = _criterion(db)
        task = _task(db, tag)
        gens, _ = _gens_and_outputs(db, task, tag, n)
        for i, g in enumerate(gens):
            db.add(
                Rating(
                    generator_id=g.id,
                    category_id=task.category_id,
                    criterion_id=crit.id,
                    bt_score=1400.0 + i,
                    bt_lower=1350.0,
                    bt_upper=1450.0,
                    n_games=5,
                )
            )
        db.flush()
        return f"wc-{tag}", {g.name: 1400.0 + i for i, g in enumerate(gens)}

    slug_s, want = seed(SMALL)
    slug_b, want_b = seed(BIG)
    rows, small = _count(db, lambda: main._leaderboard_rows(db, "overall", slug_s))
    assert {r["generator"]: r["bt_score"] for r in rows} == want
    rows_b, big = _count(db, lambda: main._leaderboard_rows(db, "overall", slug_b))
    assert {r["generator"]: r["bt_score"] for r in rows_b} == want_b
    assert big.from_table("generator") == small.from_table("generator")
    assert big.n == small.n


def test_verified_board_memo_hit_costs_one_watermark_query(db_session, monkeypatch):
    db = db_session
    monkeypatch.setattr(service, "_VERIFIED_BOARD_MEMO", {})
    cat, _players = _vote_scope(db, SMALL)
    first, cold = _count(
        db, lambda: service.verified_leaderboard_rows(db, "overall", category_ids={cat})
    )
    second, warm = _count(
        db, lambda: service.verified_leaderboard_rows(db, "overall", category_ids={cat})
    )
    # Unsigned sessions are not verified, so the board is empty; equal either way.
    assert first == second == []
    assert cold.n > 1  # positive control: the cold call did the fit's reads
    assert warm.n == 1
    assert warm.from_table("vote") == 1

    # A new vote moves the watermark: the memo must not answer, the fit runs again.
    _vote_scope(db, 1)
    _, after_vote = _count(
        db, lambda: service.verified_leaderboard_rows(db, "overall", category_ids={cat})
    )
    assert after_vote.n == cold.n


def test_perceptual_tier_ranking_is_flat_and_memoised(db_session, monkeypatch):
    db = db_session
    monkeypatch.setattr(service, "_perceptual_cache", {})

    def seed(n):
        tag = _tag()
        crit = _criterion(db)
        task = _task(db, tag, tier="easy")
        gens, outs = _gens_and_outputs(db, task, tag, 2 * n)
        for i in range(n):
            db.add(
                JudgeVote(
                    task_id=task.id,
                    output_a_id=outs[2 * i].id,
                    output_b_id=outs[2 * i + 1].id,
                    criterion_id=crit.id,
                    winner="a",
                    view_condition="wc-cond",
                    judge_model="fake-judge",
                    swap_group=f"{tag}-{i}",
                )
            )
        db.flush()
        return {g.name for g in gens}

    names_s = seed(SMALL)
    blocks, small = _count(db, lambda: service.tier_perceptual_ranking(db, "overall", "wc-cond"))
    easy = next(b for b in blocks if b["tier"] == "easy")
    assert easy["n_matches"] == SMALL  # positive control
    assert {r["generator"] for r in easy["rows"]} == names_s

    _, hit = _count(db, lambda: service.tier_perceptual_ranking(db, "overall", "wc-cond"))
    # criterion + (count, max id) + the tier map, which is part of the signature so a re-tiered
    # task moves (#318); nothing else on a memo hit, and no more as the corpus grows
    assert hit.n == 3

    seed(BIG)
    blocks_b, big = _count(db, lambda: service.tier_perceptual_ranking(db, "overall", "wc-cond"))
    assert next(b for b in blocks_b if b["tier"] == "easy")["n_matches"] == SMALL + BIG
    assert big.n == small.n


def test_generator_display_names_is_two_statements_at_any_size(db_session):
    db = db_session
    task = _task(db, _tag())
    gens, _ = _gens_and_outputs(db, task, _tag(), SMALL)
    names, small = _count(db, lambda: service.generator_display_names(db))
    assert {names[g.id] for g in gens} == {g.name for g in gens}  # positive control
    _gens_and_outputs(db, task, _tag(), BIG)
    _, big = _count(db, lambda: service.generator_display_names(db))
    assert small.n == big.n == 2


# =========================================================================== ballot (/api/next)


def _pairable_tasks(db, n_tasks: int):
    """n_tasks active tasks in ONE new category, each with two outputs from the SAME two
    generators (so generator loads cannot grow with the task count)."""
    tag = _tag()
    cat = Category(slug=f"wc-{tag}", name="WC")
    db.add(cat)
    db.flush()
    ga = Generator(slug=f"wc-{tag}-a", name=f"WC{tag}a", kind="model", paradigm="text_native")
    gb = Generator(slug=f"wc-{tag}-b", name=f"WC{tag}b", kind="model", paradigm="text_native")
    db.add_all([ga, gb])
    db.flush()
    task_ids = set()
    for i in range(n_tasks):
        t = Task(category_id=cat.id, title=f"wc pick {tag} {i}", prompt="p", active=True)
        db.add(t)
        db.flush()
        for g in (ga, gb):
            db.add(ModelOutput(task_id=t.id, generator_id=g.id, asset_path=f"wc/{tag}/{i}{g.id}"))
        task_ids.add(t.id)
    db.flush()
    return cat.id, task_ids


@pytest.mark.xfail(
    strict=True,
    reason="pick_task (every /api/next) lazy-loads task.outputs with one SELECT per active task",
)
def test_pick_task_does_not_query_per_active_task(db_session):
    db = db_session
    cat_s, tasks_s = _pairable_tasks(db, SMALL)
    cat_b, tasks_b = _pairable_tasks(db, BIG)

    task, small = _count(db, lambda: matchmaking.pick_task(db, category_ids={cat_s}))
    assert task is not None and task.id in tasks_s  # positive control
    task_b, big = _count(db, lambda: matchmaking.pick_task(db, category_ids={cat_b}))
    assert task_b is not None and task_b.id in tasks_b
    assert big.n == small.n, (
        f"pick_task issued {small.n} statements over {SMALL} tasks and {big.n} over {BIG}"
    )


def test_vote_pool_predicate_costs_nothing_per_output(db_session):
    """`_vote_pool_predicate` says it is precomputed once per request so the per-output test
    is O(1); pin that applying it to outputs issues no statement at all."""
    from app.routes import vote as vote_routes

    db = db_session
    task = _task(db, _tag())
    _gens, outs = _gens_and_outputs(db, task, _tag(), BIG)
    mark_evaluated(db, *outs)  # the gate fails closed on outputs nothing has evaluated
    outs[0].hidden_at = outs[0].created  # positive control: one hidden output is excluded
    db.flush()
    pred, built = _count(db, lambda: vote_routes._vote_pool_predicate(db))
    assert built.n > 0
    loaded = db.execute(select(ModelOutput).where(ModelOutput.task_id == task.id)).scalars().all()
    with _Statements(db) as st:
        verdicts = {o.id: pred(o) for o in loaded}
    assert st.n == 0
    assert verdicts == {o.id: (o.id == outs[0].id) for o in outs}


@pytest.mark.xfail(
    strict=True,
    reason="calibration ballot re-reads the session's voted pairs and 4 rows once per pair",
)
def test_calibration_ballot_does_not_query_per_pair(db_session, monkeypatch):
    from app.routes import vote as vote_routes

    db = db_session
    # The builder commits the Comparison it serves. Route that commit to a flush so this test
    # never commits through the rollback-only fixture: the row reaches the DB (same INSERT,
    # same statement count) and is rolled back with everything else the test wrote.
    commits: list[None] = []
    monkeypatch.setattr(db, "commit", lambda: (commits.append(None), db.flush())[1])
    crit = _criterion(db)
    sid = f"wc-cal-{_tag()}"

    def add_pairs(n):
        tag = _tag()
        task = _task(db, tag)
        _gens, outs = _gens_and_outputs(db, task, tag, 2 * n)
        for i in range(n):
            db.add(
                CalibrationPair(
                    task_id=task.id,
                    output_a_id=outs[2 * i].id,
                    output_b_id=outs[2 * i + 1].id,
                    criterion_id=crit.id,
                )
            )
        db.flush()

    base, _ = _count(db, lambda: vote_routes._build_calibration_comparison(db, sid))
    base_total = base["progress"]["total"] if base else 0

    add_pairs(SMALL)
    n_commits = len(commits)
    p_small, small = _count(db, lambda: vote_routes._build_calibration_comparison(db, sid))
    assert p_small["set"] == "calibration"  # positive control
    assert len(commits) == n_commits + 1  # the served pair's commit went to the flush stand-in
    assert p_small["progress"] == {"voted": 0, "total": base_total + SMALL}

    add_pairs(BIG)
    p_big, big = _count(db, lambda: vote_routes._build_calibration_comparison(db, sid))
    assert p_big["progress"] == {"voted": 0, "total": base_total + SMALL + BIG}
    assert big.n == small.n, (
        f"{small.n} statements with {SMALL} more pairs, {big.n} with {SMALL + BIG} more"
    )


# =========================================================================== storage reads


class _CountingStorage:
    """Storage stand-in: counts exists/read calls; serves one in-memory tree."""

    def __init__(self, files: dict[str, bytes]):
        self.files = files
        self.exists_calls: list[str] = []
        self.read_calls: list[str] = []

    def exists(self, rel: str) -> bool:
        self.exists_calls.append(rel)
        return rel in self.files

    def read(self, rel: str) -> bytes:
        self.read_calls.append(rel)
        return self.files[rel]

    def url_for(self, rel: str) -> str:
        return f"/media/{rel}"


def _gallery_task(slug_words: str) -> Task:
    return Task(id=987654, category_id=1, title=f"{slug_words} — text → 3D", prompt="p")


def test_gallery_manifest_is_read_once_per_slug_across_ballots(db_session, monkeypatch):
    rel = "reference/gallery/wc_present/manifest.json"
    st = _CountingStorage(
        {rel: b'[{"file": "a.jpg", "passed_qa": true}, {"file": "b.jpg", "passed_qa": false}]'}
    )
    monkeypatch.setattr(service, "get_storage", lambda: st)
    service.reference_gallery_cache_clear()

    task = _gallery_task("WC present")
    results = [service.reference_images_for_task(db_session, task) for _ in range(5)]
    # Positive control: the QA-passed photo is served every time, the rejected one never.
    assert (
        results
        == [[{"url": "/media/reference/gallery/wc_present/a.jpg", "credit": "iNaturalist"}]] * 5
    )
    assert st.exists_calls == [rel]
    assert st.read_calls == [rel]


def test_a_missing_gallery_is_cached_as_missing(db_session, monkeypatch):
    st = _CountingStorage({})
    monkeypatch.setattr(service, "get_storage", lambda: st)
    service.reference_gallery_cache_clear()

    task = _gallery_task("WC absent")
    assert [service.reference_images_for_task(db_session, task) for _ in range(4)] == [[]] * 4
    assert st.exists_calls == ["reference/gallery/wc_absent/manifest.json"]
    assert st.read_calls == []


def test_an_unreadable_manifest_is_retried_not_cached(db_session, monkeypatch):
    """Documented on `_gallery_manifest`: an exception is not cached, so each ballot retries.
    The bound is one exists + one read per ballot, not more."""
    rel = "reference/gallery/wc_broken/manifest.json"
    st = _CountingStorage({rel: b"{not json"})
    monkeypatch.setattr(service, "get_storage", lambda: st)
    service.reference_gallery_cache_clear()

    task = _gallery_task("WC broken")
    assert [service.reference_images_for_task(db_session, task) for _ in range(3)] == [[]] * 3
    assert st.exists_calls == [rel] * 3
    assert st.read_calls == [rel] * 3

    # Positive control: once fixed, it is read once more and then cached.
    st.files[rel] = b'[{"file": "x.jpg", "passed_qa": true}]'
    for _ in range(3):
        assert service.reference_images_for_task(db_session, task) == [
            {"url": "/media/reference/gallery/wc_broken/x.jpg", "credit": "iNaturalist"}
        ]
    assert st.read_calls == [rel] * 4
