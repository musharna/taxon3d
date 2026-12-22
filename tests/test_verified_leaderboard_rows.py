"""Exact values for `app.service._verified_leaderboard_rows_uncached`, the board fitted on
signed-in voters' votes only (`/leaderboard?verified=true`).

Of the four tests that reached it before #195, two checked that rows came back with certain keys
or that none did, and two checked a page's markup and the memo in front of it. 80 of its 134
mutants survived the nightly: the scope, the row fields and the rounding could all change unseen.
Every assertion here compares whole returned rows to literals.

Each test gets a private in-memory database. The suite's shared database holds generators and
votes other modules commit, and a generator merely in scope moves every score on the board (it
enters the fit), so an exact score on it could not tell a right answer from a wrong one.

`BT_BOOTSTRAP` is 0 unless a test says otherwise: each interval is then the point estimate, and
every score below follows from the fit alone. One vote between two generators gives the winner
odds of 1.1 : 0.1 = 11 : 1 (the fit adds 0.1 of a win to each side of a pair that played), which
puts them 200 * log10(11) = 208.3 either side of 1000: 1208.3 and 791.7.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app import config, ranking, service
from app.models import (
    Base,
    Category,
    Comparison,
    Criterion,
    Generator,
    ModelOutput,
    Rating,
    Task,
    User,
    Vote,
    VoterSession,
)

_ids = itertools.count(1)


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(config, "BT_BOOTSTRAP", 0)
    # The default level, pinned so the bootstrap groups below do not depend on the environment.
    monkeypatch.setattr(config, "BT_CLUSTER_LEVEL", "voter")
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = Session(engine)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _add(db, obj):
    db.add(obj)
    db.flush()
    return obj


def _generator(db, slug, name, *, kind="model"):
    return _add(db, Generator(slug=slug, name=name, kind=kind, paradigm="image_recon"))


def _output(db, generator, task, source="bio3d-arena"):
    return _add(
        db,
        ModelOutput(
            task_id=task.id,
            generator_id=generator.id,
            asset_path=f"out-{next(_ids)}.glb",
            source=source,
        ),
    )


def _voter(db, *, verified=True):
    """A voter session, signed in (a linked User) unless `verified` is False."""
    sid = f"voter-{next(_ids)}"
    user = _add(db, User(hf_id=f"hf-{sid}", username=sid)) if verified else None
    _add(db, VoterSession(session_id=sid, user_id=user.id if user else None))
    return sid


def _vote(db, criterion, out_a, out_b, winner, voter):
    comp = _add(
        db,
        Comparison(
            task_id=out_a.task_id,
            output_a_id=out_a.id,
            output_b_id=out_b.id,
            criterion_id=criterion.id,
            session_id=voter,
        ),
    )
    _add(db, Vote(comparison_id=comp.id, winner=winner, session_id=voter))


def _board(db, criterion, category, kingdom=None):
    return service._verified_leaderboard_rows_uncached(
        db, criterion, category, category_ids=kingdom
    )


def _one_category(db):
    """The "overall" criterion and one plants task to hang outputs on."""
    overall = _add(db, Criterion(slug="overall", name="Overall"))
    cat = _add(db, Category(slug="plants", name="Plants"))
    return overall, _add(db, Task(category_id=cat.id, title="t", prompt="p"))


def _alpha_beta(db, task):
    """A is named "Alpha (fal)" but displayed as "Alpha" (a hosting provider is shown only when
    two generators share a base name), and B is a "baseline", so a row that took the raw name,
    or a default kind, paradigm or slug, would differ."""
    a = _generator(db, "alpha", "Alpha (fal)")
    b = _generator(db, "beta", "Beta", kind="baseline")
    return a, b, _output(db, a, task, source="api:fal"), _output(db, b, task)


def _corpus(db, first="plants", second="fungi"):
    """Two categories with one pair and one verified vote each: A beat B in the first, C beat D
    in the second."""
    overall = _add(db, Criterion(slug="overall", name="Overall"))
    cat1 = _add(db, Category(slug=first, name=first.title()))
    cat2 = _add(db, Category(slug=second, name=second.title()))
    t1 = _add(db, Task(category_id=cat1.id, title="t1", prompt="p"))
    t2 = _add(db, Task(category_id=cat2.id, title="t2", prompt="p"))
    a, b, out_a, out_b = _alpha_beta(db, t1)
    c = _generator(db, "gamma", "Gamma")
    d = _generator(db, "delta", "Delta")
    voter = _voter(db)
    _vote(db, overall, out_a, out_b, "a", voter)
    _vote(db, overall, _output(db, c, t2), _output(db, d, t2), "a", voter)
    return SimpleNamespace(cat1=cat1, cat2=cat2, a=a, b=b, c=c, d=d, out_a=out_a, out_b=out_b)


def _row(gen, generator, kind, bt, n_games, rank, ci, lo, hi):
    """One finished row from literals. With no resampling the interval is the point estimate:
    bt_lower == bt_upper == bt_score, and the whisker has no width."""
    return {
        "generator": generator,
        "kind": kind,
        "paradigm": "image_recon",
        "generator_id": gen.id,
        "slug": gen.slug,
        "bt_score": bt,
        "bt_lower": bt,
        "bt_upper": bt,
        "n_games": n_games,
        "rank": rank,
        "ci_left": ci,
        "ci_width": 0.0,
        "ci_point": ci,
        "ci_lo": lo,
        "ci_hi": hi,
    }


def _pair(winner, winner_name, loser, loser_name, loser_kind="model"):
    """The rows of a board that holds exactly one vote: `winner` beat `loser` once."""
    return [
        _row(winner, winner_name, "model", 1208.3, 1, 1, 100.0, 791.7, 1208.3),
        _row(loser, loser_name, loser_kind, 791.7, 1, 2, 0.0, 791.7, 1208.3),
    ]


def _both_pairs(c):
    """The all-categories board of `_corpus`: two pairs that never met fit as two 11 : 1 pairs,
    so the two winners tie at the top and the two losers share rank 3."""
    return [
        _row(c.a, "Alpha", "model", 1208.3, 1, 1, 100.0, 791.7, 1208.3),
        _row(c.c, "Gamma", "model", 1208.3, 1, 1, 100.0, 791.7, 1208.3),
        _row(c.b, "Beta", "baseline", 791.7, 1, 3, 0.0, 791.7, 1208.3),
        _row(c.d, "Delta", "model", 791.7, 1, 3, 0.0, 791.7, 1208.3),
    ]


def test_one_verified_vote_gives_each_generator_its_exact_row(db):
    overall, task = _one_category(db)
    a, b, out_a, out_b = _alpha_beta(db, task)
    _vote(db, overall, out_a, out_b, "a", _voter(db))
    assert _board(db, "overall", "all") == [
        {
            "generator": "Alpha",
            "kind": "model",
            "paradigm": "image_recon",
            "generator_id": a.id,
            "slug": "alpha",
            "bt_score": 1208.3,
            "bt_lower": 1208.3,
            "bt_upper": 1208.3,
            "n_games": 1,
            "rank": 1,
            "ci_left": 100.0,
            "ci_width": 0.0,
            "ci_point": 100.0,
            "ci_lo": 791.7,
            "ci_hi": 1208.3,
        },
        {
            "generator": "Beta",
            "kind": "baseline",
            "paradigm": "image_recon",
            "generator_id": b.id,
            "slug": "beta",
            "bt_score": 791.7,
            "bt_lower": 791.7,
            "bt_upper": 791.7,
            "n_games": 1,
            "rank": 2,
            "ci_left": 0.0,
            "ci_width": 0.0,
            "ci_point": 0.0,
            "ci_lo": 791.7,
            "ci_hi": 1208.3,
        },
    ]


def test_a_category_board_holds_only_that_categorys_votes_and_generators(db):
    """Each category's board is its own 11 : 1 pair. The other category's generators are left
    out of the fit, not just off the rows: in scope with no game there, they would still move
    both scores (two of them put A at 1156.8 and B at 740.2)."""
    c = _corpus(db)
    assert _board(db, "overall", "plants") == _pair(c.a, "Alpha", c.b, "Beta", "baseline")
    assert _board(db, "overall", "fungi") == _pair(c.c, "Gamma", c.d, "Delta")
    assert _board(db, "overall", "all") == _both_pairs(c)


def test_an_unknown_category_is_the_all_categories_board(db):
    """The same rule as `web_common._resolve_category_id`: a slug no category has does not narrow
    the rows, and it does not empty them either. No page serves this: each results route refuses
    such a slug first (`web_common._board_category_id`)."""
    c = _corpus(db)
    assert _board(db, "overall", "no-such-category") == _both_pairs(c)
    # A slug that exists does narrow it.
    assert _board(db, "overall", "plants") == _pair(c.a, "Alpha", c.b, "Beta", "baseline")


def test_all_is_every_category_even_when_a_category_is_slugged_all(db):
    """'all' names the all-categories board and is never looked up as a slug (as in
    `web_common._resolve_category_id`), so a category that happens to be slugged "all" cannot
    narrow it to itself."""
    c = _corpus(db, first="all", second="fungi")
    assert _board(db, "overall", "all") == _both_pairs(c)
    # Any other slug is looked up, and narrows the board to its category.
    assert _board(db, "overall", "fungi") == _pair(c.c, "Gamma", c.d, "Delta")


def test_a_kingdom_scopes_the_board_and_takes_precedence_over_the_category(db):
    c = _corpus(db)
    plants, fungi = {c.cat1.id}, {c.cat2.id}
    assert _board(db, "overall", "all", plants) == _pair(c.a, "Alpha", c.b, "Beta", "baseline")
    assert _board(db, "overall", "all", fungi) == _pair(c.c, "Gamma", c.d, "Delta")
    # A kingdom's category set wins over the `category` slug, as in _matches_for_scope.
    assert _board(db, "overall", "fungi", plants) == _pair(c.a, "Alpha", c.b, "Beta", "baseline")
    # A kingdom with no categories ranks nothing; it is not every category.
    assert _board(db, "overall", "all", set()) == []


def test_a_criterion_board_counts_only_that_criterions_votes(db):
    c = _corpus(db)
    realism = _add(db, Criterion(slug="realism", name="Realism"))
    voter = _voter(db)
    _vote(db, realism, c.out_a, c.out_b, "b", voter)
    _vote(db, realism, c.out_a, c.out_b, "b", voter)
    assert _board(db, "overall", "plants") == _pair(c.a, "Alpha", c.b, "Beta", "baseline")
    # B beat A twice on realism: odds 2.1 : 0.1 = 21 : 1, so 200 * log10(21) = 264.4 either side.
    assert _board(db, "realism", "plants") == [
        _row(c.b, "Beta", "baseline", 1264.4, 2, 1, 100.0, 735.6, 1264.4),
        _row(c.a, "Alpha", "model", 735.6, 2, 2, 0.0, 735.6, 1264.4),
    ]
    # A criterion that does not exist has no board.
    assert _board(db, "no-such-criterion", "plants") == []


def test_a_generator_with_no_verified_game_is_left_off_without_ending_the_board(db):
    """Z's only vote is anonymous, so on this board it has no game and no row. It is first in id
    order, so the rows after it must still be built. Z is in scope, so it still enters the fit,
    which moves both scores down by the same 34.3: A - B is still 416.6."""
    overall, task = _one_category(db)
    z = _generator(db, "zeta", "Zeta")
    out_z = _output(db, z, task)
    a, b, out_a, out_b = _alpha_beta(db, task)
    _vote(db, overall, out_z, out_a, "a", _voter(db, verified=False))
    _vote(db, overall, out_a, out_b, "a", _voter(db))
    assert _board(db, "overall", "all") == [
        _row(a, "Alpha", "model", 1174.0, 1, 1, 100.0, 757.4, 1174.0),
        _row(b, "Beta", "baseline", 757.4, 1, 2, 0.0, 757.4, 1174.0),
    ]


def test_the_interval_resamples_whole_voters_with_the_configured_count(db, monkeypatch):
    """One voter's votes are resampled together, BT_BOOTSTRAP times. Two voters allow only three
    different resamples, so from eight draws on the interval already spans the two extremes and
    equals the default 200's; at four, resampling voters, single votes or 200 times all differ."""
    monkeypatch.setattr(config, "BT_BOOTSTRAP", 4)
    overall, task = _one_category(db)
    a, b, out_a, out_b = _alpha_beta(db, task)
    first, second = _voter(db), _voter(db)
    _vote(db, overall, out_a, out_b, "a", first)
    _vote(db, overall, out_a, out_b, "a", first)
    _vote(db, overall, out_a, out_b, "b", second)
    # A won 2 of 3: odds 2.1 : 1.1, so 200 * log10(21 / 11) = 56.2 either side of 1000.
    assert _board(db, "overall", "all") == [
        {
            "generator": "Alpha",
            "kind": "model",
            "paradigm": "image_recon",
            "generator_id": a.id,
            "slug": "alpha",
            "bt_score": 1056.2,
            "bt_lower": 735.6,
            "bt_upper": 1056.2,
            "n_games": 3,
            "rank": 1,
            "ci_left": 0.0,
            "ci_width": 60.6,
            "ci_point": 60.6,
            "ci_lo": 735.6,
            "ci_hi": 1264.4,
        },
        {
            "generator": "Beta",
            "kind": "baseline",
            "paradigm": "image_recon",
            "generator_id": b.id,
            "slug": "beta",
            "bt_score": 943.8,
            "bt_lower": 943.8,
            "bt_upper": 1264.4,
            "n_games": 3,
            "rank": 1,
            "ci_left": 39.4,
            "ci_width": 60.6,
            "ci_point": 39.4,
            "ci_lo": 735.6,
            "ci_hi": 1264.4,
        },
    ]
    # Where A's bounds come from: the fit over these three votes, with one bootstrap group per
    # voter and four resamples. Resampling single votes, or the fit's default 200 resamples,
    # would give other bounds, so the board above can tell all three apart.
    players, matches = [a.id, b.id], [(a.id, b.id), (a.id, b.id), (b.id, a.id)]

    def a_bounds(**kw):
        fit = ranking.bradley_terry(players, matches, **kw)
        return round(fit.lower[a.id], 1), round(fit.upper[a.id], 1)

    assert a_bounds(bootstrap=4, groups=[0, 0, 1]) == (735.6, 1056.2)
    assert a_bounds(bootstrap=4) == (1056.2, 1298.3)
    assert a_bounds(groups=[0, 0, 1]) == (735.6, 1322.6)


def test_vote_counts_are_whole_numbers_as_on_the_default_board(db):
    """`n_games` is a count of votes. The fit tallies games as floats, and this board passed the
    tally on, so the Verified scope printed "3.0" in its Votes column, "27.0 more votes → firm"
    beside it and "27.0 more votes" on its hub card, where the default board prints 3 and 27.
    `==` cannot see this (3 == 3.0), so the text the page prints is compared instead."""
    overall, task = _one_category(db)
    a, b, out_a, out_b = _alpha_beta(db, task)
    voter = _voter(db)
    for winner in ("a", "a", "b"):
        _vote(db, overall, out_a, out_b, winner, voter)
    rows = _board(db, "overall", "all")
    # The counts themselves were right, and stay right.
    assert [(r["generator"], r["n_games"]) for r in rows] == [("Alpha", 3), ("Beta", 3)]
    # What the board prints ({{ r.n_games }}), its Status column, and the hub card's countdown.
    assert [str(r["n_games"]) for r in rows] == ["3", "3"]
    assert [service.firm_status(r["n_games"])["label"] for r in rows] == [
        "27 more votes → firm",
        "27 more votes → firm",
    ]
    assert str(service.next_firm_gap(rows)) == "27"
    # The default board, fitted from the same votes, stores the same counts the same way.
    service.recompute_scope(db, overall, None)
    default = db.execute(select(Rating).where(Rating.category_id.is_(None))).scalars().all()
    assert sorted((r.generator_id, str(r.n_games)) for r in default) == [(a.id, "3"), (b.id, "3")]
