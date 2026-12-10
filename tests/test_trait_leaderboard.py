"""Exact values for `app.service.trait_leaderboard`, the Mode-C board: each generator's mean
botanical accuracy over its scored outputs, as /coverage shows it and /api/trait_scores.json
returns it.

Before these tests no test read a row of the board. The function was reached only through those
two routes, by tests that check the status and that `generators` is a list, on the suite's shared
database. Run on their own, those tests see an empty board, so only the 6 mutants that raise on
an empty board failed one; the nightly mutation run (#195) had 44 of the 51 alive. The mean, the
rounding, the count, the label, the order, and every rule about which scores count could change
unseen. Every assertion here compares the whole returned board to literals.

Each test gets a private in-memory database (as tests/test_dataset_composition.py does). The
board is not scoped: it reads every score there is, so on the shared database an exact board
would depend on which modules had committed scores before the test ran.

That database does not enforce foreign keys (SQLite's default; the app turns enforcement on for
its own engine in app/database.py), which is how the two tests about dangling rows make theirs.
Score rows are read back in the order they were added, and where a test says a row "comes
first", the rows after it are the ones a scan that stopped there would lose.
"""

from __future__ import annotations

import itertools

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import service
from app.models import Base, Category, Generator, ModelOutput, Task, TraitScore

_ids = itertools.count(1)


@pytest.fixture
def db():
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


def _task(db):
    cat = _add(db, Category(slug="plants", name="Plants"))
    return _add(db, Task(category_id=cat.id, title="t", prompt="p"))


def _generator(db, slug, name, **kw):
    return _add(db, Generator(slug=slug, name=name, paradigm="image_recon", **kw))


def _output(db, task, generator_id, *, source="bio3d-arena", gold=False, **kw):
    return _add(
        db,
        ModelOutput(
            task_id=task.id,
            generator_id=generator_id,
            asset_path=f"out-{next(_ids)}.glb",
            source=source,
            is_gold=gold,
            **kw,
        ),
    )


def _score(db, output_id, accuracy):
    """One trait_score row, as recompute_trait_scores writes it: `accuracy` is None when none
    of the output's verdicts could be scored."""
    scored = 0 if accuracy is None else 4
    return _add(
        db,
        TraitScore(output_id=output_id, botanical_accuracy=accuracy, n_scored=scored, n_total=4),
    )


def _row(generator, accuracy, n_outputs):
    return {"generator": generator, "botanical_accuracy": accuracy, "n_outputs": n_outputs}


def test_the_board_is_each_generators_mean_over_its_scored_outputs_best_first(db):
    """Alpha's three outputs average 2.0 / 3 = 0.6667, shown to three places as 0.667; Beta's
    two average 0.75 / 2 = 0.375; Gamma's one is 0.9. The scores are added with the generators
    interleaved and in neither rank order (first seen: Alpha, Beta, Gamma), so each row needs
    its own generator's scores and the board needs its sort.

    Alpha is named "Alpha (fal)" and its outputs come from an API host. It is listed as
    "Alpha": the label is the display name (`generator_display_names`, which drops a hosting
    provider no other generator shares), not the raw name, the slug or the id."""
    task = _task(db)
    alpha = _generator(db, "alpha", "Alpha (fal)")
    beta = _generator(db, "beta", "Beta")
    gamma = _generator(db, "gamma", "Gamma")
    for generator, source, accuracy in [
        (alpha, "api:fal", 1.0),
        (beta, "bio3d-arena", 0.25),
        (alpha, "api:fal", 0.5),
        (gamma, "bio3d-arena", 0.9),
        (beta, "bio3d-arena", 0.5),
        (alpha, "api:fal", 0.5),
    ]:
        _score(db, _output(db, task, generator.id, source=source).id, accuracy)
    assert service.trait_leaderboard(db) == [
        {"generator": "Gamma", "botanical_accuracy": 0.9, "n_outputs": 1},
        {"generator": "Alpha", "botanical_accuracy": 0.667, "n_outputs": 3},
        {"generator": "Beta", "botanical_accuracy": 0.375, "n_outputs": 2},
    ]


def test_a_score_of_zero_counts_and_an_output_with_no_score_does_not(db):
    """0.0 is a score: every scored trait was wrong. It pulls Alpha's mean down to
    (0.0 + 0.75) / 2 = 0.375, and Delta, whose only output scored 0.0, is listed at 0.0.

    An output with no score (None: none of its verdicts could be scored) is not an output that
    scored 0.0. Alpha's is neither in its mean nor in its count. Its row comes first."""
    task = _task(db)
    alpha = _generator(db, "alpha", "Alpha")
    delta = _generator(db, "delta", "Delta")
    unscored = _score(db, _output(db, task, alpha.id).id, None)
    _score(db, _output(db, task, alpha.id).id, 0.0)
    _score(db, _output(db, task, delta.id).id, 0.0)
    _score(db, _output(db, task, alpha.id).id, 0.75)
    assert service.trait_leaderboard(db) == [_row("Alpha", 0.375, 2), _row("Delta", 0.0, 1)]
    # Control: once that output has a score it counts like the others: (0.9 + 0.0 + 0.75) / 3.
    unscored.botanical_accuracy = 0.9
    assert service.trait_leaderboard(db) == [_row("Alpha", 0.55, 3), _row("Delta", 0.0, 1)]


def test_no_scored_output_is_an_empty_board(db):
    """`[]` is what /coverage reads as "No scored outputs yet": with no score row at all, and
    with only rows that carry no score."""
    assert service.trait_leaderboard(db) == []
    task = _task(db)
    alpha = _generator(db, "alpha", "Alpha")
    first = _score(db, _output(db, task, alpha.id).id, None)
    _score(db, _output(db, task, alpha.id).id, None)
    assert service.trait_leaderboard(db) == []
    # Control: the first score makes a board of one row.
    first.botanical_accuracy = 0.5
    assert service.trait_leaderboard(db) == [_row("Alpha", 0.5, 1)]


def test_a_gold_decoys_score_is_left_out(db):
    """A gold output is an attention check, "excluded ... from all rankings" (app/models.py),
    so a score on one does not count for its generator. Its row comes first."""
    task = _task(db)
    alpha = _generator(db, "alpha", "Alpha")
    decoy = _output(db, task, alpha.id, gold=True)
    _score(db, decoy.id, 1.0)
    _score(db, _output(db, task, alpha.id).id, 0.5)
    assert service.trait_leaderboard(db) == [_row("Alpha", 0.5, 1)]
    # Control: the same output, no longer a decoy, counts: (1.0 + 0.5) / 2.
    decoy.is_gold = False
    assert service.trait_leaderboard(db) == [_row("Alpha", 0.75, 2)]


def test_a_generator_the_perceptual_ranking_excludes_is_left_off(db):
    """The board ranks the generators the Mode-A ranking ranks
    (`mode_a_excluded_generator_ids`). A ground-truth reference scan is not one of them: here a
    `plant3d` scan that scored 1.0, which would otherwise head the board. Its row comes first,
    and it is not gold, so it is left off for its generator alone."""
    task = _task(db)
    scan = _generator(db, "scan", "Scan")
    alpha = _generator(db, "alpha", "Alpha")
    scanned = _output(db, task, scan.id, source="plant3d")
    _score(db, scanned.id, 1.0)
    _score(db, _output(db, task, alpha.id).id, 0.5)
    assert service.mode_a_excluded_generator_ids(db) == {scan.id}
    assert service.trait_leaderboard(db) == [_row("Alpha", 0.5, 1)]
    # Control: the same score on an output that is not a reference scan is ranked, and first.
    scanned.source = "bio3d-arena"
    assert service.mode_a_excluded_generator_ids(db) == set()
    assert service.trait_leaderboard(db) == [_row("Scan", 1.0, 1), _row("Alpha", 0.5, 1)]


def test_a_score_whose_output_is_gone_is_skipped(db):
    """A database written without foreign-key enforcement can hold a score for an output that
    was deleted. The board skips that row and still ranks the rest. Its row comes first."""
    task = _task(db)
    alpha = _generator(db, "alpha", "Alpha")
    _score(db, 4242, 1.0)
    _score(db, _output(db, task, alpha.id).id, 0.5)
    assert db.get(ModelOutput, 4242) is None
    assert service.trait_leaderboard(db) == [_row("Alpha", 0.5, 1)]
    # Control: with the output there, the same score counts: (1.0 + 0.5) / 2.
    _output(db, task, alpha.id, id=4242)
    assert service.trait_leaderboard(db) == [_row("Alpha", 0.75, 2)]


def test_an_output_whose_generator_is_gone_is_listed_under_the_generators_id(db):
    """The same kind of database can hold an output whose generator row was deleted. Its score
    still counts, and with no name to show the row is labelled with the generator's id, as
    text: not dropped, and not labelled None."""
    task = _task(db)
    alpha = _generator(db, "alpha", "Alpha")
    _score(db, _output(db, task, alpha.id).id, 0.5)
    _score(db, _output(db, task, 4242).id, 0.8)
    assert db.get(Generator, 4242) is None
    assert service.trait_leaderboard(db) == [_row("4242", 0.8, 1), _row("Alpha", 0.5, 1)]
    # Control: once a generator has that id, the row carries its name.
    _generator(db, "omega", "Omega", id=4242)
    assert service.trait_leaderboard(db) == [_row("Omega", 0.8, 1), _row("Alpha", 0.5, 1)]
